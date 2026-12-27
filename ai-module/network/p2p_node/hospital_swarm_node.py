#!/usr/bin/env python3
"""
Pure-P2P Blockchain Hospital Swarm Node (`HospitalSwarmNode`).
Eliminates the centralized Tracker completely via:
- Off-chain Data Plane: HTTP/2 gRPC chunked streaming (`SubmitClientUpdate`, `DownloadGlobalWeight`)
  with Ed25519 `SignedReceipt` and 5s `PUBLIC_COMMIT` Anti-Censorship gossip.
- On-chain Control Plane: Basic 3-Phase HotStuff (`PREPARE -> PRE_COMMIT -> COMMIT -> DECIDE`),
  Pacemaker `NEW_VIEW` view-change, Weighted Round Robin election, and Two-Way Slashing Ledger.
- Zero-Knowledge Verification: Halo2 (`EZKL`) / Algebraic ZKP circuits verifying client update bounds
  and honest Leader OPCM / FedAvg aggregation over `DenseUNet2DFoundation` (8-channel MRI).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import defaultdict
from concurrent import futures
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("MONAI_LOG_LEVEL", "ERROR")

_NODE_DIR = Path(__file__).resolve().parent
_NETWORK_DIR = _NODE_DIR.parent
_PROTOS_DIR = _NETWORK_DIR / "protos"
_AI_MODULE_DIR = _NETWORK_DIR.parent

for p in [str(_PROTOS_DIR), str(_AI_MODULE_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import grpc
import torch

from consensus import (
    BasicHotStuffStateMachine,
    Block,
    GenesisConfig,
    LedgerStorage,
    QuorumCertificate,
    canonical_client_update_msg,
    canonical_envelope_msg,
    canonical_public_commit_msg,
    canonical_receipt_msg,
    compute_delta_commitment,
    compute_updated_governance_state,
    sign_bytes,
    sign_hex,
    verify_signature,
)
from dl_core import (
    aggregate_trainable_deltas,
    apply_trainable_delta,
    calculate_percentile_deadline,
    compute_deterministic_weight_hash,
    deserialize_tensor_dict,
    extract_fiat_shamir_projection,
    load_foundation_checkpoint,
    serialize_tensor_dict,
    train_hospital_local_step,
    update_ema_latency,
)
from protos import CHUNK_SIZE_BYTES, GRPC_STREAM_OPTIONS, swarm_fl_pb2, swarm_fl_pb2_grpc
from zkp import SwarmZKPManager

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("HospitalSwarmNode")


class HospitalSwarmNode(swarm_fl_pb2_grpc.SwarmNodeServiceServicer):
    """
    Autonomous BFT Hospital Node executing the 5-Phase Decentralized Swarm Learning Loop.
    """

    def __init__(
        self,
        hospital_id: str,
        genesis: GenesisConfig,
        privkey_hex: str,
        zkp_artifacts_dir: str | Path,
        output_dir: str | Path = "./checkpoints_out",
        foundation_ckpt_path: str | Path | None = None,
        initial_state_dict: dict[str, torch.Tensor] | None = None,
        mode: str = "simulate",
        sim_sleep_seconds: float = 2.0,
        local_steps: int = 2,
        data_dir: str | Path | None = None,
        agg_method: str = "opcm",
        fedprox_mu: float = 0.02,
        ties_top_k: float = 0.25,
        zkp_backend: str = "ezkl",
        t_collect_default: float = 15.0,
        t_next_view_margin: float = 12.0,
        receipt_timeout_sec: float = 5.0,
        byzantine_mode: str = "none",
    ):
        super().__init__()
        if hospital_id not in genesis.peers:
            raise ValueError(f"Hospital '{hospital_id}' is not registered in Genesis whitelist!")

        self.node_id = hospital_id
        self.genesis = genesis
        self.privkey_hex = privkey_hex
        self.peer_info = genesis.peers[hospital_id]
        self.endpoint = str(self.peer_info["endpoint"])
        self.modality_mask = [float(x) for x in self.peer_info.get("modality_mask", [1.0, 1.0, 1.0, 1.0])]

        self.mode = mode.lower()
        self.sim_sleep_seconds = float(sim_sleep_seconds)
        self.local_steps = int(local_steps)
        self.data_dir = Path(data_dir) if data_dir else None
        agg_norm = agg_method.lower().strip()
        if agg_norm in ("fed-ties", "ties", "fedties"):
            agg_norm = "fed_ties"
        elif agg_norm in ("fed-mscr", "mscr", "fedmscr"):
            agg_norm = "fed_mscr"
        self.agg_method = agg_norm
        self.fedprox_mu = float(fedprox_mu)
        self.ties_top_k = float(ties_top_k)
        self.zkp_backend = zkp_backend.lower()
        self.zkp_artifacts_dir = Path(zkp_artifacts_dir)
        self.t_collect_default = float(t_collect_default)
        self.t_next_view_margin = float(t_next_view_margin)
        self.receipt_timeout_sec = float(receipt_timeout_sec)
        self.byzantine_mode = byzantine_mode.lower()

        self.output_dir = Path(output_dir) / self.node_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Ledger & HotStuff BFT State Machine
        self.ledger = LedgerStorage(genesis=genesis, ledger_path=self.output_dir / "ledger.jsonl")
        # Replay any dynamic peers committed in existing local ledger
        for r_idx in range(1, self.ledger.get_latest_committed_block().round_id + 1):
            b = self.ledger.get_block_by_round(r_idx)
            if b and b.new_peers:
                for p in b.new_peers:
                    self.genesis.add_peer(
                        hospital_id=str(p["hospital_id"]),
                        endpoint=str(p["endpoint"]),
                        pubkey_hex=str(p["pubkey_hex"]),
                        modality_mask=p.get("modality_mask", [1.0, 1.0, 1.0, 1.0]),
                    )
        self.hotstuff = BasicHotStuffStateMachine(
            node_id=self.node_id,
            privkey_hex=self.privkey_hex,
            genesis=self.genesis,
        )

        # ZKP Prover / Verifier
        self.zkp = SwarmZKPManager(
            artifacts_dir=self.zkp_artifacts_dir,
            proj_dim=genesis.proj_dim,
            max_clients=genesis.effective_max_clients,
            tau_sq=genesis.tau_sq,
            backend=self.zkp_backend,
        )
        if self.agg_method in ("fed_ties", "fed_mscr"):
            self.zkp.ensure_leader_ties_ready()

        # Load & verify Genesis Foundation Model (Round 0)
        if initial_state_dict is not None:
            init_sd = {k: v.detach().cpu().contiguous() for k, v in initial_state_dict.items()}
        elif foundation_ckpt_path is not None:
            init_sd, _ = load_foundation_checkpoint(foundation_ckpt_path)
        else:
            raise ValueError("Either `foundation_ckpt_path` or `initial_state_dict` must be provided.")

        computed_genesis_hash = compute_deterministic_weight_hash(init_sd)
        if computed_genesis_hash != self.genesis.initial_global_weight_hash:
            raise ValueError(
                f"[{self.node_id}] Foundation weight SHA256 mismatch against Genesis! "
                f"Expected {self.genesis.initial_global_weight_hash[:16]}..., got {computed_genesis_hash[:16]}..."
            )

        self._lock = threading.RLock()
        self.running = False
        self.node_ready = False
        self.server: grpc.Server | None = None
        self._bg_pool = futures.ThreadPoolExecutor(max_workers=24, thread_name_prefix=f"bg-{self.node_id}")

        self.current_global_weights: dict[str, torch.Tensor] = copy.deepcopy(init_sd)
        self.global_weights_by_round: dict[int, dict[str, torch.Tensor]] = {0: init_sd}
        self._serialized_global_cache: dict[int, tuple[str, bytes]] = {}

        # Per-(round, view) Leader update collection state
        self.submissions_by_rv: dict[tuple[int, int], dict[str, dict[str, Any]]] = defaultdict(dict)
        self.closed_rv: set[tuple[int, int]] = set()
        self.expected_train_times: dict[str, float] = {}

        # Cached local update per round so View-Change (V -> V+1) never re-trains
        self.my_round_update_cache: dict[int, dict[str, Any]] = {}

        # Consensus synchronization events
        self.round_decided_events: dict[int, threading.Event] = defaultdict(threading.Event)
        self.view_change_events: dict[int, threading.Event] = defaultdict(threading.Event)
        self._broadcasted_phases: set[tuple[int, int, str]] = set()

        # Dynamic membership & Control-plane telemetry
        self.pending_new_peers: dict[str, dict[str, Any]] = {}
        self.current_phase: str = "IDLE"
        self.round_in_progress: bool = False
        self.last_error: str = ""
        self._round_exec_lock = threading.Lock()
        self.bytes_sent: int = 0
        self.bytes_received: int = 0
        self.last_train_loss: float = 0.0
        self.started_at: float = time.time()
        self.seen_peers: set[str] = {self.node_id}

        # Reload latest locally persisted round weights if restarting from existing ledger
        tip = self.ledger.get_latest_committed_block()
        if tip.round_id > 0:
            ckpt_file = self.output_dir / f"global_round_{tip.round_id:02d}.pt"
            if ckpt_file.exists():
                ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                sd = ckpt.get("state_dict")
                if isinstance(sd, dict) and compute_deterministic_weight_hash(sd) == tip.global_weight_hash:
                    self.current_global_weights = sd
                    self.global_weights_by_round[tip.round_id] = sd

    # =========================================================================
    # Server Lifecycle & Peer Readiness
    # =========================================================================
    def start(self) -> None:
        port = int(self.endpoint.split(":")[-1])
        bind_addr = f"0.0.0.0:{port}"
        self.server = grpc.server(
            futures.ThreadPoolExecutor(max_workers=24),
            options=GRPC_STREAM_OPTIONS,
        )
        swarm_fl_pb2_grpc.add_SwarmNodeServiceServicer_to_server(self, self.server)
        self.server.add_insecure_port(bind_addr)
        self.server.start()
        self.running = True
        self.node_ready = True
        logger.info(
            f"[{self.node_id}] BFT Hospital Node listening on {bind_addr} | "
            f"ModalityMask={self.modality_mask} | Quorum={self.hotstuff.quorum}/{self.hotstuff.n} | "
            f"ZKP={self.zkp_backend} | Agg={self.agg_method} | Byzantine={self.byzantine_mode}"
        )

    def stop(self) -> None:
        self.running = False
        self.node_ready = False
        if self.server:
            self.server.stop(grace=0.5)
        self._bg_pool.shutdown(wait=False, cancel_futures=True)
        logger.info(f"[{self.node_id}] Hospital Node stopped.")

    def wait_for_peer_quorum(self, timeout: float = 30.0) -> bool:
        """Waits at cold-start until at least `2f+1` peers (including self) respond to `PingPeer`."""
        deadline = time.time() + timeout
        endpoints = self.genesis.endpoints_map
        while time.time() < deadline and self.running:
            ready_peers = {self.node_id}
            for pid, ep in endpoints.items():
                if pid == self.node_id:
                    continue
                try:
                    with grpc.insecure_channel(ep, options=GRPC_STREAM_OPTIONS) as ch:
                        stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                        pong = stub.PingPeer(
                            swarm_fl_pb2.PeerPing(
                                sender_id=self.node_id,
                                current_round=self.hotstuff.cur_round,
                                current_view=self.hotstuff.cur_view,
                            ),
                            timeout=1.5,
                        )
                        if pong.ready:
                            ready_peers.add(pid)
                except Exception:
                    pass
            if len(ready_peers) >= len(endpoints):
                logger.info(f"[{self.node_id}] All {len(ready_peers)}/{len(endpoints)} P2P peers online!")
                return True
            if len(ready_peers) >= self.hotstuff.quorum and (deadline - time.time()) < (timeout * 0.5):
                logger.info(
                    f"[{self.node_id}] P2P Quorum online ({len(ready_peers)}/{len(endpoints)}): {sorted(ready_peers)}"
                )
                return True
            time.sleep(0.4)
        return True

    # =========================================================================
    # Helper: Serialized Weight Cache & Round Projection Seed
    # =========================================================================
    def _get_serialized_global(self, round_id: int) -> tuple[str, bytes] | None:
        with self._lock:
            if round_id in self._serialized_global_cache:
                return self._serialized_global_cache[round_id]
            sd = self.global_weights_by_round.get(round_id)
            if sd is None:
                ckpt_file = self.output_dir / f"global_round_{round_id:02d}.pt"
                if ckpt_file.exists():
                    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                    sd = ckpt["state_dict"]
                    self.global_weights_by_round[round_id] = sd
            if sd is None:
                return None
            w_hash = compute_deterministic_weight_hash(sd)
            raw = serialize_tensor_dict(sd)
            # Keep bounded memory cache (latest 2 rounds + genesis)
            for old_r in list(self._serialized_global_cache.keys()):
                if old_r not in (0, round_id - 1, round_id):
                    self._serialized_global_cache.pop(old_r, None)
            self._serialized_global_cache[round_id] = (w_hash, raw)
            return w_hash, raw

    @staticmethod
    def _round_proj_seed(prev_block_hash: str, round_id: int) -> str:
        return f"FIAT_SHAMIR_PROJ_V1:{prev_block_hash}:{int(round_id)}"

    def _proj_exclude_prefixes(self) -> tuple[str, ...]:
        return ("stem.",) if self.agg_method == "fed_mscr" else ()

    def _count_local_dataset_samples(self) -> int:
        if not self.data_dir or not self.data_dir.exists():
            return 0
        npy_count = len(list(self.data_dir.glob("*_image.npy")))
        npz_count = len(list(self.data_dir.glob("*.npz")))
        return npy_count + npz_count

    def _apply_peer_registration(
        self,
        hospital_id: str,
        endpoint: str,
        pubkey_hex: str,
        modality_mask: list[float],
        initial_credit: float = 100.0,
    ) -> bool:
        hid = str(hospital_id)
        with self._lock:
            is_new = self.genesis.add_peer(
                hospital_id=hid,
                endpoint=str(endpoint),
                pubkey_hex=str(pubkey_hex),
                modality_mask=modality_mask,
            )
            self.hotstuff.add_peer(hid, str(pubkey_hex))
            tip = self.ledger.get_latest_committed_block()
            if hid not in tip.credit_scores:
                self.pending_new_peers[hid] = {
                    "hospital_id": hid,
                    "endpoint": str(endpoint),
                    "pubkey_hex": str(pubkey_hex),
                    "modality_mask": [float(x) for x in modality_mask],
                    "initial_credit": float(initial_credit),
                }
            return is_new

    def _reconfigure_for_trigger(
        self,
        agg_method: str | None = None,
        zkp_backend: str | None = None,
        run_mode: str | None = None,
        local_steps: int | None = None,
        sim_sleep_seconds: float | None = None,
    ) -> None:
        with self._lock:
            if agg_method:
                agg_norm = agg_method.lower().strip()
                if agg_norm in ("fed-ties", "ties", "fedties"):
                    agg_norm = "fed_ties"
                elif agg_norm in ("fed-mscr", "mscr", "fedmscr"):
                    agg_norm = "fed_mscr"
                self.agg_method = agg_norm
            if run_mode and run_mode.lower() in ("simulate", "deploy"):
                self.mode = run_mode.lower()
            if local_steps and local_steps > 0:
                self.local_steps = int(local_steps)
            if sim_sleep_seconds is not None and sim_sleep_seconds >= 0:
                self.sim_sleep_seconds = float(sim_sleep_seconds)
            if zkp_backend and zkp_backend.lower() in ("fast", "ezkl") and zkp_backend.lower() != self.zkp_backend:
                self.zkp_backend = zkp_backend.lower()
                self.zkp = SwarmZKPManager(
                    artifacts_dir=self.zkp_artifacts_dir,
                    proj_dim=self.genesis.proj_dim,
                    max_clients=self.genesis.effective_max_clients,
                    tau_sq=self.genesis.tau_sq,
                    backend=self.zkp_backend,
                )
            if self.agg_method in ("fed_ties", "fed_mscr"):
                self.zkp.ensure_leader_ties_ready()

    def _sync_hotstuff_peers_from_genesis(self) -> None:
        with self._lock:
            for pid, pinfo in self.genesis.peers.items():
                if pid not in self.hotstuff.pubkeys_map:
                    self.hotstuff.add_peer(pid, str(pinfo["pubkey_hex"]))
            tip = self.ledger.get_latest_committed_block()
            for pid in list(self.pending_new_peers.keys()):
                if pid in tip.credit_scores:
                    self.pending_new_peers.pop(pid, None)

    def sync_catchup_from_peers(self) -> None:
        """Synchronizes missing ledger blocks and downloads latest global model weights on boot/join."""
        self.current_phase = "SYNCING"
        self._sync_missing_blocks_from_peers()
        tip = self.ledger.get_latest_committed_block()
        local_hash = compute_deterministic_weight_hash(self.current_global_weights)
        if tip.round_id > 0 and local_hash != tip.global_weight_hash:
            logger.info(
                f"[{self.node_id}] Catch-up downloading Global Model R={tip.round_id} "
                f"(expected {tip.global_weight_hash[:12]}...)"
            )
            synced_sd = self._download_and_verify_global_weight(
                round_id=tip.round_id,
                expected_hash=tip.global_weight_hash,
                preferred_peer=tip.proposer_id,
            )
            with self._lock:
                self.current_global_weights = synced_sd
                self.global_weights_by_round[tip.round_id] = synced_sd
            ckpt_path = self.output_dir / f"global_round_{tip.round_id:02d}.pt"
            torch.save(
                {
                    "round_id": tip.round_id,
                    "block_hash": tip.compute_hash(),
                    "global_weight_hash": tip.global_weight_hash,
                    "proposer_id": tip.proposer_id,
                    "credit_scores": tip.credit_scores,
                    "state_dict": synced_sd,
                },
                ckpt_path,
            )
        self.current_phase = "IDLE"

    # =========================================================================
    # gRPC Servicer Handlers
    # =========================================================================
    def PingPeer(self, request, context):
        tip = self.ledger.get_latest_committed_block()
        return swarm_fl_pb2.PeerPong(
            ready=self.node_ready,
            responder_id=self.node_id,
            committed_round=tip.round_id,
            latest_block_hash=tip.compute_hash(),
        )

    def SyncBlocks(self, request, context):
        tip = self.ledger.get_latest_committed_block()
        records = self.ledger.export_records_from(int(request.from_round))
        return swarm_fl_pb2.SyncBlocksResponse(
            blocks_json=records,
            latest_round=tip.round_id,
        )

    def GetLedger(self, request, context):
        tip = self.ledger.get_latest_committed_block()
        records = self.ledger.export_ledger_view(int(request.from_round))
        return swarm_fl_pb2.SyncBlocksResponse(
            blocks_json=records,
            latest_round=tip.round_id,
        )

    def GetNodeStatus(self, request, context):
        tip = self.ledger.get_latest_committed_block()
        with self._lock:
            peers_copy = copy.deepcopy(self.genesis.peers)
            phase = self.current_phase
            in_prog = self.round_in_progress
            last_err = self.last_error
            tx_b = self.bytes_sent
            rx_b = self.bytes_received
            t_loss = self.last_train_loss
            conn_cnt = len(self.seen_peers)
        credit = float(tip.credit_scores.get(self.node_id, 100.0))
        return swarm_fl_pb2.NodeStatusResponse(
            hospital_id=self.node_id,
            ready=self.node_ready,
            committed_round=tip.round_id,
            current_round=self.hotstuff.cur_round,
            current_view=self.hotstuff.cur_view,
            current_phase=phase,
            agg_method=self.agg_method,
            zkp_backend=self.zkp_backend,
            run_mode=self.mode,
            credit_score=credit,
            modality_mask=list(self.modality_mask),
            latest_block_hash=tip.compute_hash(),
            latest_global_weight_hash=tip.global_weight_hash,
            total_peers=self.hotstuff.n,
            quorum_size=self.hotstuff.quorum,
            local_dataset_count=self._count_local_dataset_samples(),
            peers_json=json.dumps(peers_copy, sort_keys=True),
            round_in_progress=in_prog,
            last_error=last_err,
            bytes_sent=tx_b,
            bytes_received=rx_b,
            last_train_loss=t_loss,
            connected_peers=conn_cnt,
            uptime_seconds=round(max(0.0, time.time() - self.started_at), 2),
        )

    def GetPeerRegistry(self, request, context):
        tip = self.ledger.get_latest_committed_block()
        with self._lock:
            gen_dict = self.genesis.to_dict()
        return swarm_fl_pb2.PeerRegistryResponse(
            genesis_json=json.dumps(gen_dict, sort_keys=True),
            latest_round=tip.round_id,
            latest_block_hash=tip.compute_hash(),
            latest_global_weight_hash=tip.global_weight_hash,
        )

    def RegisterPeer(self, request, context):
        hid = str(request.hospital_id).strip()
        ep = str(request.endpoint).strip()
        pub = str(request.pubkey_hex).strip()
        mask = [float(x) for x in request.modality_mask] if request.modality_mask else [1.0, 1.0, 1.0, 1.0]
        init_credit = float(request.initial_credit) if request.initial_credit > 0 else 100.0

        if not hid or not ep or not pub:
            return swarm_fl_pb2.RegisterPeerResponse(
                accepted=False,
                message="hospital_id, endpoint, and pubkey_hex are required",
                total_peers=self.hotstuff.n,
                quorum_size=self.hotstuff.quorum,
            )

        if len(self.genesis.peers) >= self.genesis.effective_max_clients and hid not in self.genesis.peers:
            return swarm_fl_pb2.RegisterPeerResponse(
                accepted=False,
                message=f"Network reached max_clients capacity ({self.genesis.effective_max_clients})",
                total_peers=self.hotstuff.n,
                quorum_size=self.hotstuff.quorum,
            )

        is_new = self._apply_peer_registration(hid, ep, pub, mask, init_credit)

        if request.propagate:
            for pid, pep in list(self.genesis.endpoints_map.items()):
                if pid in (self.node_id, hid):
                    continue
                try:
                    with grpc.insecure_channel(pep, options=GRPC_STREAM_OPTIONS) as ch:
                        stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                        stub.RegisterPeer(
                            swarm_fl_pb2.RegisterPeerRequest(
                                hospital_id=hid,
                                endpoint=ep,
                                pubkey_hex=pub,
                                modality_mask=mask,
                                initial_credit=init_credit,
                                propagate=False,
                            ),
                            timeout=3.0,
                        )
                except Exception as exc:
                    logger.warning(f"[{self.node_id}] Failed to propagate RegisterPeer('{hid}') to '{pid}': {exc}")

        return swarm_fl_pb2.RegisterPeerResponse(
            accepted=True,
            message=("Admitted new hospital peer" if is_new else "Updated existing hospital peer"),
            total_peers=self.hotstuff.n,
            quorum_size=self.hotstuff.quorum,
        )

    def TriggerRound(self, request, context):
        tip = self.ledger.get_latest_committed_block()
        target_round = int(request.target_round) if int(request.target_round) > 0 else (tip.round_id + 1)
        if target_round <= tip.round_id:
            return swarm_fl_pb2.TriggerRoundResponse(
                accepted=False,
                message=f"Round {target_round} is already committed (tip={tip.round_id})",
                target_round=target_round,
            )

        if not self._round_exec_lock.acquire(blocking=False):
            return swarm_fl_pb2.TriggerRoundResponse(
                accepted=False,
                message="A training round is already in progress on this node",
                target_round=target_round,
            )

        self.round_in_progress = True
        self.last_error = ""
        self._reconfigure_for_trigger(
            agg_method=(str(request.agg_method) if request.agg_method else None),
            zkp_backend=(str(request.zkp_backend) if request.zkp_backend else None),
            run_mode=(str(request.run_mode) if request.run_mode else None),
            local_steps=(int(request.local_steps) if int(request.local_steps) > 0 else None),
            sim_sleep_seconds=(float(request.sim_sleep_seconds) if request.sim_sleep_seconds > 0 else None),
        )

        def _run_bg():
            try:
                self.execute_round(target_round)
            except Exception as exc:
                self.last_error = str(exc)
                logger.error(f"[{self.node_id}] Triggered Round {target_round} failed: {exc}", exc_info=True)
            finally:
                self.current_phase = "IDLE"
                self.round_in_progress = False
                self._round_exec_lock.release()

        self._bg_pool.submit(_run_bg)
        return swarm_fl_pb2.TriggerRoundResponse(
            accepted=True,
            message=f"Triggered Round {target_round} ({self.agg_method}, zkp={self.zkp_backend}, mode={self.mode})",
            target_round=target_round,
        )

    def DownloadGlobalWeight(self, request, context):
        r_id = int(request.round_id)
        item = self._get_serialized_global(r_id)
        if item is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"Global weight for round {r_id} not available on {self.node_id}")
        w_hash, raw = item
        total = len(raw)
        with self._lock:
            self.bytes_sent += total
            if request.requester_id and request.requester_id in self.genesis.peers:
                self.seen_peers.add(str(request.requester_id))
        for offset in range(0, total, CHUNK_SIZE_BYTES):
            yield swarm_fl_pb2.WeightChunk(
                data_chunk=raw[offset : offset + CHUNK_SIZE_BYTES],
                expected_sha256=w_hash if offset == 0 else "",
                total_bytes=total if offset == 0 else 0,
            )

    def SubmitClientUpdate(self, request_iterator, context):
        """HTTP/2 Client-Streaming RPC: Receives hospital delta_w + ZKP and returns SignedReceipt."""
        meta: swarm_fl_pb2.ClientUpdateMeta | None = None
        buf = bytearray()

        for chunk in request_iterator:
            which = chunk.WhichOneof("payload")
            if which == "meta":
                meta = chunk.meta
            elif which == "data_chunk":
                buf.extend(chunk.data_chunk)

        if meta is None:
            return swarm_fl_pb2.SignedReceipt(accepted=False, reject_reason="Missing ClientUpdateMeta")

        r_id = int(meta.round_id)
        v_num = int(meta.view_number)
        hid = str(meta.hospital_id)

        # Simulated Leader Crash fault injection in View 0
        if self.byzantine_mode == "leader_crash" and v_num == 0:
            time.sleep(0.2)
            context.abort(grpc.StatusCode.UNAVAILABLE, f"Simulated leader crash on {self.node_id}")

        with self._lock:
            if (r_id, v_num) in self.closed_rv:
                return swarm_fl_pb2.SignedReceipt(
                    accepted=False,
                    reject_reason=f"Collection window closed for (R={r_id}, V={v_num})",
                    round_id=r_id,
                    view_number=v_num,
                    hospital_id=hid,
                    leader_id=self.node_id,
                )

        pub_hex = self.genesis.pubkeys_map.get(hid, "")
        sig_msg = canonical_client_update_msg(
            round_id=r_id,
            view_number=v_num,
            hospital_id=hid,
            base_weight_hash=meta.base_weight_hash,
            commitment_ci=meta.commitment_ci,
            nonce=meta.nonce,
        )
        if not verify_signature(pub_hex, sig_msg, bytes(meta.client_signature)):
            return swarm_fl_pb2.SignedReceipt(
                accepted=False,
                reject_reason="Invalid client Ed25519 signature",
                round_id=r_id,
                view_number=v_num,
                hospital_id=hid,
                leader_id=self.node_id,
            )

        raw_delta_bytes = bytes(buf)
        computed_ci = compute_delta_commitment(raw_delta_bytes, meta.nonce)
        if computed_ci != meta.commitment_ci:
            return swarm_fl_pb2.SignedReceipt(
                accepted=False,
                reject_reason="Commitment C_i mismatch against streamed delta bytes",
                round_id=r_id,
                view_number=v_num,
                hospital_id=hid,
                leader_id=self.node_id,
            )

        try:
            delta_sd = deserialize_tensor_dict(raw_delta_bytes)
        except Exception as exc:
            return swarm_fl_pb2.SignedReceipt(
                accepted=False,
                reject_reason=f"Corrupted delta tensor stream: {exc}",
                round_id=r_id,
                view_number=v_num,
                hospital_id=hid,
                leader_id=self.node_id,
            )

        ts_ms = int(time.time() * 1000)
        with self._lock:
            self.bytes_received += len(raw_delta_bytes) + len(meta.zkp_proof_client)
            self.seen_peers.add(hid)
            if meta.train_seconds > 0:
                prev_ema = self.expected_train_times.get(hid, float(meta.train_seconds))
                self.expected_train_times[hid] = update_ema_latency(prev_ema, float(meta.train_seconds))

            self.submissions_by_rv[(r_id, v_num)][hid] = {
                "hospital_id": hid,
                "round_id": r_id,
                "view_number": v_num,
                "nonce": str(meta.nonce),
                "base_weight_hash": str(meta.base_weight_hash),
                "commitment_ci": str(meta.commitment_ci),
                "zkp_proof_bytes": bytes(meta.zkp_proof_client),
                "client_sig_hex": bytes(meta.client_signature).hex(),
                "delta_sd": delta_sd,
                "train_seconds": float(meta.train_seconds),
                "train_loss": float(meta.train_loss),
                "payload_bytes": len(raw_delta_bytes),
            }

        receipt_msg = canonical_receipt_msg(
            round_id=r_id,
            view_number=v_num,
            hospital_id=hid,
            leader_id=self.node_id,
            commitment_ci=meta.commitment_ci,
            timestamp_ms=ts_ms,
            accepted=True,
        )
        leader_sig = sign_bytes(self.privkey_hex, receipt_msg)
        logger.info(
            f"[{self.node_id} (LEADER R={r_id},V={v_num})] Issued SignedReceipt to '{hid}' "
            f"(size={len(raw_delta_bytes)/1024:.1f} KiB, C_i={meta.commitment_ci[:12]}...)"
        )
        return swarm_fl_pb2.SignedReceipt(
            accepted=True,
            reject_reason="",
            round_id=r_id,
            view_number=v_num,
            hospital_id=hid,
            leader_id=self.node_id,
            commitment_ci=meta.commitment_ci,
            timestamp_ms=ts_ms,
            leader_signature=leader_sig,
        )

    def SendConsensusMessage(self, request, context):
        msg_type = str(request.msg_type)
        r_id = int(request.round_id)
        v_num = int(request.view_number)
        sender = str(request.sender_id)
        payload_bytes = bytes(request.payload_json)

        pub_hex = self.genesis.pubkeys_map.get(sender, "")
        env_msg = canonical_envelope_msg(msg_type, r_id, v_num, sender, payload_bytes)
        if not verify_signature(pub_hex, env_msg, bytes(request.signature)):
            return swarm_fl_pb2.ConsensusAck(ok=False, message="Invalid ConsensusEnvelope signature")

        # Simulate crashed leader ignoring consensus traffic in View 0
        if self.byzantine_mode == "leader_crash" and v_num == 0 and msg_type.endswith("_VOTE"):
            return swarm_fl_pb2.ConsensusAck(ok=False, message="Leader crashed")

        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
        except Exception as exc:
            return swarm_fl_pb2.ConsensusAck(ok=False, message=f"Invalid JSON: {exc}")

        with self._lock:
            self.bytes_received += len(payload_bytes)
            if sender in self.genesis.peers:
                self.seen_peers.add(sender)

        self._bg_pool.submit(self._handle_consensus_async, msg_type, r_id, v_num, sender, payload)
        return swarm_fl_pb2.ConsensusAck(ok=True, message="Dispatched")

    # =========================================================================
    # Asynchronous HotStuff & Pacemaker Message Processor
    # =========================================================================
    def _send_envelope(self, target_id: str, msg_type: str, round_id: int, view_number: int, payload: dict[str, Any]) -> None:
        if not self.running:
            return
        payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if target_id == self.node_id:
            self._handle_consensus_async(msg_type, round_id, view_number, self.node_id, payload)
            return

        ep = self.genesis.endpoints_map.get(target_id)
        if not ep:
            return
        sig = sign_bytes(
            self.privkey_hex,
            canonical_envelope_msg(msg_type, round_id, view_number, self.node_id, payload_bytes),
        )
        env = swarm_fl_pb2.ConsensusEnvelope(
            msg_type=msg_type,
            round_id=round_id,
            view_number=view_number,
            sender_id=self.node_id,
            payload_json=payload_bytes,
            signature=sig,
        )
        try:
            with grpc.insecure_channel(ep, options=GRPC_STREAM_OPTIONS) as ch:
                swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch).SendConsensusMessage(env, timeout=4.0)
            with self._lock:
                self.bytes_sent += len(payload_bytes)
                self.seen_peers.add(target_id)
        except Exception as exc:
            logger.debug(f"[{self.node_id}] SendConsensusMessage({msg_type}) -> '{target_id}' failed: {exc}")

    def _broadcast_envelope(self, msg_type: str, round_id: int, view_number: int, payload: dict[str, Any], include_self: bool = False) -> None:
        for pid in self.genesis.peers.keys():
            if pid == self.node_id and not include_self:
                continue
            self._bg_pool.submit(self._send_envelope, pid, msg_type, round_id, view_number, payload)

    def _verify_leader_block_zkp(self, block: Block) -> bool:
        b_method = block.agg_method.lower().strip()
        if b_method in ("fed-ties", "ties", "fedties"):
            b_method = "fed_ties"
        elif b_method in ("fed-mscr", "mscr", "fedmscr"):
            b_method = "fed_mscr"
        if b_method != self.agg_method:
            logger.warning(
                f"[{self.node_id}] Block agg_method '{block.agg_method}' != local '{self.agg_method}'"
            )
            return False
        if b_method in ("fed_ties", "fed_mscr"):
            return self.zkp.verify_leader_ties_proof(
                proof_b64=block.zkp_proof_aggr_b64,
                expected_w_prev_proj=block.w_prev_proj,
                claimed_w_next_proj=block.w_next_proj,
                round_id=block.round_id,
                proposer_id=block.proposer_id,
                global_weight_hash=block.global_weight_hash,
                expected_active_clients=len(block.included_commitments),
            )
        return self.zkp.verify_leader_proof(
            proof_b64=block.zkp_proof_aggr_b64,
            expected_w_prev_proj=block.w_prev_proj,
            claimed_w_next_proj=block.w_next_proj,
            round_id=block.round_id,
            proposer_id=block.proposer_id,
            global_weight_hash=block.global_weight_hash,
            expected_active_clients=len(block.included_commitments),
        )

    def _trigger_view_change(self, round_id: int, target_view: int, failed_leader_id: str, reason: str) -> None:
        logger.warning(
            f"[{self.node_id}] Broadcasting NEW_VIEW for Round {round_id} -> View {target_view} "
            f"(failed_leader='{failed_leader_id}', reason={reason})"
        )
        with self._lock:
            h_qc = self.hotstuff.high_qc.to_dict() if self.hotstuff.high_qc else None
        payload = {
            "round_id": round_id,
            "target_view": target_view,
            "failed_leader_id": failed_leader_id,
            "reason": reason,
            "high_qc": h_qc,
        }
        self._broadcast_envelope("NEW_VIEW", round_id, target_view, payload, include_self=True)

    def _handle_consensus_async(
        self,
        msg_type: str,
        r_id: int,
        v_num: int,
        sender: str,
        payload: dict[str, Any],
    ) -> None:
        try:
            tip = self.ledger.get_latest_committed_block()
            if r_id <= tip.round_id and msg_type != "DECIDE":
                return

            if msg_type == "PUBLIC_COMMIT":
                self.hotstuff.record_public_commit(r_id, payload)
                return

            if msg_type == "NEW_VIEW":
                target_v = int(payload.get("target_view", v_num))
                failed_ldr = str(payload.get("failed_leader_id", ""))
                reached = self.hotstuff.record_new_view(r_id, target_v, sender, payload)
                if reached and target_v > self.hotstuff.cur_view:
                    self.hotstuff.advance_to_view(r_id, target_v, failed_leader_id=failed_ldr)
                    self.view_change_events[r_id].set()
                return

            if msg_type == "PREPARE":
                self.current_phase = "PREPARE"
                block = Block.from_dict(payload["block"])
                # Also verify block's w_prev_proj matches our own local global weights projection!
                proj_seed = self._round_proj_seed(tip.compute_hash(), r_id)
                excl = self._proj_exclude_prefixes()
                with self._lock:
                    local_base_sd = self.global_weights_by_round.get(tip.round_id, self.current_global_weights)
                true_prev_proj = extract_fiat_shamir_projection(
                    local_base_sd, proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
                ).squeeze(0).tolist()
                if len(block.w_prev_proj) != len(true_prev_proj) or max(
                    abs(a - b) for a, b in zip(block.w_prev_proj, true_prev_proj)
                ) > 1e-3:
                    logger.warning(f"[{self.node_id}] Rejecting PREPARE: w_prev_proj mismatch against true global weights!")
                    self._trigger_view_change(r_id, v_num + 1, block.proposer_id, "w_prev_proj_mismatch")
                    return

                ok, reason = self.hotstuff.register_and_audit_proposal(block, tip, self._verify_leader_block_zkp)
                if not ok:
                    logger.warning(f"[{self.node_id}] REJECTED Block R={r_id},V={v_num} from '{sender}': {reason}")
                    self._trigger_view_change(r_id, v_num + 1, block.proposer_id, reason)
                    return

                b_hash = block.compute_hash()
                vote_sig = self.hotstuff.sign_vote("PREPARE", r_id, v_num, b_hash)
                logger.info(f"[{self.node_id}] Audited Block R={r_id},V={v_num} OK -> Sending PREPARE_VOTE to '{block.proposer_id}'")
                self._send_envelope(
                    block.proposer_id,
                    "PREPARE_VOTE",
                    r_id,
                    v_num,
                    {"block_hash": b_hash, "sig_hex": vote_sig},
                )
                return

            if msg_type == "PREPARE_VOTE":
                qc = self.hotstuff.add_vote("PREPARE", r_id, v_num, str(payload["block_hash"]), sender, str(payload["sig_hex"]))
                if qc is not None:
                    with self._lock:
                        phase_key = (r_id, v_num, "PRE_COMMIT")
                        if phase_key in self._broadcasted_phases:
                            return
                        self._broadcasted_phases.add(phase_key)
                    self.hotstuff.on_pre_commit_qc(qc)
                    my_pc_sig = self.hotstuff.sign_vote("PRE_COMMIT", r_id, v_num, qc.block_hash)
                    self.hotstuff.add_vote("PRE_COMMIT", r_id, v_num, qc.block_hash, self.node_id, my_pc_sig)
                    logger.info(f"[{self.node_id} (LEADER)] Formed PrepareQC ({ len(qc.signatures) } votes) -> Broadcasting PRE_COMMIT")
                    self._broadcast_envelope("PRE_COMMIT", r_id, v_num, {"prepare_qc": qc.to_dict()})
                return

            if msg_type == "PRE_COMMIT":
                self.current_phase = "PRE_COMMIT"
                prep_qc = QuorumCertificate.from_dict(payload["prepare_qc"])
                ok, reason = self.hotstuff.on_pre_commit_qc(prep_qc)
                if not ok:
                    logger.warning(f"[{self.node_id}] Invalid PrepareQC from '{sender}': {reason}")
                    return
                vote_sig = self.hotstuff.sign_vote("PRE_COMMIT", r_id, v_num, prep_qc.block_hash)
                self._send_envelope(
                    sender,
                    "PRE_COMMIT_VOTE",
                    r_id,
                    v_num,
                    {"block_hash": prep_qc.block_hash, "sig_hex": vote_sig},
                )
                return

            if msg_type == "PRE_COMMIT_VOTE":
                qc = self.hotstuff.add_vote("PRE_COMMIT", r_id, v_num, str(payload["block_hash"]), sender, str(payload["sig_hex"]))
                if qc is not None:
                    with self._lock:
                        phase_key = (r_id, v_num, "COMMIT")
                        if phase_key in self._broadcasted_phases:
                            return
                        self._broadcasted_phases.add(phase_key)
                    self.hotstuff.on_commit_qc(qc)
                    my_c_sig = self.hotstuff.sign_vote("COMMIT", r_id, v_num, qc.block_hash)
                    self.hotstuff.add_vote("COMMIT", r_id, v_num, qc.block_hash, self.node_id, my_c_sig)
                    logger.info(f"[{self.node_id} (LEADER)] Formed PreCommitQC ({ len(qc.signatures) } votes) -> Broadcasting COMMIT")
                    self._broadcast_envelope("COMMIT", r_id, v_num, {"precommit_qc": qc.to_dict()})
                return

            if msg_type == "COMMIT":
                self.current_phase = "COMMIT"
                pc_qc = QuorumCertificate.from_dict(payload["precommit_qc"])
                ok, reason = self.hotstuff.on_commit_qc(pc_qc)
                if not ok:
                    logger.warning(f"[{self.node_id}] Invalid PreCommitQC from '{sender}': {reason}")
                    return
                vote_sig = self.hotstuff.sign_vote("COMMIT", r_id, v_num, pc_qc.block_hash)
                self._send_envelope(
                    sender,
                    "COMMIT_VOTE",
                    r_id,
                    v_num,
                    {"block_hash": pc_qc.block_hash, "sig_hex": vote_sig},
                )
                return

            if msg_type == "COMMIT_VOTE":
                qc = self.hotstuff.add_vote("COMMIT", r_id, v_num, str(payload["block_hash"]), sender, str(payload["sig_hex"]))
                if qc is not None:
                    with self._lock:
                        phase_key = (r_id, v_num, "DECIDE")
                        if phase_key in self._broadcasted_phases:
                            return
                        self._broadcasted_phases.add(phase_key)
                        blk = self.hotstuff.proposals.get((r_id, v_num))
                    if blk is None:
                        return
                    logger.info(
                        f"[{self.node_id} (LEADER)] Formed CommitQC ({len(qc.signatures)} votes) -> "
                        f"Broadcasting DECIDE for Block {r_id}!"
                    )
                    decide_payload = {"block": blk.to_dict(), "commit_qc": qc.to_dict()}
                    self._handle_consensus_async("DECIDE", r_id, v_num, self.node_id, decide_payload)
                    self._broadcast_envelope("DECIDE", r_id, v_num, decide_payload, include_self=False)
                return

            if msg_type == "DECIDE":
                blk = Block.from_dict(payload["block"])
                c_qc = QuorumCertificate.from_dict(payload["commit_qc"])
                if c_qc.phase != "COMMIT" or c_qc.block_hash != blk.compute_hash():
                    return
                if not c_qc.is_valid(self.hotstuff.quorum, self.genesis.pubkeys_map):
                    return
                appended = self.ledger.append_committed_block(blk, c_qc)
                if appended:
                    self.current_phase = "DECIDED"
                    if blk.new_peers:
                        for p in blk.new_peers:
                            self._apply_peer_registration(
                                hospital_id=str(p["hospital_id"]),
                                endpoint=str(p["endpoint"]),
                                pubkey_hex=str(p["pubkey_hex"]),
                                modality_mask=p.get("modality_mask", [1.0, 1.0, 1.0, 1.0]),
                                initial_credit=float(p.get("initial_credit", 100.0)),
                            )
                            self.pending_new_peers.pop(str(p["hospital_id"]), None)
                    self._sync_hotstuff_peers_from_genesis()
                    logger.info(
                        f"[{self.node_id}] [LEDGER COMMITTED] Block R={blk.round_id} (View {blk.view_number}) "
                        f"by '{blk.proposer_id}' | Hash={blk.compute_hash()[:12]}... | "
                        f"Credits={blk.credit_scores}"
                    )
                self.round_decided_events[blk.round_id].set()
                return

        except Exception as exc:
            logger.error(f"[{self.node_id}] Error handling {msg_type} (R={r_id},V={v_num}): {exc}", exc_info=True)

    # =========================================================================
    # Off-Chain Streaming Helpers (Upload Client Delta & Download Global Model)
    # =========================================================================
    def _stream_upload_to_leader(
        self,
        leader_id: str,
        round_id: int,
        view_number: int,
        base_weight_hash: str,
        update_bundle: dict[str, Any],
    ) -> bool:
        leader_ep = self.genesis.endpoints_map[leader_id]
        nonce = update_bundle["nonce"]
        commitment_ci = update_bundle["commitment_ci"]
        raw_bytes = update_bundle["delta_bytes"]
        zkp_bytes = update_bundle["zkp_proof_bytes"]
        train_sec = update_bundle["train_seconds"]

        sig_msg = canonical_client_update_msg(
            round_id=round_id,
            view_number=view_number,
            hospital_id=self.node_id,
            base_weight_hash=base_weight_hash,
            commitment_ci=commitment_ci,
            nonce=nonce,
        )
        client_sig = sign_bytes(self.privkey_hex, sig_msg)

        def _chunk_gen():
            yield swarm_fl_pb2.ClientUpdateChunk(
                meta=swarm_fl_pb2.ClientUpdateMeta(
                    round_id=round_id,
                    view_number=view_number,
                    hospital_id=self.node_id,
                    nonce=nonce,
                    base_weight_hash=base_weight_hash,
                    commitment_ci=commitment_ci,
                    zkp_proof_client=zkp_bytes,
                    client_signature=client_sig,
                    total_bytes=len(raw_bytes),
                    train_seconds=train_sec,
                    train_loss=float(update_bundle.get("train_loss", 0.0)),
                )
            )
            for off in range(0, len(raw_bytes), CHUNK_SIZE_BYTES):
                yield swarm_fl_pb2.ClientUpdateChunk(
                    data_chunk=raw_bytes[off : off + CHUNK_SIZE_BYTES]
                )

        receipt_ok = False
        try:
            with grpc.insecure_channel(leader_ep, options=GRPC_STREAM_OPTIONS) as ch:
                stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                receipt = stub.SubmitClientUpdate(
                    _chunk_gen(),
                    timeout=max(10.0, self.receipt_timeout_sec + len(raw_bytes) / (10 * 1024 * 1024)),
                )
            with self._lock:
                self.bytes_sent += len(raw_bytes) + len(zkp_bytes)
                self.seen_peers.add(leader_id)
            if receipt.accepted:
                leader_pub = self.genesis.pubkeys_map.get(leader_id, "")
                rec_msg = canonical_receipt_msg(
                    round_id=round_id,
                    view_number=view_number,
                    hospital_id=self.node_id,
                    leader_id=leader_id,
                    commitment_ci=commitment_ci,
                    timestamp_ms=int(receipt.timestamp_ms),
                    accepted=True,
                )
                if verify_signature(leader_pub, rec_msg, bytes(receipt.leader_signature)):
                    self.hotstuff.record_my_receipt(
                        round_id,
                        view_number,
                        {
                            "accepted": True,
                            "leader_id": leader_id,
                            "commitment_ci": commitment_ci,
                            "timestamp_ms": int(receipt.timestamp_ms),
                            "leader_sig_hex": bytes(receipt.leader_signature).hex(),
                        },
                    )
                    receipt_ok = True
                    logger.info(
                        f"[{self.node_id}] Verified SignedReceipt from Leader '{leader_id}' "
                        f"for (R={round_id}, V={view_number})"
                    )
                else:
                    logger.warning(f"[{self.node_id}] Invalid SignedReceipt signature from '{leader_id}'!")
            else:
                logger.warning(
                    f"[{self.node_id}] Leader '{leader_id}' rejected submission: {receipt.reject_reason}"
                )
        except Exception as exc:
            logger.warning(
                f"[{self.node_id}] Upload / SignedReceipt timeout from Leader '{leader_id}' "
                f"(R={round_id}, V={view_number}): {exc}"
            )

        # Broadcast lightweight PUBLIC_COMMIT to all Replicas (proves timely submission & prevents silent censorship!)
        # Note: Only honest updates broadcast PUBLIC_COMMIT; if Leader withheld receipt OR accepted receipt,
        # peers can verify whether Leader unlawfully drops this honest hospital from Block R.
        if self.byzantine_mode == "none":
            zkp_sha = hashlib.sha256(zkp_bytes).hexdigest()
            pc_msg = canonical_public_commit_msg(round_id, self.node_id, commitment_ci, zkp_sha)
            pc_sig = sign_hex(self.privkey_hex, pc_msg)
            self._broadcast_envelope(
                "PUBLIC_COMMIT",
                round_id,
                view_number,
                {
                    "hospital_id": self.node_id,
                    "leader_id": leader_id,
                    "commitment_ci": commitment_ci,
                    "zkp_sha256": zkp_sha,
                    "sig_hex": pc_sig,
                    "timestamp": time.time(),
                },
                include_self=True,
            )

        return receipt_ok

    def _download_and_verify_global_weight(
        self,
        round_id: int,
        expected_hash: str,
        preferred_peer: str,
    ) -> dict[str, torch.Tensor]:
        candidate_peers = [preferred_peer] + [
            p for p in self.genesis.peers.keys() if p not in (preferred_peer, self.node_id)
        ]
        for pid in candidate_peers:
            ep = self.genesis.endpoints_map.get(pid)
            if not ep:
                continue
            try:
                buf = bytearray()
                with grpc.insecure_channel(ep, options=GRPC_STREAM_OPTIONS) as ch:
                    stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                    stream = stub.DownloadGlobalWeight(
                        swarm_fl_pb2.WeightDownloadRequest(
                            round_id=round_id,
                            requester_id=self.node_id,
                            expected_sha256=expected_hash,
                        ),
                        timeout=60.0,
                    )
                    for chunk in stream:
                        buf.extend(chunk.data_chunk)

                sd = deserialize_tensor_dict(bytes(buf))
                actual_hash = compute_deterministic_weight_hash(sd)
                if actual_hash == expected_hash:
                    with self._lock:
                        self.bytes_received += len(buf)
                        self.seen_peers.add(pid)
                    logger.info(
                        f"[{self.node_id}] Downloaded & SHA256-verified Global Model R={round_id} "
                        f"from '{pid}' ({len(buf)/1024:.1f} KiB, hash={actual_hash[:12]}...)"
                    )
                    return sd
                logger.error(
                    f"[{self.node_id}] Global weight SHA256 mismatch from '{pid}': "
                    f"expected {expected_hash[:12]} != got {actual_hash[:12]}"
                )
            except Exception as exc:
                logger.warning(f"[{self.node_id}] DownloadGlobalWeight(R={round_id}) from '{pid}' failed: {exc}")

        raise RuntimeError(f"[{self.node_id}] Could not download verified Global Model for Round {round_id}!")

    def _sync_missing_blocks_from_peers(self) -> None:
        tip = self.ledger.get_latest_committed_block()
        for pid, ep in self.genesis.endpoints_map.items():
            if pid == self.node_id:
                continue
            try:
                with grpc.insecure_channel(ep, options=GRPC_STREAM_OPTIONS) as ch:
                    stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                    resp = stub.SyncBlocks(
                        swarm_fl_pb2.SyncBlocksRequest(
                            from_round=tip.round_id + 1,
                            requester_id=self.node_id,
                        ),
                        timeout=3.0,
                    )
                    if resp.blocks_json:
                        imported = self.ledger.import_synced_records(
                            list(resp.blocks_json), quorum_size=self.hotstuff.quorum
                        )
                        if imported > 0:
                            self._sync_hotstuff_peers_from_genesis()
                            new_tip = self.ledger.get_latest_committed_block()
                            logger.info(
                                f"[{self.node_id}] Synced {imported} committed blocks from '{pid}' -> tip R={new_tip.round_id}"
                            )
                            for r in range(tip.round_id + 1, new_tip.round_id + 1):
                                self.round_decided_events[r].set()
            except Exception:
                pass

    # =========================================================================
    # 5-Phase Closed-Loop Execution per Training Round R
    # =========================================================================
    def execute_round(self, round_id: int) -> Block:
        """Executes Phases 0 -> 4 for Training Round `round_id` until `Block R` is committed."""
        # ── Phase 0: Ledger Sync, Weight Integrity Verification & Election ──
        self.current_phase = "SYNCING"
        self._sync_missing_blocks_from_peers()
        last_block = self.ledger.get_latest_committed_block()
        if last_block.round_id >= round_id:
            self.current_phase = "IDLE"
            return self.ledger.get_block_by_round(round_id) or last_block

        self.hotstuff.reset_for_round(round_id)
        local_hash = compute_deterministic_weight_hash(self.current_global_weights)
        if local_hash != last_block.global_weight_hash:
            logger.info(f"[{self.node_id}] Syncing missing global weights for Round {last_block.round_id}...")
            synced_sd = self._download_and_verify_global_weight(
                round_id=last_block.round_id,
                expected_hash=last_block.global_weight_hash,
                preferred_peer=last_block.proposer_id,
            )
            with self._lock:
                self.current_global_weights = synced_sd
                self.global_weights_by_round[last_block.round_id] = synced_sd

        proj_seed = self._round_proj_seed(last_block.compute_hash(), round_id)
        excl = self._proj_exclude_prefixes()
        w_prev_proj = extract_fiat_shamir_projection(
            self.current_global_weights, proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
        )

        # ── Phase 1: Frozen-BN Local Training & Client ZKP Generation ──
        self.current_phase = "LOCAL_TRAIN"
        logger.info(
            f"[{self.node_id}] === Starting Round {round_id} Phase 1 (Local Train + ZKP) | "
            f"Credits={last_block.credit_scores.get(self.node_id, 100.0):.1f} ==="
        )
        t_start = time.time()
        local_metrics: dict[str, Any] = {}
        local_sd, delta_sd, _ = train_hospital_local_step(
            global_sd=self.current_global_weights,
            hospital_id=self.node_id,
            round_id=round_id,
            modality_mask=self.modality_mask,
            mode=self.mode,
            sim_sleep_seconds=self.sim_sleep_seconds,
            local_steps=self.local_steps,
            max_delta_l2=(self.genesis.tau_sq ** 0.5) * 0.6,
            fedprox_mu=(self.fedprox_mu if self.agg_method == "fedprox" else 0.0),
            data_dir=self.data_dir,
            metrics_out=local_metrics,
        )
        with self._lock:
            self.last_train_loss = float(local_metrics.get("avg_train_loss", 0.0))

        # Optional Byzantine Client Fault Injection (Section 8 & 9 Verification)
        if self.byzantine_mode == "poison_gradient":
            logger.warning(f"[{self.node_id}] [BYZANTINE] Injecting huge poisoned gradient (50x scale)!")
            delta_sd = {k: (v * 50.0).contiguous() for k, v in delta_sd.items()}
            # Ensure projection L2^2 strictly exceeds tau_sq even on small models
            for k in delta_sd:
                delta_sd[k] = delta_sd[k] + float((self.genesis.tau_sq ** 0.5) * 2.0)
            local_sd = apply_trainable_delta(self.current_global_weights, delta_sd)

        delta_proj = extract_fiat_shamir_projection(
            delta_sd, proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
        )
        local_proj = extract_fiat_shamir_projection(
            local_sd, proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
        )

        delta_bytes = serialize_tensor_dict(delta_sd)
        nonce = os.urandom(16).hex()
        commitment_ci = compute_delta_commitment(delta_bytes, nonce)

        if self.byzantine_mode == "lazy_replay":
            logger.warning(f"[{self.node_id}] [BYZANTINE] Injecting replayed/stale ZKP witness!")
            fake_wg = w_prev_proj + 5.0
            zkp_proof_bytes = self.zkp.generate_client_proof(
                fake_wg, delta_proj, fake_wg + delta_proj,
                round_id=max(0, round_id - 1),
                hospital_id=self.node_id,
                commitment_ci=commitment_ci,
                nonce=nonce,
            )
        else:
            zkp_proof_bytes = self.zkp.generate_client_proof(
                w_prev_proj, delta_proj, local_proj,
                round_id=round_id,
                hospital_id=self.node_id,
                commitment_ci=commitment_ci,
                nonce=nonce,
            )

        train_prove_elapsed = time.time() - t_start
        update_bundle = {
            "delta_sd": delta_sd,
            "delta_bytes": delta_bytes,
            "nonce": nonce,
            "commitment_ci": commitment_ci,
            "zkp_proof_bytes": zkp_proof_bytes,
            "train_seconds": train_prove_elapsed,
            "train_loss": float(local_metrics.get("avg_train_loss", 0.0)),
        }
        self.my_round_update_cache[round_id] = update_bundle

        # ── Phases 2, 3 & 4: View-Loop until DECIDE(CommitQC) ──
        decided_ev = self.round_decided_events[round_id]
        submitted_views: set[int] = set()
        proposed_views: set[int] = set()

        while not decided_ev.is_set() and self.running:
            cur_view = self.hotstuff.cur_view
            self.view_change_events[round_id].clear()
            leader_id = self.hotstuff.get_expected_leader(round_id, cur_view, last_block)

            if self.node_id == leader_id and cur_view not in proposed_views:
                proposed_views.add(cur_view)
                self._execute_leader_view(
                    round_id=round_id,
                    view_number=cur_view,
                    last_block=last_block,
                    w_prev_proj=w_prev_proj,
                    proj_seed=proj_seed,
                    own_bundle=update_bundle,
                )
            elif self.node_id != leader_id and cur_view not in submitted_views:
                submitted_views.add(cur_view)
                logger.info(
                    f"[{self.node_id}] Round {round_id} View {cur_view} -> Leader is '{leader_id}'. Streaming update..."
                )
                self._stream_upload_to_leader(
                    leader_id=leader_id,
                    round_id=round_id,
                    view_number=cur_view,
                    base_weight_hash=last_block.global_weight_hash,
                    update_bundle=update_bundle,
                )

            # Wait for DECIDE or View-Change up to Pacemaker timeout T_next_view
            t_next_view = self.t_collect_default + self.t_next_view_margin
            wait_start = time.time()
            while time.time() - wait_start < t_next_view and not decided_ev.is_set() and self.running:
                if self.view_change_events[round_id].is_set() or self.hotstuff.cur_view > cur_view:
                    break
                if decided_ev.wait(timeout=0.4):
                    break
                # Periodic peer ledger sync fallback in case DECIDE packet dropped
                if int((time.time() - wait_start) * 10) % 15 == 0:
                    self._sync_missing_blocks_from_peers()

            if not decided_ev.is_set() and self.hotstuff.cur_view == cur_view and self.running:
                # Pacemaker timeout expired without CommitQC -> broadcast NEW_VIEW(cur_view + 1)
                self._trigger_view_change(round_id, cur_view + 1, leader_id, "pacemaker_timeout")
                # Allow brief window for NEW_VIEW quorum or advance locally if timeout persists
                self.view_change_events[round_id].wait(timeout=1.5)
                if self.hotstuff.cur_view == cur_view and not decided_ev.is_set():
                    self.hotstuff.advance_to_view(round_id, cur_view + 1, failed_leader_id=leader_id)

        # ── Post-Commit: Synchronize Global Weights for Round R ──
        committed_block = self.ledger.get_block_by_round(round_id)
        if committed_block is None:
            self._sync_missing_blocks_from_peers()
            committed_block = self.ledger.get_block_by_round(round_id)
        assert committed_block is not None, f"Round {round_id} decided event set without committed block!"

        with self._lock:
            have_sd = self.global_weights_by_round.get(round_id)
        if have_sd is None or compute_deterministic_weight_hash(have_sd) != committed_block.global_weight_hash:
            have_sd = self._download_and_verify_global_weight(
                round_id=round_id,
                expected_hash=committed_block.global_weight_hash,
                preferred_peer=committed_block.proposer_id,
            )
            with self._lock:
                self.global_weights_by_round[round_id] = have_sd

        with self._lock:
            self.current_global_weights = have_sd
            # Prune old round dicts to bound RAM
            for old_r in list(self.global_weights_by_round.keys()):
                if old_r not in (0, round_id - 1, round_id):
                    self.global_weights_by_round.pop(old_r, None)

        ckpt_path = self.output_dir / f"global_round_{round_id:02d}.pt"
        torch.save(
            {
                "round_id": round_id,
                "block_hash": committed_block.compute_hash(),
                "global_weight_hash": committed_block.global_weight_hash,
                "proposer_id": committed_block.proposer_id,
                "credit_scores": committed_block.credit_scores,
                "state_dict": have_sd,
            },
            ckpt_path,
        )
        self.current_phase = "IDLE"
        return committed_block

    # =========================================================================
    # Leader Execution for (round_id, view_number): Phase 3 + Phase 4 Proposal
    # =========================================================================
    def _execute_leader_view(
        self,
        round_id: int,
        view_number: int,
        last_block: Block,
        w_prev_proj: torch.Tensor,
        proj_seed: str,
        own_bundle: dict[str, Any],
    ) -> None:
        if self.byzantine_mode == "leader_crash" and view_number == 0:
            logger.warning(
                f"[{self.node_id} (LEADER)] [BYZANTINE] Simulating leader crash in (R={round_id}, V=0)!"
            )
            return

        logger.info(
            f"====================================================================\n"
            f"[{self.node_id}] *** ELECTED LEADER FOR ROUND {round_id} (VIEW {view_number}) ***\n"
            f"===================================================================="
        )

        # Register Leader's own signed update
        own_msg = canonical_client_update_msg(
            round_id=round_id,
            view_number=view_number,
            hospital_id=self.node_id,
            base_weight_hash=last_block.global_weight_hash,
            commitment_ci=own_bundle["commitment_ci"],
            nonce=own_bundle["nonce"],
        )
        own_sig_hex = sign_hex(self.privkey_hex, own_msg)
        with self._lock:
            self.expected_train_times[self.node_id] = own_bundle["train_seconds"]
            self.submissions_by_rv[(round_id, view_number)][self.node_id] = {
                "hospital_id": self.node_id,
                "round_id": round_id,
                "view_number": view_number,
                "nonce": own_bundle["nonce"],
                "base_weight_hash": last_block.global_weight_hash,
                "commitment_ci": own_bundle["commitment_ci"],
                "zkp_proof_bytes": own_bundle["zkp_proof_bytes"],
                "client_sig_hex": own_sig_hex,
                "delta_sd": own_bundle["delta_sd"],
                "train_seconds": own_bundle["train_seconds"],
                "train_loss": float(own_bundle.get("train_loss", 0.0)),
                "payload_bytes": len(own_bundle["delta_bytes"]),
            }

        # Dynamic T_collect window (85th percentile of observed hospital durations or default)
        with self._lock:
            if len(self.expected_train_times) >= 2:
                _, t_collect = calculate_percentile_deadline(
                    self.expected_train_times, quorum_threshold=0.85, beta_network=0.25
                )
                t_collect = max(self.t_collect_default, t_collect)
            else:
                t_collect = self.t_collect_default

        self.current_phase = "COLLECTING"
        wait_start = time.time()
        while time.time() - wait_start < t_collect and self.running:
            if self.round_decided_events[round_id].is_set() or self.hotstuff.cur_view > view_number:
                return
            with self._lock:
                cur_subs = len(self.submissions_by_rv[(round_id, view_number)])
            if cur_subs >= self.hotstuff.n:
                break
            time.sleep(0.15)

        with self._lock:
            self.closed_rv.add((round_id, view_number))
            subs_snapshot = dict(self.submissions_by_rv[(round_id, view_number)])

        # ── Phase 3: ZKP Verification, Slashing & OPCM/FedAvg/Fed-TIES/Fed-MSCR Aggregation ──
        self.current_phase = "AGGREGATING"
        excl = self._proj_exclude_prefixes()
        valid_deltas: dict[str, dict[str, torch.Tensor]] = {}
        included_commitments: list[dict[str, Any]] = []
        slash_records: list[dict[str, Any]] = []

        # Record faulty prior-view leaders if view_number > 0
        for prev_v in range(view_number):
            failed_ldr = self.hotstuff.get_expected_leader(round_id, prev_v, last_block)
            slash_records.append({
                "hospital_id": failed_ldr,
                "reason": "FAULTY_LEADER",
                "failed_view": prev_v,
            })

        for hid in sorted(subs_snapshot.keys()):
            sub = subs_snapshot[hid]
            c_delta_proj = extract_fiat_shamir_projection(
                sub["delta_sd"], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
            )
            ok, reason = self.zkp.verify_client_proof(
                proof_bytes=sub["zkp_proof_bytes"],
                expected_w_global_proj=w_prev_proj,
                round_id=round_id,
                hospital_id=hid,
                commitment_ci=sub["commitment_ci"],
                nonce=sub["nonce"],
                actual_delta_proj=c_delta_proj,
            )
            if ok:
                valid_deltas[hid] = sub["delta_sd"]
                included_commitments.append({
                    "hospital_id": hid,
                    "view_number": int(sub["view_number"]),
                    "commitment_ci": sub["commitment_ci"],
                    "nonce": sub["nonce"],
                    "client_sig_hex": sub["client_sig_hex"],
                })
            else:
                logger.warning(
                    f"[{self.node_id} (LEADER)] SLASHING '{hid}' in Round {round_id}: ZKP failed ({reason})!"
                )
                slash_records.append({
                    "hospital_id": hid,
                    "reason": reason,
                    "evidence": {
                        "view_number": int(sub["view_number"]),
                        "base_weight_hash": sub["base_weight_hash"],
                        "commitment_ci": sub["commitment_ci"],
                        "nonce": sub["nonce"],
                        "client_sig_hex": sub["client_sig_hex"],
                    },
                })

        # Byzantine Leader Censorship fault injection: drop one honest peer that holds a valid SignedReceipt!
        if (
            self.byzantine_mode == "leader_censor"
            and view_number == 0
            and len(included_commitments) > self.hotstuff.quorum
        ):
            victims = [c["hospital_id"] for c in included_commitments if c["hospital_id"] != self.node_id]
            if victims:
                victim_id = victims[-1]
                logger.warning(
                    f"[{self.node_id} (LEADER)] [BYZANTINE] Unlawfully censoring honest hospital '{victim_id}'!"
                )
                valid_deltas.pop(victim_id, None)
                included_commitments = [c for c in included_commitments if c["hospital_id"] != victim_id]

        if len(valid_deltas) < self.hotstuff.quorum:
            logger.error(
                f"[{self.node_id} (LEADER)] Only {len(valid_deltas)}/{self.hotstuff.quorum} valid updates in "
                f"(R={round_id}, V={view_number}); cannot propose valid block."
            )
            return

        valid_order = sorted(valid_deltas.keys())
        # Collect any newly admitted peers that are not yet in last_block.credit_scores
        new_peers_for_block: list[dict[str, Any]] = []
        with self._lock:
            for pid in sorted(self.genesis.peers.keys()):
                if pid not in last_block.credit_scores:
                    pinfo = self.pending_new_peers.get(pid) or {
                        "hospital_id": pid,
                        "endpoint": str(self.genesis.peers[pid]["endpoint"]),
                        "pubkey_hex": str(self.genesis.peers[pid]["pubkey_hex"]),
                        "modality_mask": [float(x) for x in self.genesis.peers[pid].get("modality_mask", [1.0, 1.0, 1.0, 1.0])],
                        "initial_credit": 100.0,
                    }
                    new_peers_for_block.append(pinfo)
            client_masks = {
                cid: [float(x) for x in self.genesis.peers.get(cid, {}).get("modality_mask", [1.0, 1.0, 1.0, 1.0])]
                for cid in valid_order
            }

        eff_credit_map = dict(last_block.credit_scores)
        for p in new_peers_for_block:
            eff_credit_map.setdefault(str(p["hospital_id"]), float(p.get("initial_credit", 100.0)))

        new_global_sd, eff_deltas, agg_weights, agg_stats = aggregate_trainable_deltas(
            global_theta=self.current_global_weights,
            client_deltas=valid_deltas,
            method=self.agg_method,
            client_order=valid_order,
            credit_scores=eff_credit_map,
            top_k=self.ties_top_k,
            client_masks=client_masks,
        )
        new_global_hash = compute_deterministic_weight_hash(new_global_sd)

        with self._lock:
            self.global_weights_by_round[round_id] = new_global_sd
            self._serialized_global_cache.pop(round_id, None)

        w_next_proj = extract_fiat_shamir_projection(
            new_global_sd, proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
        )

        if self.agg_method in ("fed_ties", "fed_mscr"):
            raw_proj_list = [
                extract_fiat_shamir_projection(valid_deltas[cid], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl)
                for cid in valid_order
            ]
            trimmed_proj_list = [
                extract_fiat_shamir_projection(agg_stats["trimmed_deltas"][cid], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl)
                for cid in valid_order
            ]
            agree_proj_list = [
                extract_fiat_shamir_projection(agg_stats["agree_masks"][cid], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl)
                for cid in valid_order
            ]
            elected_sign_proj = extract_fiat_shamir_projection(
                agg_stats["elected_signs"], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
            )
            delta_ties_proj = extract_fiat_shamir_projection(
                agg_stats["merged_delta"], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl
            )
            leader_proof_b64 = self.zkp.generate_leader_ties_proof(
                w_prev_proj=w_prev_proj,
                raw_deltas_proj_list=raw_proj_list,
                trimmed_deltas_proj_list=trimmed_proj_list,
                agree_masks_proj_list=agree_proj_list,
                elected_sign_proj=elected_sign_proj,
                client_weights=agg_weights,
                delta_ties_proj=delta_ties_proj,
                round_id=round_id,
                proposer_id=self.node_id,
                global_weight_hash=new_global_hash,
            )
        else:
            eff_proj_list = [
                extract_fiat_shamir_projection(eff_deltas[cid], proj_seed, self.genesis.proj_dim, exclude_prefixes=excl)
                for cid in valid_order
            ]
            leader_proof_b64 = self.zkp.generate_leader_proof(
                w_prev_proj=w_prev_proj,
                client_deltas_proj_list=eff_proj_list,
                agg_weights=agg_weights,
                round_id=round_id,
                proposer_id=self.node_id,
                global_weight_hash=new_global_hash,
            )

        next_credits, next_window = compute_updated_governance_state(
            prev_credits=last_block.credit_scores,
            prev_leader_window=last_block.leader_window,
            proposer_id=self.node_id,
            included_commitments=included_commitments,
            slash_records=slash_records,
            window_size=self.genesis.leader_window_size,
            new_peers=new_peers_for_block,
        )

        with self._lock:
            high_qc_dict = self.hotstuff.high_qc.to_dict() if self.hotstuff.high_qc else None

        valid_losses = [
            float(subs_snapshot[cid].get("train_loss", 0.0))
            for cid in valid_order
            if cid in subs_snapshot and float(subs_snapshot[cid].get("train_loss", 0.0)) > 0
        ]
        avg_loss_val = round(sum(valid_losses) / len(valid_losses), 6) if valid_losses else 0.0
        total_delta_bytes = sum(int(subs_snapshot[cid].get("payload_bytes", 0)) for cid in valid_order if cid in subs_snapshot)
        max_train_sec = max(
            (float(subs_snapshot[cid].get("train_seconds", 0.0)) for cid in valid_order if cid in subs_snapshot),
            default=0.0,
        )
        round_metrics_dict = {
            "avg_train_loss": avg_loss_val,
            "bytes_exchanged": total_delta_bytes,
            "round_duration_sec": round(max_train_sec + (time.time() - wait_start), 3),
            "zkp_backend": self.zkp_backend,
        }

        block = Block(
            round_id=round_id,
            view_number=view_number,
            prev_block_hash=last_block.compute_hash(),
            proposer_id=self.node_id,
            global_weight_hash=new_global_hash,
            agg_method=self.agg_method,
            zkp_proof_aggr_b64=leader_proof_b64,
            w_prev_proj=w_prev_proj.squeeze(0).tolist(),
            w_next_proj=w_next_proj.squeeze(0).tolist(),
            included_commitments=included_commitments,
            slash_records=slash_records,
            credit_scores=next_credits,
            leader_window=next_window,
            high_qc=high_qc_dict,
            new_peers=new_peers_for_block,
            round_metrics=round_metrics_dict,
        )
        b_hash = block.compute_hash()
        block.proposer_sig_hex = sign_hex(self.privkey_hex, b_hash.encode("utf-8"))

        # ── Phase 4: Initiate Basic 3-Phase HotStuff (PREPARE) ──
        self.current_phase = "PREPARE"
        with self._lock:
            self.hotstuff.proposals[(round_id, view_number)] = copy.deepcopy(block)
        own_prep_vote = self.hotstuff.sign_vote("PREPARE", round_id, view_number, b_hash)
        self.hotstuff.add_vote("PREPARE", round_id, view_number, b_hash, self.node_id, own_prep_vote)

        logger.info(
            f"[{self.node_id} (LEADER)] Broadcasting PREPARE(Block R={round_id}, V={view_number}) | "
            f"Included={valid_order} | Slashed={[s['hospital_id'] for s in slash_records]} | "
            f"Hash={b_hash[:12]}..."
        )
        self._broadcast_envelope("PREPARE", round_id, view_number, {"block": block.to_dict()}, include_self=False)

    def run_swarm_loop(self, total_rounds: int, cold_start_timeout: float = 25.0) -> list[Block]:
        self.wait_for_peer_quorum(timeout=cold_start_timeout)
        committed_blocks: list[Block] = []
        for r in range(1, int(total_rounds) + 1):
            if not self.running:
                break
            blk = self.execute_round(r)
            committed_blocks.append(blk)
        # Brief drain cooldown so peers downloading the final round's global weight finish cleanly
        time.sleep(2.0)
        self.current_phase = "IDLE"
        return committed_blocks


def _fetch_genesis_from_bootstrap_peer(bootstrap_peer: str, requester_id: str, timeout: float = 10.0) -> GenesisConfig:
    with grpc.insecure_channel(bootstrap_peer, options=GRPC_STREAM_OPTIONS) as ch:
        stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
        resp = stub.GetPeerRegistry(
            swarm_fl_pb2.PeerRegistryRequest(requester_id=requester_id),
            timeout=timeout,
        )
    return GenesisConfig.from_dict(json.loads(resp.genesis_json))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decentralized BFT + ZKP Hospital Swarm Node")
    parser.add_argument("--hospital-id", type=str, required=True)
    parser.add_argument("--genesis-dir", type=str, default=str(_AI_MODULE_DIR / "configs" / "swarm_genesis"))
    parser.add_argument("--key-file", type=str, default=None, help="Explicit path to Ed25519 private key file")
    parser.add_argument("--bootstrap-peer", type=str, default=None, help="Existing peer host:port for dynamic join")
    parser.add_argument("--endpoint", type=str, default=None, help="Override listen/advertised endpoint host:port")
    parser.add_argument("--modality-mask", type=str, default=None, help="Comma-separated mask e.g. 1,1,1,0")
    parser.add_argument("--checkpoint", type=str, default=str(_AI_MODULE_DIR / "stage2_ft_best.pt"))
    parser.add_argument("--output-dir", type=str, default=str(_AI_MODULE_DIR / "checkpoints_out"))
    parser.add_argument("--mode", choices=["simulate", "deploy"], default="simulate")
    parser.add_argument("--sim-sleep-seconds", type=float, default=2.0)
    parser.add_argument("--local-steps", type=int, default=1)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--daemon", action="store_true", help="Keep gRPC daemon running and wait for TriggerRound RPCs")
    parser.add_argument(
        "--agg-method",
        choices=["fed_ties", "fed_mscr", "opcm", "fedavg", "fedprox"],
        default="fed_ties",
    )
    parser.add_argument("--fedprox-mu", type=float, default=0.02)
    parser.add_argument("--ties-top-k", type=float, default=0.25)
    parser.add_argument("--zkp-backend", choices=["ezkl", "fast"], default="fast")
    parser.add_argument("--t-collect", type=float, default=20.0)
    parser.add_argument("--t-next-view-margin", type=float, default=15.0)
    parser.add_argument("--cold-start-timeout", type=float, default=30.0)
    parser.add_argument(
        "--byzantine-mode",
        choices=["none", "poison_gradient", "lazy_replay", "leader_censor", "leader_crash"],
        default="none",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    g_dir = Path(args.genesis_dir)
    genesis_path = g_dir / "genesis.json"
    key_path = Path(args.key_file) if args.key_file else (g_dir / "keys" / f"{args.hospital_id}.key")
    if not key_path.exists():
        raise FileNotFoundError(f"Private key missing at {key_path}.")
    privkey_hex = key_path.read_text(encoding="utf-8").strip()

    genesis: GenesisConfig | None = None
    if args.bootstrap_peer:
        for attempt in range(15):
            try:
                genesis = _fetch_genesis_from_bootstrap_peer(args.bootstrap_peer, args.hospital_id)
                break
            except Exception as exc:
                logger.warning(f"[{args.hospital_id}] Waiting for bootstrap peer {args.bootstrap_peer} ({attempt+1}/15): {exc}")
                time.sleep(1.0)
    if genesis is None:
        if not genesis_path.exists():
            raise FileNotFoundError(
                f"Genesis missing in {g_dir} and no reachable --bootstrap-peer. Run `consensus/genesis_init.py` first!"
            )
        genesis = GenesisConfig.from_dict(json.loads(genesis_path.read_text(encoding="utf-8")))

    # Ensure dynamic peer entry exists if supplied via CLI overrides
    if args.hospital_id not in genesis.peers:
        if not args.endpoint:
            raise ValueError(
                f"Hospital '{args.hospital_id}' is not in fetched peer registry. Register it via RegisterPeer first or pass --endpoint."
            )
        from consensus.crypto import ed25519_public_key_hex_from_private
        mask = (
            [float(x.strip()) for x in args.modality_mask.split(",")]
            if args.modality_mask
            else [1.0, 1.0, 1.0, 1.0]
        )
        genesis.add_peer(
            hospital_id=args.hospital_id,
            endpoint=args.endpoint,
            pubkey_hex=ed25519_public_key_hex_from_private(privkey_hex),
            modality_mask=mask,
        )
    elif args.endpoint:
        genesis.peers[args.hospital_id]["endpoint"] = args.endpoint

    node = HospitalSwarmNode(
        hospital_id=args.hospital_id,
        genesis=genesis,
        privkey_hex=privkey_hex,
        zkp_artifacts_dir=g_dir / "zkp_artifacts",
        output_dir=args.output_dir,
        foundation_ckpt_path=args.checkpoint,
        mode=args.mode,
        sim_sleep_seconds=args.sim_sleep_seconds,
        local_steps=args.local_steps,
        data_dir=args.data_dir,
        agg_method=args.agg_method,
        fedprox_mu=args.fedprox_mu,
        ties_top_k=args.ties_top_k,
        zkp_backend=args.zkp_backend,
        t_collect_default=args.t_collect,
        t_next_view_margin=args.t_next_view_margin,
        byzantine_mode=args.byzantine_mode,
    )
    node.start()
    try:
        if args.daemon:
            node.sync_catchup_from_peers()
            logger.info(
                f"[{args.hospital_id}] Running in DAEMON mode (committed_round={node.ledger.get_latest_committed_block().round_id}). "
                f"Waiting for TriggerRound / RegisterPeer RPCs..."
            )
            while node.running:
                time.sleep(0.5)
        else:
            node.run_swarm_loop(total_rounds=args.rounds, cold_start_timeout=args.cold_start_timeout)
    except KeyboardInterrupt:
        logger.info(f"[{args.hospital_id}] Interrupted by user.")
    finally:
        node.stop()


if __name__ == "__main__":
    main()
