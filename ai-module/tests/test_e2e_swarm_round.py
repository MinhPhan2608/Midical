#!/usr/bin/env python3
"""
End-to-End 4-Node Pure-P2P Blockchain Swarm Integration Tests (`n = 4, f = 1, Quorum = 3`):
1. Multi-round happy path with REAL `EZKL` Halo2 SNARKs, OPCM aggregation, Weighted Round Robin
   leader rotation, HTTP/2 chunked weight streaming, and Ledger JSONL persistence.
2. Byzantine Client Model Poisoning (`||delta_w||^2 > tau_sq`) -> ZKP rejection + `-20` credit slash.
3. Byzantine Leader Crash (`V=0 -> V=1`) & Byzantine Leader Censorship (`PUBLIC_COMMIT` + `SignedReceipt`
   audit rejecting `View 0` -> Backup Leader takeover in `View 1` + `-30` credit slash).
"""

from __future__ import annotations

import copy
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import grpc
import torch

_AI_MODULE_DIR = Path(__file__).resolve().parent.parent
_NETWORK_DIR = _AI_MODULE_DIR / "network"
_PROTOS_DIR = _NETWORK_DIR / "protos"

for p in [str(_AI_MODULE_DIR), str(_NETWORK_DIR), str(_PROTOS_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from consensus import GenesisConfig, derive_ed25519_keypair_from_seed, initialize_swarm_genesis
from dl_core import build_denseunet_foundation, compute_deterministic_weight_hash
from p2p_node import HospitalSwarmNode
from protos import GRPC_STREAM_OPTIONS, swarm_fl_pb2, swarm_fl_pb2_grpc


def _find_free_ports(count: int) -> list[int]:
    socks = []
    ports = []
    for _ in range(count):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        ports.append(s.getsockname()[1])
        socks.append(s)
    for s in socks:
        s.close()
    return ports


class TestE2EBlockchainSwarm(unittest.TestCase):

    def _build_compact_foundation_sd(self) -> dict[str, torch.Tensor]:
        torch.manual_seed(2026)
        model = build_denseunet_foundation(
            in_channels=8,
            num_classes=4,
            features=(8, 16, 32, 64),
            bottleneck=128,
            freeze_bn_stats=True,
        )
        return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}

    def _spawn_4_hospital_cluster(
        self,
        work_dir: Path,
        init_sd: dict[str, torch.Tensor],
        zkp_backend: str = "fast",
        agg_method: str = "opcm",
        fedprox_mu: float = 0.02,
        ties_top_k: float = 0.25,
        byzantine_overrides: dict[str, str] | None = None,
        t_collect: float = 3.5,
        t_next_view_margin: float = 2.5,
        max_clients: int = 0,
    ) -> list[HospitalSwarmNode]:
        ports = _find_free_ports(4)
        hospitals = [
            {"hospital_id": "hospital_brats2020", "endpoint": f"127.0.0.1:{ports[0]}", "modality_mask": [1, 1, 1, 1]},
            {"hospital_id": "hospital_brats2021", "endpoint": f"127.0.0.1:{ports[1]}", "modality_mask": [0, 1, 1, 0]},
            {"hospital_id": "hospital_brats2022", "endpoint": f"127.0.0.1:{ports[2]}", "modality_mask": [1, 0, 1, 1]},
            {"hospital_id": "hospital_peds_ssa",  "endpoint": f"127.0.0.1:{ports[3]}", "modality_mask": [1, 1, 1, 0]},
        ]
        init_hash = compute_deterministic_weight_hash(init_sd)
        genesis_dir = work_dir / "genesis"
        genesis, privkeys = initialize_swarm_genesis(
            output_dir=genesis_dir,
            hospitals=hospitals,
            precomputed_weight_hash=init_hash,
            proj_dim=16,
            tau_sq=16.0,
            max_clients=max_clients,
            force=True,
        )

        overrides = byzantine_overrides or {}
        nodes: list[HospitalSwarmNode] = []
        for h in hospitals:
            hid = h["hospital_id"]
            node = HospitalSwarmNode(
                hospital_id=hid,
                genesis=genesis,
                privkey_hex=privkeys[hid],
                zkp_artifacts_dir=genesis_dir / "zkp_artifacts",
                output_dir=work_dir / "checkpoints_out",
                initial_state_dict=copy.deepcopy(init_sd),
                mode="simulate",
                sim_sleep_seconds=0.05,
                local_steps=1,
                agg_method=agg_method,
                fedprox_mu=fedprox_mu,
                ties_top_k=ties_top_k,
                zkp_backend=zkp_backend,
                t_collect_default=t_collect,
                t_next_view_margin=t_next_view_margin,
                receipt_timeout_sec=1.5,
                byzantine_mode=overrides.get(hid, "none"),
            )
            node.start()
            nodes.append(node)
        return nodes

    def _run_cluster_rounds(self, nodes: list[HospitalSwarmNode], num_rounds: int, active_nodes: list[HospitalSwarmNode] | None = None):
        runners = active_nodes if active_nodes is not None else nodes
        errors: list[Exception] = []

        def _worker(n: HospitalSwarmNode):
            try:
                n.wait_for_peer_quorum(timeout=5.0)
                for r in range(1, num_rounds + 1):
                    n.execute_round(r)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(n,), daemon=True) for n in runners]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60.0)
            self.assertFalse(t.is_alive(), "Swarm node thread timed out!")

        if errors:
            raise errors[0]

    def test_e2e_4node_multi_round_with_real_ezkl_halo2_and_opcm(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                Path(tmp), init_sd, zkp_backend="ezkl", t_collect=6.0, t_next_view_margin=6.0
            )
            try:
                self._run_cluster_rounds(nodes, num_rounds=2)

                # Verify all 4 nodes committed identical Block 1 & Block 2 and identical Global Weights!
                b1_hashes = {n.ledger.get_block_by_round(1).compute_hash() for n in nodes}
                b2_hashes = {n.ledger.get_block_by_round(2).compute_hash() for n in nodes}
                self.assertEqual(len(b1_hashes), 1, "All 4 nodes must agree on Block 1 hash")
                self.assertEqual(len(b2_hashes), 1, "All 4 nodes must agree on Block 2 hash")

                blk1 = nodes[0].ledger.get_block_by_round(1)
                blk2 = nodes[0].ledger.get_block_by_round(2)
                self.assertEqual(blk1.proposer_id, "hospital_brats2020")
                # Sliding window excludes Round 1 proposer from Round 2!
                self.assertNotEqual(blk2.proposer_id, "hospital_brats2020")

                final_weight_hashes = {
                    compute_deterministic_weight_hash(n.current_global_weights) for n in nodes
                }
                self.assertEqual(final_weight_hashes, {blk2.global_weight_hash})
                for hid, sc in blk2.credit_scores.items():
                    self.assertEqual(sc, 110.0, f"Expected 110.0 credit after 2 honest rounds for {hid}")
            finally:
                for n in nodes:
                    n.stop()

    def test_e2e_byzantine_client_model_poisoning_slashed(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                Path(tmp),
                init_sd,
                zkp_backend="ezkl",
                byzantine_overrides={"hospital_peds_ssa": "poison_gradient"},
                t_collect=6.0,
                t_next_view_margin=6.0,
            )
            try:
                self._run_cluster_rounds(nodes, num_rounds=1)
                blk1 = nodes[0].ledger.get_block_by_round(1)
                self.assertIsNotNone(blk1)

                included_ids = {c["hospital_id"] for c in blk1.included_commitments}
                self.assertNotIn("hospital_peds_ssa", included_ids)
                self.assertEqual(len(included_ids), 3)

                slash_map = {s["hospital_id"]: s["reason"] for s in blk1.slash_records}
                self.assertEqual(slash_map.get("hospital_peds_ssa"), "MODEL_POISONING")
                self.assertEqual(blk1.credit_scores["hospital_peds_ssa"], 80.0)
                self.assertEqual(blk1.credit_scores["hospital_brats2020"], 105.0)
            finally:
                for n in nodes:
                    n.stop()

    def test_e2e_byzantine_leader_crash_and_censorship_view_change(self):
        # Scenario A: Leader(1, View=0) crashes -> Pacemaker NEW_VIEW elects View=1 Leader & slashes View=0 Leader (-30)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp_crash:
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                Path(tmp_crash),
                init_sd,
                zkp_backend="fast",
                byzantine_overrides={"hospital_brats2020": "leader_crash"},
                t_collect=1.5,
                t_next_view_margin=1.5,
            )
            try:
                # Only run the 3 live honest nodes while hospital_brats2020 stalls/crashes
                honest_nodes = [n for n in nodes if n.node_id != "hospital_brats2020"]
                self._run_cluster_rounds(nodes, num_rounds=1, active_nodes=honest_nodes)

                blk1 = honest_nodes[0].ledger.get_block_by_round(1)
                self.assertIsNotNone(blk1)
                self.assertEqual(blk1.view_number, 1)
                self.assertNotEqual(blk1.proposer_id, "hospital_brats2020")
                self.assertEqual(blk1.credit_scores["hospital_brats2020"], 70.0)
            finally:
                for n in nodes:
                    n.stop()

        # Scenario B: Leader(1, View=0) unlawfully censors an honest hospital -> PUBLIC_COMMIT / SignedReceipt
        # audit rejects View 0 block immediately, triggers NEW_VIEW(View 1), includes ALL honest hospitals, and slashes View 0 Leader (-30)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp_censor:
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                Path(tmp_censor),
                init_sd,
                zkp_backend="fast",
                byzantine_overrides={"hospital_brats2020": "leader_censor"},
                t_collect=1.8,
                t_next_view_margin=2.0,
            )
            try:
                self._run_cluster_rounds(nodes, num_rounds=1)
                honest_node = nodes[1]
                blk1 = honest_node.ledger.get_block_by_round(1)
                self.assertIsNotNone(blk1)
                self.assertEqual(blk1.view_number, 1)
                self.assertNotEqual(blk1.proposer_id, "hospital_brats2020")
                self.assertEqual(blk1.credit_scores["hospital_brats2020"], 70.0)
                included_ids = {c["hospital_id"] for c in blk1.included_commitments}
                self.assertTrue({"hospital_brats2021", "hospital_brats2022", "hospital_peds_ssa"}.issubset(included_ids))
            finally:
                for n in nodes:
                    n.stop()

    def test_e2e_4node_fedprox_with_real_ezkl(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                Path(tmp),
                init_sd,
                zkp_backend="ezkl",
                agg_method="fedprox",
                fedprox_mu=0.02,
                t_collect=6.0,
                t_next_view_margin=6.0,
            )
            try:
                self._run_cluster_rounds(nodes, num_rounds=2)
                b1_hashes = {n.ledger.get_block_by_round(1).compute_hash() for n in nodes}
                b2_hashes = {n.ledger.get_block_by_round(2).compute_hash() for n in nodes}
                self.assertEqual(len(b1_hashes), 1)
                self.assertEqual(len(b2_hashes), 1)
                blk2 = nodes[0].ledger.get_block_by_round(2)
                self.assertEqual(blk2.agg_method, "fedprox")
                final_hashes = {compute_deterministic_weight_hash(n.current_global_weights) for n in nodes}
                self.assertEqual(final_hashes, {blk2.global_weight_hash})
            finally:
                for n in nodes:
                    n.stop()

    def test_e2e_4node_fed_ties_with_real_ezkl_and_tamper_rejection(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                Path(tmp),
                init_sd,
                zkp_backend="ezkl",
                agg_method="fed_ties",
                ties_top_k=0.25,
                t_collect=6.0,
                t_next_view_margin=6.0,
            )
            try:
                self._run_cluster_rounds(nodes, num_rounds=2)
                b1_hashes = {n.ledger.get_block_by_round(1).compute_hash() for n in nodes}
                b2_hashes = {n.ledger.get_block_by_round(2).compute_hash() for n in nodes}
                self.assertEqual(len(b1_hashes), 1)
                self.assertEqual(len(b2_hashes), 1)

                blk1 = nodes[0].ledger.get_block_by_round(1)
                blk2 = nodes[0].ledger.get_block_by_round(2)
                self.assertEqual(blk1.agg_method, "fed_ties")
                self.assertEqual(blk2.agg_method, "fed_ties")
                final_hashes = {compute_deterministic_weight_hash(n.current_global_weights) for n in nodes}
                self.assertEqual(final_hashes, {blk2.global_weight_hash})

                # Auditing node MUST accept honest blk1 ZKP and reject dishonestly modified blk1
                auditor = nodes[1]
                self.assertTrue(auditor._verify_leader_block_zkp(blk1))
                bad_w_blk = copy.deepcopy(blk1)
                bad_w_blk.w_next_proj[0] += 0.3
                self.assertFalse(auditor._verify_leader_block_zkp(bad_w_blk))

                bad_method_blk = copy.deepcopy(blk1)
                bad_method_blk.agg_method = "fedavg"
                self.assertFalse(auditor._verify_leader_block_zkp(bad_method_blk))
            finally:
                for n in nodes:
                    n.stop()

    def test_e2e_dynamic_5th_hospital_join_and_fed_mscr_trigger(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            work_dir = Path(tmp)
            init_sd = self._build_compact_foundation_sd()
            nodes = self._spawn_4_hospital_cluster(
                work_dir,
                init_sd,
                zkp_backend="fast",
                agg_method="fed_ties",
                ties_top_k=0.25,
                t_collect=4.0,
                t_next_view_margin=3.0,
                max_clients=8,
            )
            node5 = None
            try:
                # 1. Initial 4 nodes run Round 1 via Fed-TIES
                self._run_cluster_rounds(nodes, num_rounds=1)
                blk1 = nodes[0].ledger.get_block_by_round(1)
                self.assertIsNotNone(blk1)

                # 2. Register a 5th hospital dynamically via gRPC RegisterPeer (with propagate=True)
                new_port = _find_free_ports(1)[0]
                new_hid = "hospital_cho_ray"
                new_ep = f"127.0.0.1:{new_port}"
                new_priv, new_pub = derive_ed25519_keypair_from_seed(f"dynamic:{new_hid}")
                with grpc.insecure_channel(nodes[0].endpoint, options=GRPC_STREAM_OPTIONS) as ch:
                    stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                    reg_resp = stub.RegisterPeer(
                        swarm_fl_pb2.RegisterPeerRequest(
                            hospital_id=new_hid,
                            endpoint=new_ep,
                            pubkey_hex=new_pub,
                            modality_mask=[1.0, 0.0, 1.0, 0.0],
                            initial_credit=100.0,
                            propagate=True,
                        ),
                        timeout=5.0,
                    )
                    self.assertTrue(reg_resp.accepted, reg_resp.message)
                    self.assertEqual(reg_resp.total_peers, 5)

                    # 3. New node fetches active Genesis + Peer Registry from bootstrap peer
                    preg = stub.GetPeerRegistry(
                        swarm_fl_pb2.PeerRegistryRequest(requester_id=new_hid), timeout=5.0
                    )
                gen5 = GenesisConfig.from_dict(json.loads(preg.genesis_json))
                self.assertIn(new_hid, gen5.peers)

                # 4. Boot 5th Hospital Node and sync Block 1 + Global Weight 1
                node5 = HospitalSwarmNode(
                    hospital_id=new_hid,
                    genesis=gen5,
                    privkey_hex=new_priv,
                    zkp_artifacts_dir=work_dir / "genesis" / "zkp_artifacts",
                    output_dir=work_dir / "checkpoints_out",
                    initial_state_dict=copy.deepcopy(init_sd),
                    mode="simulate",
                    sim_sleep_seconds=0.05,
                    local_steps=1,
                    agg_method="fed_ties",
                    zkp_backend="fast",
                    t_collect_default=4.0,
                    t_next_view_margin=3.0,
                    receipt_timeout_sec=1.5,
                )
                node5.start()
                node5.sync_catchup_from_peers()
                self.assertEqual(node5.ledger.get_latest_committed_block().round_id, 1)
                self.assertEqual(
                    compute_deterministic_weight_hash(node5.current_global_weights),
                    blk1.global_weight_hash,
                )

                # 5. Trigger Round 2 across all 5 nodes via TriggerRound RPC switching to Fed-MSCR!
                all_nodes = nodes + [node5]
                for n in all_nodes:
                    with grpc.insecure_channel(n.endpoint, options=GRPC_STREAM_OPTIONS) as ch:
                        resp = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch).TriggerRound(
                            swarm_fl_pb2.TriggerRoundRequest(
                                target_round=2,
                                agg_method="fed_mscr",
                                zkp_backend="fast",
                                run_mode="simulate",
                                local_steps=1,
                                sim_sleep_seconds=0.05,
                            ),
                            timeout=5.0,
                        )
                        self.assertTrue(resp.accepted, f"{n.node_id}: {resp.message}")

                # Wait for all 5 nodes to commit Round 2
                deadline = time.time() + 30.0
                while time.time() < deadline:
                    if all(n.ledger.get_latest_committed_block().round_id >= 2 for n in all_nodes):
                        break
                    time.sleep(0.2)

                b2_hashes = {n.ledger.get_block_by_round(2).compute_hash() for n in all_nodes}
                self.assertEqual(len(b2_hashes), 1, "All 5 nodes must agree on Block 2!")
                blk2 = node5.ledger.get_block_by_round(2)
                self.assertEqual(blk2.agg_method, "fed_mscr")
                self.assertEqual(len(blk2.new_peers), 1)
                self.assertEqual(blk2.new_peers[0]["hospital_id"], new_hid)
                self.assertAlmostEqual(blk2.credit_scores[new_hid], 105.0, places=2)
                final_hashes = {compute_deterministic_weight_hash(n.current_global_weights) for n in all_nodes}
                self.assertEqual(final_hashes, {blk2.global_weight_hash})
            finally:
                if node5 is not None:
                    node5.stop()
                for n in nodes:
                    n.stop()


if __name__ == "__main__":
    unittest.main()
