from __future__ import annotations

import concurrent.futures
import json
import logging
import sys
from pathlib import Path
from typing import Any

import grpc

from app.config import settings

logger = logging.getLogger("backend.swarm_grpc")

_PROTOS_DIR = Path(settings.AI_MODULE_DIR) / "network" / "protos"
if str(_PROTOS_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOS_DIR))

import swarm_fl_pb2  # type: ignore  # noqa: E402
import swarm_fl_pb2_grpc  # type: ignore  # noqa: E402

GRPC_OPTS = [
    ("grpc.max_send_message_length", -1),
    ("grpc.max_receive_message_length", -1),
]


def get_node_status(endpoint: str, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        with grpc.insecure_channel(endpoint, options=GRPC_OPTS) as ch:
            stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
            resp = stub.GetNodeStatus(
                swarm_fl_pb2.NodeStatusRequest(requester_id="fastapi_control_plane"),
                timeout=timeout,
            )
        return {
            "online": True,
            "hospital_id": resp.hospital_id,
            "ready": bool(resp.ready),
            "committed_round": int(resp.committed_round),
            "current_round": int(resp.current_round),
            "current_view": int(resp.current_view),
            "current_phase": str(resp.current_phase),
            "agg_method": str(resp.agg_method),
            "zkp_backend": str(resp.zkp_backend),
            "run_mode": str(resp.run_mode),
            "credit_score": float(resp.credit_score),
            "modality_mask": [float(x) for x in resp.modality_mask],
            "latest_block_hash": str(resp.latest_block_hash),
            "latest_global_weight_hash": str(resp.latest_global_weight_hash),
            "total_peers": int(resp.total_peers),
            "quorum_size": int(resp.quorum_size),
            "local_dataset_count": int(resp.local_dataset_count),
            "peers": json.loads(resp.peers_json) if resp.peers_json else {},
            "round_in_progress": bool(resp.round_in_progress),
            "last_error": str(resp.last_error),
            "bytes_sent": int(resp.bytes_sent),
            "bytes_received": int(resp.bytes_received),
            "last_train_loss": float(resp.last_train_loss),
            "connected_peers": int(resp.connected_peers),
            "uptime_seconds": float(resp.uptime_seconds),
        }
    except Exception:
        return None


def get_all_nodes_status(endpoints_by_code: dict[str, str], timeout: float = 2.0) -> dict[str, dict[str, Any] | None]:
    results: dict[str, dict[str, Any] | None] = {}
    if not endpoints_by_code:
        return results
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(endpoints_by_code))) as pool:
        futs = {pool.submit(get_node_status, ep, timeout): code for code, ep in endpoints_by_code.items()}
        for fut in concurrent.futures.as_completed(futs):
            code = futs[fut]
            try:
                results[code] = fut.result()
            except Exception:
                results[code] = None
    return results


def get_ledger(endpoints: list[str], from_round: int = 0, timeout: float = 3.0) -> list[dict[str, Any]]:
    """Queries the first reachable Swarm node for the full committed ledger (including Genesis Round 0)."""
    for ep in endpoints:
        try:
            with grpc.insecure_channel(ep, options=GRPC_OPTS) as ch:
                stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                resp = stub.GetLedger(
                    swarm_fl_pb2.SyncBlocksRequest(
                        from_round=from_round,
                        requester_id="fastapi_control_plane",
                    ),
                    timeout=timeout,
                )
            records = [json.loads(raw.decode("utf-8")) for raw in resp.blocks_json]
            return records
        except Exception:
            continue
    return []


def register_peer_across_swarm(
    endpoints: list[str],
    hospital_code: str,
    new_endpoint: str,
    pubkey_hex: str,
    modality_mask: list[float],
    initial_credit: float = 100.0,
    timeout: float = 4.0,
) -> tuple[bool, str, int]:
    """
    Calls `RegisterPeer` on reachable Swarm nodes so active peers admit the new hospital
    into their BFT membership table prior to the next training round.
    """
    admitted_count = 0
    last_msg = "No reachable Swarm nodes online; peer persisted in DB and will join on swarm start."
    for idx, ep in enumerate(endpoints):
        try:
            with grpc.insecure_channel(ep, options=GRPC_OPTS) as ch:
                stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                resp = stub.RegisterPeer(
                    swarm_fl_pb2.RegisterPeerRequest(
                        hospital_id=hospital_code,
                        endpoint=new_endpoint,
                        pubkey_hex=pubkey_hex,
                        modality_mask=modality_mask,
                        initial_credit=initial_credit,
                        propagate=(idx == 0),
                    ),
                    timeout=timeout,
                )
            if resp.accepted:
                admitted_count += 1
                last_msg = resp.message
            else:
                last_msg = resp.message
        except Exception as exc:
            logger.debug(f"RegisterPeer on {ep} skipped/failed: {exc}")
    return admitted_count > 0, last_msg, admitted_count


def trigger_round_on_swarm(
    endpoints_by_code: dict[str, str],
    target_round: int,
    agg_method: str,
    zkp_backend: str,
    run_mode: str,
    local_steps: int,
    sim_sleep_seconds: float,
    timeout: float = 5.0,
) -> dict[str, dict[str, Any]]:
    """Concurrently sends `TriggerRound` RPC to all online hospital nodes."""
    outcomes: dict[str, dict[str, Any]] = {}

    def _call(code: str, ep: str) -> tuple[str, dict[str, Any]]:
        try:
            with grpc.insecure_channel(ep, options=GRPC_OPTS) as ch:
                stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                resp = stub.TriggerRound(
                    swarm_fl_pb2.TriggerRoundRequest(
                        target_round=target_round,
                        agg_method=agg_method,
                        zkp_backend=zkp_backend,
                        run_mode=run_mode,
                        local_steps=local_steps,
                        sim_sleep_seconds=sim_sleep_seconds,
                    ),
                    timeout=timeout,
                )
            return code, {"accepted": bool(resp.accepted), "message": str(resp.message)}
        except Exception as exc:
            return code, {"accepted": False, "message": f"Unreachable: {exc}"}

    if not endpoints_by_code:
        return outcomes

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(endpoints_by_code))) as pool:
        futs = [pool.submit(_call, code, ep) for code, ep in endpoints_by_code.items()]
        for fut in concurrent.futures.as_completed(futs):
            code, res = fut.result()
            outcomes[code] = res
    return outcomes


def find_first_reachable_peer(endpoints: list[str]) -> str | None:
    for ep in endpoints:
        if get_node_status(ep, timeout=1.5) is not None:
            return ep
    return endpoints[0] if endpoints else None
