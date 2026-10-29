#!/usr/bin/env python3
"""
gRPC Tracker Server (Control Plane) for P2P Swarm Learning Network (Version 2).
Handles:
1. Peer registration with slice counts (`train_slices`) and dataset metadata (`brats2020`, `brats2021`, `brats2022`).
2. Periodic peer heartbeat monitoring and dead-node pruning.
3. Random Swarm Leader Election (`ElectRandomLeader`) across active hospital nodes.
"""

import argparse
import logging
import random
import threading
import time
from concurrent import futures
import sys
from pathlib import Path

import grpc

_PROTOS_DIR = Path(__file__).resolve().parent.parent / "protos"
if str(_PROTOS_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTOS_DIR))

_TRACKER_DIR = Path(__file__).resolve().parent.parent / "discovery_server"
if str(_TRACKER_DIR) not in sys.path:
    sys.path.insert(0, str(_TRACKER_DIR))

from swarm_v2_grpc_proto import (
    GRPC_CHANNEL_OPTIONS,
    ClusterSnapshot,
    PeerInfo,
    TrackerServiceServicer,
    add_TrackerServiceServicer_to_server,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [GRPC-TRACKER] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("GrpcTrackerServer")


class GrpcTrackerServicer(TrackerServiceServicer):
    """Thread-safe gRPC Control Plane Registry with Random Leader Election."""

    def __init__(self, heartbeat_timeout: float = 60.0):
        super().__init__()
        self.lock = threading.Lock()
        self.nodes: dict[str, dict] = {}
        self.leader_id: str | None = None
        self.round_id: int = 1
        self.heartbeat_timeout = float(heartbeat_timeout)

    def _prune_dead_nodes_unlocked(self) -> None:
        now = time.time()
        expired = [
            nid
            for nid, info in self.nodes.items()
            if now - info["last_seen"] > self.heartbeat_timeout
        ]
        for nid in expired:
            logger.warning(f"Node '{nid}' timed out and was removed from active swarm.")
            del self.nodes[nid]
            if self.leader_id == nid:
                self.leader_id = None

    def _build_snapshot_unlocked(self) -> ClusterSnapshot:
        peer_msgs = []
        leader_msg = None
        for nid, info in sorted(self.nodes.items()):
            p_msg = PeerInfo(
                node_id=info["node_id"],
                host=info["host"],
                port=int(info["port"]),
                train_slices=int(info["train_slices"]),
                dataset_name=info["dataset_name"],
                checkpoint_path=info["checkpoint_path"],
            )
            peer_msgs.append(p_msg)
            if nid == self.leader_id:
                leader_msg = p_msg

        return ClusterSnapshot(
            status="OK",
            round_id=self.round_id,
            leader_id=self.leader_id or "",
            leader=leader_msg,
            peers=peer_msgs,
            timestamp=time.time(),
        )

    def RegisterPeer(self, request, context):
        with self.lock:
            self._prune_dead_nodes_unlocked()
            now = time.time()
            nid = request.node_id
            is_new = nid not in self.nodes
            self.nodes[nid] = {
                "node_id": nid,
                "host": request.host or "127.0.0.1",
                "port": int(request.port),
                "train_slices": int(request.train_slices),
                "dataset_name": request.dataset_name or "unknown",
                "checkpoint_path": request.checkpoint_path or "",
                "registered_at": self.nodes[nid]["registered_at"] if not is_new else now,
                "last_seen": now,
            }
            logger.info(
                f"Registered Peer '{nid}' at {request.host}:{request.port} | "
                f"Dataset: {request.dataset_name} | Train Slices: {request.train_slices:,}"
            )
            return self._build_snapshot_unlocked()

    def Heartbeat(self, request, context):
        with self.lock:
            self._prune_dead_nodes_unlocked()
            if request.node_id in self.nodes:
                self.nodes[request.node_id]["last_seen"] = time.time()
            return self._build_snapshot_unlocked()

    def ElectRandomLeader(self, request, context):
        with self.lock:
            self._prune_dead_nodes_unlocked()
            if not self.nodes:
                self.leader_id = None
                return self._build_snapshot_unlocked()

            if request.round_id > 0:
                self.round_id = int(request.round_id)

            active_node_ids = sorted(self.nodes.keys())
            rng = (
                random.Random(int(request.random_seed))
                if request.random_seed != 0
                else random.SystemRandom()
            )
            self.leader_id = rng.choice(active_node_ids)
            leader_info = self.nodes[self.leader_id]
            logger.info(
                f"[ROUND {self.round_id}] Random Leader Election across {active_node_ids} "
                f"-> Elected Swarm Leader: '{self.leader_id}' "
                f"({leader_info['host']}:{leader_info['port']}, dataset={leader_info['dataset_name']})"
            )
            return self._build_snapshot_unlocked()

    def GetClusterSnapshot(self, request, context):
        with self.lock:
            self._prune_dead_nodes_unlocked()
            return self._build_snapshot_unlocked()


def start_grpc_tracker_server(
    host: str = "127.0.0.1",
    port: int = 50050,
    heartbeat_timeout: float = 60.0,
) -> tuple[grpc.Server, GrpcTrackerServicer]:
    servicer = GrpcTrackerServicer(heartbeat_timeout=heartbeat_timeout)
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=16),
        options=GRPC_CHANNEL_OPTIONS,
    )
    add_TrackerServiceServicer_to_server(servicer, server)
    bind_addr = f"{host}:{port}"
    server.add_insecure_port(bind_addr)
    server.start()
    logger.info(f"gRPC Tracker Server started on {bind_addr} (max_msg=256 MiB)")
    return server, servicer


def main():
    parser = argparse.ArgumentParser(description="gRPC Tracker Server (Version 2)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=50050, help="Bind port")
    parser.add_argument("--timeout", type=float, default=60.0, help="Heartbeat timeout (s)")
    args = parser.parse_args()

    server, _ = start_grpc_tracker_server(
        host=args.host, port=args.port, heartbeat_timeout=args.timeout
    )
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        logger.info("Shutting down gRPC Tracker Server...")
        server.stop(grace=2.0)


if __name__ == "__main__":
    main()
