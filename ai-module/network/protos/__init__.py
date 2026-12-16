"""Generated gRPC / Protobuf stubs and HTTP/2 channel configuration for Pure-P2P Swarm FL."""

import sys
from pathlib import Path

_PROTO_DIR = Path(__file__).resolve().parent
if str(_PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTO_DIR))

import swarm_fl_pb2
import swarm_fl_pb2_grpc

# Unlimited gRPC message size + HTTP/2 keepalive options for >176 MiB weight streaming
GRPC_STREAM_OPTIONS = [
    ("grpc.max_send_message_length", -1),
    ("grpc.max_receive_message_length", -1),
    ("grpc.keepalive_time_ms", 30000),
    ("grpc.keepalive_timeout_ms", 10000),
    ("grpc.keepalive_permit_without_calls", 1),
    ("grpc.http2.max_pings_without_data", 0),
]

CHUNK_SIZE_BYTES = 1024 * 1024  # 1 MiB streaming chunks

__all__ = [
    "swarm_fl_pb2",
    "swarm_fl_pb2_grpc",
    "GRPC_STREAM_OPTIONS",
    "CHUNK_SIZE_BYTES",
]
