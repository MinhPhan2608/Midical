#!/usr/bin/env python3
"""
gRPC Protocol Buffers & Service Stubs for P2P Swarm Learning Network (Version 2).
Compatible with grpcio==1.84.0 and protobuf==7.36.2 (as well as Protobuf 5.x/6.x)
without requiring external compilation steps.

Also supports compiling from `swarm_v2.proto` via `python -m grpc_tools.protoc` if desired.
"""

import grpc
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

# Maximum gRPC message size: 256 MiB (accommodates 59.1 MB full checkpoints with optimizer state)
MAX_GRPC_MESSAGE_LENGTH = 256 * 1024 * 1024

GRPC_CHANNEL_OPTIONS = [
    ("grpc.max_send_message_length", MAX_GRPC_MESSAGE_LENGTH),
    ("grpc.max_receive_message_length", MAX_GRPC_MESSAGE_LENGTH),
    ("grpc.keepalive_time_ms", 30000),
    ("grpc.keepalive_timeout_ms", 10000),
    ("grpc.keepalive_permit_without_calls", 1),
]


def _build_protobuf_messages():
    fdp = descriptor_pb2.FileDescriptorProto()
    fdp.name = "swarm_v2_runtime.proto"
    fdp.package = "swarm_v2"
    fdp.syntax = "proto3"

    def add_field(
        msg,
        name: str,
        number: int,
        field_type: int,
        label: int = descriptor_pb2.FieldDescriptorProto.LABEL_OPTIONAL,
        type_name: str = None,
    ):
        f = msg.field.add()
        f.name = name
        f.number = number
        f.type = field_type
        f.label = label
        if type_name:
            f.type_name = type_name

    # 1. Empty
    m_empty = fdp.message_type.add()
    m_empty.name = "Empty"

    # 2. PeerInfo
    m_peer = fdp.message_type.add()
    m_peer.name = "PeerInfo"
    add_field(m_peer, "node_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(m_peer, "host", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(m_peer, "port", 3, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field(m_peer, "train_slices", 4, descriptor_pb2.FieldDescriptorProto.TYPE_INT64)
    add_field(m_peer, "dataset_name", 5, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(m_peer, "checkpoint_path", 6, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)

    # 3. HeartbeatRequest
    m_hb = fdp.message_type.add()
    m_hb.name = "HeartbeatRequest"
    add_field(m_hb, "node_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)

    # 4. ElectRequest
    m_elect = fdp.message_type.add()
    m_elect.name = "ElectRequest"
    add_field(m_elect, "round_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field(m_elect, "random_seed", 2, descriptor_pb2.FieldDescriptorProto.TYPE_INT64)

    # 5. ClusterSnapshot
    m_snap = fdp.message_type.add()
    m_snap.name = "ClusterSnapshot"
    add_field(m_snap, "status", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(m_snap, "round_id", 2, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field(m_snap, "leader_id", 3, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(
        m_snap,
        "leader",
        4,
        descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        type_name=".swarm_v2.PeerInfo",
    )
    add_field(
        m_snap,
        "peers",
        5,
        descriptor_pb2.FieldDescriptorProto.TYPE_MESSAGE,
        label=descriptor_pb2.FieldDescriptorProto.LABEL_REPEATED,
        type_name=".swarm_v2.PeerInfo",
    )
    add_field(m_snap, "timestamp", 6, descriptor_pb2.FieldDescriptorProto.TYPE_DOUBLE)

    # 6. WeightPayload
    m_weight = fdp.message_type.add()
    m_weight.name = "WeightPayload"
    add_field(m_weight, "sender_id", 1, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(m_weight, "round_id", 2, descriptor_pb2.FieldDescriptorProto.TYPE_INT32)
    add_field(m_weight, "train_slices", 3, descriptor_pb2.FieldDescriptorProto.TYPE_INT64)
    add_field(m_weight, "dataset_name", 4, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)
    add_field(m_weight, "checkpoint_bytes", 5, descriptor_pb2.FieldDescriptorProto.TYPE_BYTES)

    # 7. AckResponse
    m_ack = fdp.message_type.add()
    m_ack.name = "AckResponse"
    add_field(m_ack, "ok", 1, descriptor_pb2.FieldDescriptorProto.TYPE_BOOL)
    add_field(m_ack, "message", 2, descriptor_pb2.FieldDescriptorProto.TYPE_STRING)

    return message_factory.GetMessages([fdp])


_MESSAGES = _build_protobuf_messages()

Empty = _MESSAGES["swarm_v2.Empty"]
PeerInfo = _MESSAGES["swarm_v2.PeerInfo"]
HeartbeatRequest = _MESSAGES["swarm_v2.HeartbeatRequest"]
ElectRequest = _MESSAGES["swarm_v2.ElectRequest"]
ClusterSnapshot = _MESSAGES["swarm_v2.ClusterSnapshot"]
WeightPayload = _MESSAGES["swarm_v2.WeightPayload"]
AckResponse = _MESSAGES["swarm_v2.AckResponse"]


# =====================================================================
# TrackerService gRPC Stub & Servicer Registration
# =====================================================================
class TrackerServiceServicer:
    def RegisterPeer(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()

    def Heartbeat(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()

    def ElectRandomLeader(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()

    def GetClusterSnapshot(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()


class TrackerServiceStub:
    def __init__(self, channel: grpc.Channel):
        self.RegisterPeer = channel.unary_unary(
            "/swarm_v2.TrackerService/RegisterPeer",
            request_serializer=PeerInfo.SerializeToString,
            response_deserializer=ClusterSnapshot.FromString,
        )
        self.Heartbeat = channel.unary_unary(
            "/swarm_v2.TrackerService/Heartbeat",
            request_serializer=HeartbeatRequest.SerializeToString,
            response_deserializer=ClusterSnapshot.FromString,
        )
        self.ElectRandomLeader = channel.unary_unary(
            "/swarm_v2.TrackerService/ElectRandomLeader",
            request_serializer=ElectRequest.SerializeToString,
            response_deserializer=ClusterSnapshot.FromString,
        )
        self.GetClusterSnapshot = channel.unary_unary(
            "/swarm_v2.TrackerService/GetClusterSnapshot",
            request_serializer=Empty.SerializeToString,
            response_deserializer=ClusterSnapshot.FromString,
        )


def add_TrackerServiceServicer_to_server(servicer: TrackerServiceServicer, server: grpc.Server):
    rpc_method_handlers = {
        "RegisterPeer": grpc.unary_unary_rpc_method_handler(
            servicer.RegisterPeer,
            request_deserializer=PeerInfo.FromString,
            response_serializer=ClusterSnapshot.SerializeToString,
        ),
        "Heartbeat": grpc.unary_unary_rpc_method_handler(
            servicer.Heartbeat,
            request_deserializer=HeartbeatRequest.FromString,
            response_serializer=ClusterSnapshot.SerializeToString,
        ),
        "ElectRandomLeader": grpc.unary_unary_rpc_method_handler(
            servicer.ElectRandomLeader,
            request_deserializer=ElectRequest.FromString,
            response_serializer=ClusterSnapshot.SerializeToString,
        ),
        "GetClusterSnapshot": grpc.unary_unary_rpc_method_handler(
            servicer.GetClusterSnapshot,
            request_deserializer=Empty.FromString,
            response_serializer=ClusterSnapshot.SerializeToString,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
        "swarm_v2.TrackerService", rpc_method_handlers
    )
    server.add_generic_rpc_handlers((generic_handler,))


# =====================================================================
# SwarmNodeService gRPC Stub & Servicer Registration
# =====================================================================
class SwarmNodeServiceServicer:
    def SubmitWeights(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()

    def BroadcastGlobalModel(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()

    def PingNode(self, request, context):
        context.set_code(grpc.StatusCode.UNIMPLEMENTED)
        raise NotImplementedError()


class SwarmNodeServiceStub:
    def __init__(self, channel: grpc.Channel):
        self.SubmitWeights = channel.unary_unary(
            "/swarm_v2.SwarmNodeService/SubmitWeights",
            request_serializer=WeightPayload.SerializeToString,
            response_deserializer=AckResponse.FromString,
        )
        self.BroadcastGlobalModel = channel.unary_unary(
            "/swarm_v2.SwarmNodeService/BroadcastGlobalModel",
            request_serializer=WeightPayload.SerializeToString,
            response_deserializer=AckResponse.FromString,
        )
        self.PingNode = channel.unary_unary(
            "/swarm_v2.SwarmNodeService/PingNode",
            request_serializer=Empty.SerializeToString,
            response_deserializer=AckResponse.FromString,
        )


def add_SwarmNodeServiceServicer_to_server(
    servicer: SwarmNodeServiceServicer, server: grpc.Server
):
    rpc_method_handlers = {
        "SubmitWeights": grpc.unary_unary_rpc_method_handler(
            servicer.SubmitWeights,
            request_deserializer=WeightPayload.FromString,
            response_serializer=AckResponse.SerializeToString,
        ),
        "BroadcastGlobalModel": grpc.unary_unary_rpc_method_handler(
            servicer.BroadcastGlobalModel,
            request_deserializer=WeightPayload.FromString,
            response_serializer=AckResponse.SerializeToString,
        ),
        "PingNode": grpc.unary_unary_rpc_method_handler(
            servicer.PingNode,
            request_deserializer=Empty.FromString,
            response_serializer=AckResponse.SerializeToString,
        ),
    }
    generic_handler = grpc.method_handlers_generic_handler(
        "swarm_v2.SwarmNodeService", rpc_method_handlers
    )
    server.add_generic_rpc_handlers((generic_handler,))
