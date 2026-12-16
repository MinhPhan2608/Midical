"""
Zero-Knowledge Proof (ZKP) Module for Decentralized Hospital Swarm Learning:
- `ClientUpdateVerifyCircuit` & `LeaderAggregationVerifyCircuit` (PyTorch -> ONNX -> Halo2 EZKL)
- `SwarmZKPManager` (Halo2 SNARK prove/verify with BN254 instance decoding + fast transcript mode)
"""

from zkp.circuits import (
    ClientUpdateVerifyCircuit,
    LeaderAggregationVerifyCircuit,
    LeaderTIESVerifyCircuit,
)
from zkp.zkp_manager import EZKLCompiledCircuit, SwarmZKPManager

__all__ = [
    "ClientUpdateVerifyCircuit",
    "LeaderAggregationVerifyCircuit",
    "LeaderTIESVerifyCircuit",
    "EZKLCompiledCircuit",
    "SwarmZKPManager",
]
