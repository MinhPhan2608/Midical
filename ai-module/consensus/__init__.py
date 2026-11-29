"""
Byzantine Fault-Tolerant Consensus & Blockchain Ledger Package:
- `BasicHotStuffStateMachine` (3-Phase HotStuff + Pacemaker View-Change + Anti-Censorship)
- `elect_leader_weighted_round_robin` (Credit-weighted deterministic election + sliding window)
- `Block`, `QuorumCertificate`, `GenesisConfig`, `LedgerStorage`, `compute_updated_governance_state`
- Ed25519 cryptographic primitives (`crypto`)
"""

from consensus.block import (
    Block,
    GenesisConfig,
    LedgerStorage,
    QuorumCertificate,
    compute_updated_governance_state,
)
from consensus.crypto import (
    canonical_client_update_msg,
    canonical_envelope_msg,
    canonical_public_commit_msg,
    canonical_receipt_msg,
    canonical_vote_msg,
    compute_delta_commitment,
    derive_ed25519_keypair_from_seed,
    generate_ed25519_keypair,
    sign_bytes,
    sign_hex,
    verify_signature,
    verify_signature_hex,
)
from consensus.election import elect_leader_weighted_round_robin
from consensus.genesis_init import DEFAULT_HOSPITALS, initialize_swarm_genesis
from consensus.hotstuff import BasicHotStuffStateMachine

__all__ = [
    "Block",
    "GenesisConfig",
    "LedgerStorage",
    "QuorumCertificate",
    "compute_updated_governance_state",
    "elect_leader_weighted_round_robin",
    "BasicHotStuffStateMachine",
    "DEFAULT_HOSPITALS",
    "initialize_swarm_genesis",
    "generate_ed25519_keypair",
    "derive_ed25519_keypair_from_seed",
    "sign_bytes",
    "sign_hex",
    "verify_signature",
    "verify_signature_hex",
    "compute_delta_commitment",
    "canonical_client_update_msg",
    "canonical_receipt_msg",
    "canonical_vote_msg",
    "canonical_envelope_msg",
    "canonical_public_commit_msg",
]
