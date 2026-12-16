#!/usr/bin/env python3
"""
Ed25519 Asymmetric Cryptography & Canonical Domain-Separated Message Signing
for Hospital Swarm Learning (SignedReceipts, HotStuff Votes, QCs, and Commitments).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generates a raw 32-byte Ed25519 `(private_key_hex, public_key_hex)` pair."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    priv_bytes = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return priv_bytes.hex(), pub_bytes.hex()


def derive_ed25519_keypair_from_seed(seed_label: str) -> tuple[str, str]:
    """Deterministically derives an Ed25519 keypair from a string label (useful for reproducible genesis/tests)."""
    seed32 = hashlib.sha256(seed_label.encode("utf-8")).digest()
    priv = Ed25519PrivateKey.from_private_bytes(seed32)
    pub = priv.public_key()
    pub_bytes = pub.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return seed32.hex(), pub_bytes.hex()


def ed25519_public_key_hex_from_private(privkey_hex: str) -> str:
    """Derives the raw 32-byte Ed25519 public key hex from a private key hex string."""
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(privkey_hex))
    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return pub_bytes.hex()


def sign_bytes(privkey_hex: str, message: bytes) -> bytes:
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(privkey_hex))
    return priv.sign(message)


def sign_hex(privkey_hex: str, message: bytes) -> str:
    return sign_bytes(privkey_hex, message).hex()


def verify_signature(pubkey_hex: str, message: bytes, signature: bytes) -> bool:
    if not pubkey_hex or not signature:
        return False
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pubkey_hex))
        pub.verify(signature, message)
        return True
    except (InvalidSignature, ValueError, TypeError):
        return False


def verify_signature_hex(pubkey_hex: str, message: bytes, sig_hex: str) -> bool:
    try:
        return verify_signature(pubkey_hex, message, bytes.fromhex(sig_hex))
    except ValueError:
        return False


def compute_delta_commitment(serialized_delta_bytes: bytes, nonce: str) -> str:
    """Computes cryptographic commitment `C_i = SHA256(delta_bytes || ':' || nonce)`."""
    h = hashlib.sha256()
    h.update(serialized_delta_bytes)
    h.update(b":")
    h.update(nonce.encode("utf-8"))
    return h.hexdigest()


# ------------------------------------------------------------------------------
# Domain-Separated Canonical Message Builders
# ------------------------------------------------------------------------------

def canonical_client_update_msg(
    round_id: int,
    view_number: int,
    hospital_id: str,
    base_weight_hash: str,
    commitment_ci: str,
    nonce: str,
) -> bytes:
    payload = {
        "domain": "SWARM_CLIENT_UPDATE_V1",
        "round_id": int(round_id),
        "view_number": int(view_number),
        "hospital_id": str(hospital_id),
        "base_weight_hash": str(base_weight_hash),
        "commitment_ci": str(commitment_ci),
        "nonce": str(nonce),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_receipt_msg(
    round_id: int,
    view_number: int,
    hospital_id: str,
    leader_id: str,
    commitment_ci: str,
    timestamp_ms: int,
    accepted: bool,
) -> bytes:
    payload = {
        "domain": "SWARM_LEADER_RECEIPT_V1",
        "round_id": int(round_id),
        "view_number": int(view_number),
        "hospital_id": str(hospital_id),
        "leader_id": str(leader_id),
        "commitment_ci": str(commitment_ci),
        "timestamp_ms": int(timestamp_ms),
        "accepted": bool(accepted),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_vote_msg(
    phase: str,
    round_id: int,
    view_number: int,
    block_hash: str,
) -> bytes:
    return f"SWARM_HOTSTUFF_VOTE_V1:{phase}:{int(round_id)}:{int(view_number)}:{block_hash}".encode("utf-8")


def canonical_envelope_msg(
    msg_type: str,
    round_id: int,
    view_number: int,
    sender_id: str,
    payload_bytes: bytes,
) -> bytes:
    body_hash = hashlib.sha256(payload_bytes).hexdigest()
    return f"SWARM_ENVELOPE_V1:{msg_type}:{int(round_id)}:{int(view_number)}:{sender_id}:{body_hash}".encode("utf-8")


def canonical_public_commit_msg(
    round_id: int,
    hospital_id: str,
    commitment_ci: str,
    zkp_sha256: str,
) -> bytes:
    payload: dict[str, Any] = {
        "domain": "SWARM_PUBLIC_COMMIT_V1",
        "round_id": int(round_id),
        "hospital_id": str(hospital_id),
        "commitment_ci": str(commitment_ci),
        "zkp_sha256": str(zkp_sha256),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
