#!/usr/bin/env python3
"""
Genesis & Ed25519 Keyring Bootstrap Utility for Pure-P2P Hospital Swarm Learning.
Generates `genesis.json` + per-hospital Ed25519 keyfiles (and optional shared EZKL PK/VK).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_AI_MODULE_DIR = _THIS_DIR.parent
if str(_AI_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_MODULE_DIR))

from consensus.block import GenesisConfig
from consensus.crypto import derive_ed25519_keypair_from_seed
from dl_core.denseunet_foundation import (
    compute_deterministic_weight_hash,
    load_foundation_checkpoint,
)

logger = logging.getLogger("consensus.genesis_init")

DEFAULT_HOSPITALS = [
    {
        "hospital_id": "hospital_brats2020",
        "endpoint": "127.0.0.1:50051",
        "modality_mask": [1.0, 1.0, 1.0, 1.0],  # Full 4 modalities: FLAIR, T1, T1ce, T2
    },
    {
        "hospital_id": "hospital_brats2021",
        "endpoint": "127.0.0.1:50052",
        "modality_mask": [0.0, 1.0, 1.0, 0.0],  # Missing FLAIR & T2 (T1 + T1ce only)
    },
    {
        "hospital_id": "hospital_brats2022",
        "endpoint": "127.0.0.1:50053",
        "modality_mask": [1.0, 0.0, 1.0, 1.0],  # Missing native T1
    },
    {
        "hospital_id": "hospital_peds_ssa",
        "endpoint": "127.0.0.1:50054",
        "modality_mask": [1.0, 1.0, 1.0, 0.0],  # Missing T2
    },
]


def initialize_swarm_genesis(
    output_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    hospitals: list[dict[str, Any]] | None = None,
    chain_id: str = "hospital-swarm-bft-v1",
    leader_window_size: int = 2,
    tau_sq: float = 25.0,
    proj_dim: int = 64,
    max_clients: int = 0,
    force: bool = False,
    precomputed_weight_hash: str | None = None,
) -> tuple[GenesisConfig, dict[str, str]]:
    """
    Creates `genesis.json` and `keys/{hospital_id}.key` inside `output_dir`.
    Returns `(genesis_config, {hospital_id: privkey_hex})`.
    """
    out = Path(output_dir)
    keys_dir = out / "keys"
    genesis_path = out / "genesis.json"
    keys_dir.mkdir(parents=True, exist_ok=True)

    hosp_list = hospitals or DEFAULT_HOSPITALS
    privkeys: dict[str, str] = {}
    peers_dict: dict[str, dict[str, Any]] = {}

    for h in hosp_list:
        hid = str(h["hospital_id"])
        priv_hex, pub_hex = derive_ed25519_keypair_from_seed(f"{chain_id}:{hid}")
        privkeys[hid] = priv_hex
        key_file = keys_dir / f"{hid}.key"
        if force or not key_file.exists():
            key_file.write_text(priv_hex, encoding="utf-8")

        peers_dict[hid] = {
            "endpoint": str(h["endpoint"]),
            "pubkey_hex": pub_hex,
            "modality_mask": [float(x) for x in h.get("modality_mask", [1.0, 1.0, 1.0, 1.0])],
        }

    if genesis_path.exists() and not force:
        existing = GenesisConfig.from_dict(json.loads(genesis_path.read_text(encoding="utf-8")))
        return existing, privkeys

    if precomputed_weight_hash is not None:
        init_hash = precomputed_weight_hash
    elif checkpoint_path is not None and Path(checkpoint_path).exists():
        sd, _ = load_foundation_checkpoint(checkpoint_path)
        init_hash = compute_deterministic_weight_hash(sd)
    else:
        raise FileNotFoundError(f"Foundation checkpoint not found for Genesis hash: {checkpoint_path}")

    initial_leader = str(hosp_list[0]["hospital_id"])
    initial_credits = {str(h["hospital_id"]): 100.0 for h in hosp_list}

    genesis = GenesisConfig(
        chain_id=chain_id,
        initial_leader_id=initial_leader,
        initial_global_weight_hash=init_hash,
        peers=peers_dict,
        initial_credit_scores=initial_credits,
        leader_window_size=leader_window_size,
        tau_sq=tau_sq,
        proj_dim=proj_dim,
        max_clients=max_clients,
    )
    genesis_path.write_text(json.dumps(genesis.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    logger.info(
        f"Initialized Genesis '{genesis_path}' | Initial Leader: {initial_leader} | "
        f"Peers: {list(peers_dict.keys())} | Weight SHA256: {init_hash[:16]}..."
    )
    return genesis, privkeys


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Bootstrap Pure-P2P Hospital Swarm Genesis & Ed25519 Keys")
    parser.add_argument("--output-dir", type=str, default=str(_AI_MODULE_DIR / "configs" / "swarm_genesis"))
    parser.add_argument("--checkpoint", type=str, default=str(_AI_MODULE_DIR / "stage2_ft_best.pt"))
    parser.add_argument("--host-mode", choices=["local", "docker"], default="local")
    parser.add_argument("--proj-dim", type=int, default=64)
    parser.add_argument("--tau-sq", type=float, default=25.0)
    parser.add_argument("--max-clients", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.host_mode == "docker":
        hospitals = [
            {**h, "endpoint": f"{h['hospital_id']}:{h['endpoint'].split(':')[-1]}"}
            for h in DEFAULT_HOSPITALS
        ]
    else:
        hospitals = DEFAULT_HOSPITALS

    initialize_swarm_genesis(
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        hospitals=hospitals,
        proj_dim=args.proj_dim,
        tau_sq=args.tau_sq,
        max_clients=args.max_clients,
        force=args.force,
    )


if __name__ == "__main__":
    main()
