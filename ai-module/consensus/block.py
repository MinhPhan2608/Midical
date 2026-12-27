#!/usr/bin/env python3
"""
Blockchain Data Structures (GenesisConfig, Block, QuorumCertificate),
Two-Way Credit/Slashing Governance Engine, and Append-Only JSONL Ledger Storage.
"""

from __future__ import annotations

import copy
import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from consensus.crypto import canonical_vote_msg, verify_signature_hex


# Credit & Slashing constants matching Section 8 Governance Matrix
REWARD_HONEST_UPDATE = 5.0
PENALTY_INVALID_ZKP_OR_REPLAY = 15.0
PENALTY_MODEL_POISONING = 20.0
PENALTY_STRAGGLER = 2.0
PENALTY_FAULTY_LEADER = 30.0
MAX_CREDIT_SCORE = 250.0


@dataclass
class QuorumCertificate:
    phase: str                      # "PREPARE", "PRE_COMMIT", "COMMIT"
    round_id: int
    view_number: int
    block_hash: str
    signatures: dict[str, str]      # {hospital_id: ed25519_sig_hex}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuorumCertificate:
        return cls(
            phase=str(data["phase"]),
            round_id=int(data["round_id"]),
            view_number=int(data["view_number"]),
            block_hash=str(data["block_hash"]),
            signatures={str(k): str(v) for k, v in data.get("signatures", {}).items()},
        )

    def is_valid(self, quorum_size: int, pubkeys_hex: dict[str, str]) -> bool:
        if len(self.signatures) < quorum_size:
            return False
        msg = canonical_vote_msg(self.phase, self.round_id, self.view_number, self.block_hash)
        valid_voters = 0
        for voter_id, sig_hex in self.signatures.items():
            pub = pubkeys_hex.get(voter_id)
            if pub and verify_signature_hex(pub, msg, sig_hex):
                valid_voters += 1
        return valid_voters >= quorum_size


@dataclass
class Block:
    round_id: int
    view_number: int
    prev_block_hash: str
    proposer_id: str
    global_weight_hash: str
    agg_method: str
    zkp_proof_aggr_b64: str
    w_prev_proj: list[float]
    w_next_proj: list[float]
    included_commitments: list[dict[str, Any]]
    slash_records: list[dict[str, Any]]
    credit_scores: dict[str, float]
    leader_window: list[str]
    high_qc: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.time)
    proposer_sig_hex: str = ""
    new_peers: list[dict[str, Any]] = field(default_factory=list)
    round_metrics: dict[str, Any] = field(default_factory=dict)

    def header_dict_unsigned(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("proposer_sig_hex", None)
        if not self.new_peers:
            d.pop("new_peers", None)
        else:
            d["new_peers"] = sorted(
                [
                    {
                        "hospital_id": str(p["hospital_id"]),
                        "endpoint": str(p["endpoint"]),
                        "pubkey_hex": str(p["pubkey_hex"]),
                        "modality_mask": [round(float(x), 4) for x in p.get("modality_mask", [1.0, 1.0, 1.0, 1.0])],
                        "initial_credit": round(float(p.get("initial_credit", 100.0)), 4),
                    }
                    for p in self.new_peers
                ],
                key=lambda item: item["hospital_id"],
            )
        if not self.round_metrics:
            d.pop("round_metrics", None)
        else:
            d["round_metrics"] = {
                str(k): (round(float(v), 6) if isinstance(v, (int, float)) else v)
                for k, v in sorted(self.round_metrics.items())
            }
        # Round floats deterministically for canonical hashing
        d["credit_scores"] = {k: round(float(v), 4) for k, v in sorted(self.credit_scores.items())}
        d["w_prev_proj"] = [round(float(x), 6) for x in self.w_prev_proj]
        d["w_next_proj"] = [round(float(x), 6) for x in self.w_next_proj]
        d["timestamp"] = round(float(self.timestamp), 3)
        return d

    def compute_hash(self) -> str:
        payload = json.dumps(self.header_dict_unsigned(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        d = self.header_dict_unsigned()
        d["proposer_sig_hex"] = self.proposer_sig_hex
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Block:
        return cls(
            round_id=int(data["round_id"]),
            view_number=int(data["view_number"]),
            prev_block_hash=str(data["prev_block_hash"]),
            proposer_id=str(data["proposer_id"]),
            global_weight_hash=str(data["global_weight_hash"]),
            agg_method=str(data.get("agg_method", "opcm")),
            zkp_proof_aggr_b64=str(data.get("zkp_proof_aggr_b64", "")),
            w_prev_proj=[float(x) for x in data.get("w_prev_proj", [])],
            w_next_proj=[float(x) for x in data.get("w_next_proj", [])],
            included_commitments=list(data.get("included_commitments", [])),
            slash_records=list(data.get("slash_records", [])),
            credit_scores={str(k): float(v) for k, v in data.get("credit_scores", {}).items()},
            leader_window=[str(x) for x in data.get("leader_window", [])],
            high_qc=data.get("high_qc"),
            timestamp=float(data.get("timestamp", 0.0)),
            proposer_sig_hex=str(data.get("proposer_sig_hex", "")),
            new_peers=list(data.get("new_peers", [])),
            round_metrics=dict(data.get("round_metrics", {})),
        )


@dataclass
class GenesisConfig:
    chain_id: str
    initial_leader_id: str
    initial_global_weight_hash: str
    peers: dict[str, dict[str, Any]]    # {hospital_id: {endpoint, pubkey_hex, modality_mask}}
    initial_credit_scores: dict[str, float]
    leader_window_size: int = 2
    tau_sq: float = 25.0
    proj_dim: int = 64
    timestamp: float = 1700000000.0
    max_clients: int = 0

    @property
    def effective_max_clients(self) -> int:
        return max(int(self.max_clients), len(self.peers))

    def add_peer(
        self,
        hospital_id: str,
        endpoint: str,
        pubkey_hex: str,
        modality_mask: list[float] | tuple[float, ...] = (1.0, 1.0, 1.0, 1.0),
    ) -> bool:
        hid = str(hospital_id)
        existed = hid in self.peers
        self.peers[hid] = {
            "endpoint": str(endpoint),
            "pubkey_hex": str(pubkey_hex),
            "modality_mask": [float(x) for x in modality_mask],
        }
        return not existed

    def create_genesis_block(self) -> Block:
        return Block(
            round_id=0,
            view_number=0,
            prev_block_hash="0" * 64,
            proposer_id="GENESIS",
            global_weight_hash=self.initial_global_weight_hash,
            agg_method="genesis",
            zkp_proof_aggr_b64="",
            w_prev_proj=[],
            w_next_proj=[],
            included_commitments=[],
            slash_records=[],
            credit_scores=dict(self.initial_credit_scores),
            leader_window=[],
            high_qc=None,
            timestamp=self.timestamp,
            proposer_sig_hex="GENESIS",
        )

    @property
    def pubkeys_map(self) -> dict[str, str]:
        return {nid: str(info["pubkey_hex"]) for nid, info in self.peers.items()}

    @property
    def endpoints_map(self) -> dict[str, str]:
        return {nid: str(info["endpoint"]) for nid, info in self.peers.items()}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenesisConfig:
        return cls(
            chain_id=str(data["chain_id"]),
            initial_leader_id=str(data["initial_leader_id"]),
            initial_global_weight_hash=str(data["initial_global_weight_hash"]),
            peers=dict(data["peers"]),
            initial_credit_scores={str(k): float(v) for k, v in data["initial_credit_scores"].items()},
            leader_window_size=int(data.get("leader_window_size", 2)),
            tau_sq=float(data.get("tau_sq", 25.0)),
            proj_dim=int(data.get("proj_dim", 64)),
            timestamp=float(data.get("timestamp", 1700000000.0)),
            max_clients=int(data.get("max_clients", 0)),
        )


def compute_updated_governance_state(
    prev_credits: dict[str, float],
    prev_leader_window: list[str],
    proposer_id: str,
    included_commitments: list[dict[str, Any]],
    slash_records: list[dict[str, Any]],
    window_size: int = 2,
    new_peers: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """
    Deterministically computes next `(credit_scores, leader_window)` from round outcomes.
    Both Leader and Replicas run this exact function to enforce transparent governance.
    """
    scores = {nid: float(sc) for nid, sc in prev_credits.items()}
    if new_peers:
        for peer in new_peers:
            hid = str(peer["hospital_id"])
            if hid not in scores:
                scores[hid] = round(float(peer.get("initial_credit", 100.0)), 4)
    included_ids = {str(c["hospital_id"]) for c in included_commitments}
    slashed_ids: set[str] = set()

    for rec in slash_records:
        offender = str(rec["hospital_id"])
        reason = str(rec.get("reason", "INVALID_ZKP_OR_REPLAY"))
        slashed_ids.add(offender)
        if offender not in scores:
            continue
        if reason == "MODEL_POISONING":
            penalty = PENALTY_MODEL_POISONING
        elif reason == "FAULTY_LEADER":
            penalty = PENALTY_FAULTY_LEADER
        else:
            penalty = PENALTY_INVALID_ZKP_OR_REPLAY
        scores[offender] = round(max(0.0, scores[offender] - penalty), 4)

    for nid in sorted(scores.keys()):
        if nid in included_ids and nid not in slashed_ids:
            scores[nid] = round(min(MAX_CREDIT_SCORE, scores[nid] + REWARD_HONEST_UPDATE), 4)
        elif nid not in included_ids and nid not in slashed_ids:
            # Mild straggler penalty (preserves ability to rejoin later rounds)
            scores[nid] = round(max(1.0, scores[nid] - PENALTY_STRAGGLER), 4)

    new_window = list(prev_leader_window) + [proposer_id]
    if window_size > 0:
        new_window = new_window[-window_size:]
    else:
        new_window = []

    return scores, new_window


class LedgerStorage:
    """Thread-safe append-only JSONL blockchain ledger persisted per hospital node."""

    def __init__(self, genesis: GenesisConfig, ledger_path: str | Path):
        self.genesis = genesis
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._blocks: list[Block] = []
        self._commit_qcs: dict[int, QuorumCertificate] = {}
        self._load_or_init()

    def _load_or_init(self) -> None:
        with self._lock:
            genesis_block = self.genesis.create_genesis_block()
            if not self.ledger_path.exists() or self.ledger_path.stat().st_size == 0:
                self._blocks = [genesis_block]
                self._persist_record(genesis_block, None)
                return

            loaded_blocks: list[Block] = []
            for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                blk = Block.from_dict(rec["block"])
                loaded_blocks.append(blk)
                if rec.get("commit_qc"):
                    self._commit_qcs[blk.round_id] = QuorumCertificate.from_dict(rec["commit_qc"])

            self._blocks = loaded_blocks if loaded_blocks else [genesis_block]

    def _persist_record(self, block: Block, commit_qc: QuorumCertificate | None) -> None:
        entry = {
            "block_hash": block.compute_hash(),
            "block": block.to_dict(),
            "commit_qc": commit_qc.to_dict() if commit_qc else None,
        }
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")

    def get_latest_committed_block(self) -> Block:
        with self._lock:
            return copy.deepcopy(self._blocks[-1])

    def get_block_by_round(self, round_id: int) -> Block | None:
        with self._lock:
            for b in self._blocks:
                if b.round_id == round_id:
                    return copy.deepcopy(b)
            return None

    def append_committed_block(self, block: Block, commit_qc: QuorumCertificate) -> bool:
        with self._lock:
            tip = self._blocks[-1]
            if block.round_id <= tip.round_id:
                return False
            if block.round_id != tip.round_id + 1:
                raise ValueError(f"Non-sequential block round {block.round_id} (tip={tip.round_id})")
            if block.prev_block_hash != tip.compute_hash():
                raise ValueError("Block prev_block_hash mismatch against ledger tip!")
            self._blocks.append(copy.deepcopy(block))
            self._commit_qcs[block.round_id] = copy.deepcopy(commit_qc)
            self._persist_record(block, commit_qc)
            return True

    def export_records_from(self, from_round: int) -> list[bytes]:
        with self._lock:
            out: list[bytes] = []
            for blk in self._blocks:
                if blk.round_id >= from_round and blk.round_id > 0:
                    qc = self._commit_qcs.get(blk.round_id)
                    rec = {
                        "block": blk.to_dict(),
                        "commit_qc": qc.to_dict() if qc else None,
                    }
                    out.append(json.dumps(rec, sort_keys=True).encode("utf-8"))
            return out

    def export_ledger_view(self, from_round: int = 0) -> list[bytes]:
        """Exports committed blocks (including Round 0 genesis when from_round == 0) for API/UI explorers."""
        with self._lock:
            out: list[bytes] = []
            for blk in self._blocks:
                if blk.round_id >= from_round:
                    qc = self._commit_qcs.get(blk.round_id)
                    rec = {
                        "block_hash": blk.compute_hash(),
                        "block": blk.to_dict(),
                        "commit_qc": qc.to_dict() if qc else None,
                    }
                    out.append(json.dumps(rec, sort_keys=True).encode("utf-8"))
            return out

    def import_synced_records(self, records_bytes: list[bytes], quorum_size: int) -> int:
        imported = 0
        with self._lock:
            for raw in records_bytes:
                rec = json.loads(raw.decode("utf-8"))
                blk = Block.from_dict(rec["block"])
                qc_dict = rec.get("commit_qc")
                if not qc_dict:
                    continue
                qc = QuorumCertificate.from_dict(qc_dict)
                if qc.phase != "COMMIT" or qc.block_hash != blk.compute_hash():
                    continue
                pubkeys = dict(self.genesis.pubkeys_map)
                for p in blk.new_peers:
                    pubkeys[str(p["hospital_id"])] = str(p["pubkey_hex"])
                # Determine active membership size at the committed round (so a newly onboarded
                # 5th node syncing historical Round 1 validates R1 against n=4 -> Q=3, while R2
                # with 5 members validates against n=5 -> Q=4).
                active_members = [k for k in (blk.credit_scores or {}) if k in pubkeys]
                min_floor = min(4, len(pubkeys))
                n_eff = len(active_members) if len(active_members) >= min_floor else len(pubkeys)
                f_eff = (n_eff - 1) // 3 if n_eff > 0 else 0
                req_quorum = max(1, n_eff - f_eff)
                if not qc.is_valid(req_quorum, pubkeys):
                    continue
                if blk.round_id == self._blocks[-1].round_id + 1 and blk.prev_block_hash == self._blocks[-1].compute_hash():
                    for p in blk.new_peers:
                        self.genesis.add_peer(
                            hospital_id=str(p["hospital_id"]),
                            endpoint=str(p["endpoint"]),
                            pubkey_hex=str(p["pubkey_hex"]),
                            modality_mask=p.get("modality_mask", [1.0, 1.0, 1.0, 1.0]),
                        )
                    self._blocks.append(blk)
                    self._commit_qcs[blk.round_id] = qc
                    self._persist_record(blk, qc)
                    imported += 1
        return imported
