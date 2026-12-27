#!/usr/bin/env python3
"""
Basic 3-Phase HotStuff State Machine (PREPARE -> PRE_COMMIT -> COMMIT -> DECIDE),
Pacemaker View-Change (`NEW_VIEW`), Anti-Censorship (`PUBLIC_COMMIT`), and Proposal Auditor.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from typing import Any

from consensus.block import (
    Block,
    GenesisConfig,
    QuorumCertificate,
    compute_updated_governance_state,
)
from consensus.crypto import (
    canonical_client_update_msg,
    canonical_public_commit_msg,
    canonical_vote_msg,
    sign_hex,
    verify_signature_hex,
)
from consensus.election import elect_leader_weighted_round_robin

logger = logging.getLogger("consensus.hotstuff")


class BasicHotStuffStateMachine:
    """
    Byzantine Fault-Tolerant Basic 3-Phase HotStuff per Training Round R.
    For `n` hospitals, tolerates `f = (n - 1) // 3` Byzantine faults (`quorum = n - f`,
    ensuring any two quorums intersect in at least `n - 2f >= f + 1` replicas).
    """

    def __init__(
        self,
        node_id: str,
        privkey_hex: str,
        genesis: GenesisConfig,
    ):
        self.node_id = node_id
        self.privkey_hex = privkey_hex
        self.genesis = genesis
        self.pubkeys_map = dict(genesis.pubkeys_map)
        self._recompute_quorum()

        self._lock = threading.RLock()

        # Round & View state
        self.cur_round: int = 1
        self.cur_view: int = 0

        # HotStuff QCs
        self.prepare_qc: QuorumCertificate | None = None
        self.precommit_qc: QuorumCertificate | None = None
        self.locked_qc: QuorumCertificate | None = None
        self.commit_qc: QuorumCertificate | None = None
        self.high_qc: QuorumCertificate | None = None

        # Active block proposal per (round_id, view_number)
        self.proposals: dict[tuple[int, int], Block] = {}
        self.equivocated_views: set[tuple[int, int]] = set()

        # Vote pool on Leader: {(round_id, view_number, phase, block_hash): {voter_id: sig_hex}}
        self.vote_pool: dict[tuple[int, int, str, str], dict[str, str]] = {}

        # Anti-Censorship: verified PUBLIC_COMMIT broadcasts received in current round
        # {round_id: {hospital_id: {"commitment_ci": str, "zkp_sha256": str, "sig_hex": str, "ts": float}}}
        self.public_commits: dict[int, dict[str, dict[str, Any]]] = {}

        # Client's own SignedReceipt obtained from Leader in (round_id, view_number)
        self.my_receipts: dict[tuple[int, int], dict[str, Any]] = {}

        # Pacemaker NEW_VIEW pool: {(round_id, target_view): {sender_id: payload_dict}}
        self.new_view_pool: dict[tuple[int, int], dict[str, dict[str, Any]]] = {}
        self.failed_leaders_by_round: dict[int, set[str]] = {}

    def _recompute_quorum(self) -> None:
        self.n = len(self.pubkeys_map)
        self.f = (self.n - 1) // 3 if self.n > 0 else 0
        # General BFT quorum for arbitrary n >= 3f + 1 is Q = n - f
        # (guarantees quorum intersection >= n - 2f >= f + 1, preventing forks when n = 5, 6, ...).
        self.quorum = max(1, self.n - self.f)

    def add_peer(self, hospital_id: str, pubkey_hex: str) -> None:
        """Dynamically admits a newly approved hospital peer and recalculates BFT quorum."""
        with self._lock:
            self.pubkeys_map[str(hospital_id)] = str(pubkey_hex)
            self._recompute_quorum()
            logger.info(
                f"[{self.node_id}] Membership updated: admitted '{hospital_id}' -> "
                f"n={self.n}, f={self.f}, quorum={self.quorum}"
            )

    def reset_for_round(self, round_id: int) -> None:
        with self._lock:
            self.cur_round = int(round_id)
            self.cur_view = 0
            self.prepare_qc = None
            self.precommit_qc = None
            self.locked_qc = None
            self.commit_qc = None
            self.high_qc = None
            self.vote_pool = {k: v for k, v in self.vote_pool.items() if k[0] >= round_id}
            self.proposals = {k: v for k, v in self.proposals.items() if k[0] >= round_id}

    def get_expected_leader(self, round_id: int, view_number: int, last_block: Block) -> str:
        return elect_leader_weighted_round_robin(
            round_id=round_id,
            view_number=view_number,
            prev_block_hash=last_block.compute_hash(),
            credit_scores=last_block.credit_scores,
            leader_window=last_block.leader_window,
            genesis_leader=self.genesis.initial_leader_id,
        )

    def record_my_receipt(self, round_id: int, view_number: int, receipt_info: dict[str, Any]) -> None:
        with self._lock:
            self.my_receipts[(int(round_id), int(view_number))] = dict(receipt_info)

    def record_public_commit(self, round_id: int, payload: dict[str, Any]) -> bool:
        """Verifies and stores a peer's `PUBLIC_COMMIT` anti-censorship broadcast."""
        hid = str(payload.get("hospital_id", ""))
        ci = str(payload.get("commitment_ci", ""))
        zkp_h = str(payload.get("zkp_sha256", ""))
        sig_hex = str(payload.get("sig_hex", ""))
        pub = self.pubkeys_map.get(hid)
        if not pub:
            return False
        msg = canonical_public_commit_msg(round_id, hid, ci, zkp_h)
        if not verify_signature_hex(pub, msg, sig_hex):
            return False
        with self._lock:
            self.public_commits.setdefault(int(round_id), {})[hid] = {
                "hospital_id": hid,
                "leader_id": payload.get("leader_id"),
                "commitment_ci": ci,
                "zkp_sha256": zkp_h,
                "sig_hex": sig_hex,
                "timestamp": float(payload.get("timestamp", time.time())),
            }
        return True

    def safe_node(self, block: Block) -> bool:
        """HotStuff SafeNode predicate (Safety branch + Liveness branch)."""
        with self._lock:
            if self.locked_qc is None:
                return True
            if block.compute_hash() == self.locked_qc.block_hash:
                return True
            if block.prev_block_hash == self.locked_qc.block_hash:
                return True
            if block.high_qc:
                h_qc = QuorumCertificate.from_dict(block.high_qc)
                if h_qc.is_valid(self.quorum, self.pubkeys_map) and h_qc.view_number > self.locked_qc.view_number:
                    return True
            return False

    def sign_vote(self, phase: str, round_id: int, view_number: int, block_hash: str) -> str:
        msg = canonical_vote_msg(phase, round_id, view_number, block_hash)
        return sign_hex(self.privkey_hex, msg)

    def add_vote(
        self,
        phase: str,
        round_id: int,
        view_number: int,
        block_hash: str,
        voter_id: str,
        sig_hex: str,
    ) -> QuorumCertificate | None:
        """Verifies an incoming HotStuff vote on the Leader and returns a QC once `n - f` votes arrive."""
        pub = self.pubkeys_map.get(voter_id)
        if not pub:
            return None
        msg = canonical_vote_msg(phase, round_id, view_number, block_hash)
        if not verify_signature_hex(pub, msg, sig_hex):
            logger.warning(f"[{self.node_id}] Invalid {phase} vote signature from '{voter_id}'")
            return None

        with self._lock:
            key = (int(round_id), int(view_number), phase, block_hash)
            bucket = self.vote_pool.setdefault(key, {})
            bucket[voter_id] = sig_hex
            if len(bucket) >= self.quorum:
                return QuorumCertificate(
                    phase=phase,
                    round_id=int(round_id),
                    view_number=int(view_number),
                    block_hash=block_hash,
                    signatures=dict(bucket),
                )
        return None

    def register_and_audit_proposal(
        self,
        block: Block,
        last_committed_block: Block,
        zkp_verify_leader_fn,
    ) -> tuple[bool, str]:
        """
        Full 4-step Replica Proposal Verification (Section 7 Phase 4):
          2a. Verify expected Leader identity, proposer Ed25519 signature, Equivocation, and SafeNode.
          2b. Verify Leader Aggregation ZKP (`pi_aggr`) and anchor `prev_block_hash`.
          2c. Anti-Censorship check against Replica's own `SignedReceipt` & `PUBLIC_COMMIT` pool.
          2d. Verify cryptographic evidence in `slash_records` and deterministic `credit_scores` / `leader_window`.
        """
        r = block.round_id
        v = block.view_number
        expected_leader = self.get_expected_leader(r, v, last_committed_block)
        if block.proposer_id != expected_leader:
            return False, f"Unexpected proposer '{block.proposer_id}' (expected '{expected_leader}' for R={r}, V={v})"

        if block.prev_block_hash != last_committed_block.compute_hash():
            return False, "prev_block_hash does not match latest committed block"

        block_hash = block.compute_hash()
        proposer_pub = self.pubkeys_map.get(block.proposer_id, "")
        if not verify_signature_hex(proposer_pub, block_hash.encode("utf-8"), block.proposer_sig_hex):
            return False, "Invalid proposer Ed25519 signature on Block header"

        with self._lock:
            rv = (r, v)
            if rv in self.equivocated_views:
                return False, f"Leader '{block.proposer_id}' already equivocated in (R={r}, V={v})"
            if rv in self.proposals and self.proposals[rv].compute_hash() != block_hash:
                self.equivocated_views.add(rv)
                return False, f"EQUIVOCATION detected by '{block.proposer_id}' in (R={r}, V={v})"

            if not self.safe_node(block):
                return False, "Block failed HotStuff SafeNode rule"

        # 2b: Verify Leader Aggregation ZKP
        if len(block.included_commitments) < self.quorum:
            return False, f"Insufficient included commitments ({len(block.included_commitments)} < {self.quorum})"

        if not zkp_verify_leader_fn(block):
            return False, "Leader aggregation ZKP verification failed!"

        # 2c: Anti-Censorship Audit
        included_map = {str(c["hospital_id"]): str(c["commitment_ci"]) for c in block.included_commitments}
        slashed_ids = {str(s["hospital_id"]) for s in block.slash_records}

        with self._lock:
            my_rec = self.my_receipts.get((r, v))
            if my_rec and my_rec.get("accepted"):
                if self.node_id not in included_map and self.node_id not in slashed_ids:
                    return False, (
                        f"CENSORSHIP DETECTED: '{self.node_id}' holds valid SignedReceipt "
                        f"from '{block.proposer_id}' but was excluded from Block {r}!"
                    )
            for pub_hid, pub_info in self.public_commits.get(r, {}).items():
                # Any peer with a timely verified PUBLIC_COMMIT (e.g. receipt-backed or withheld-receipt broadcast)
                # that is neither included nor legitimately slashed proves Leader censorship!
                if pub_info.get("leader_id") in (None, "", block.proposer_id):
                    if pub_hid not in included_map and pub_hid not in slashed_ids:
                        return False, (
                            f"CENSORSHIP DETECTED via PUBLIC_COMMIT: honest hospital '{pub_hid}' "
                            f"was omitted by Leader '{block.proposer_id}' in (R={r}, V={v})!"
                        )

        # Verify every included commitment carries a valid client Ed25519 signature
        for c in block.included_commitments:
            cid = str(c["hospital_id"])
            cpub = self.pubkeys_map.get(cid, "")
            c_msg = canonical_client_update_msg(
                round_id=r,
                view_number=int(c.get("view_number", v)),
                hospital_id=cid,
                base_weight_hash=last_committed_block.global_weight_hash,
                commitment_ci=str(c["commitment_ci"]),
                nonce=str(c["nonce"]),
            )
            if not verify_signature_hex(cpub, c_msg, str(c["client_sig_hex"])):
                return False, f"Invalid client signature in included_commitments for '{cid}'"

        # 2d: Verify Slash Records cryptographic evidence & deterministic Credit/Window state
        for s in block.slash_records:
            offender = str(s["hospital_id"])
            reason = str(s.get("reason", ""))
            if reason == "FAULTY_LEADER":
                # Must reference a prior failed view in the same round (`0 .. v-1`)
                failed_v = int(s.get("failed_view", -1))
                if failed_v < 0 or failed_v >= v:
                    return False, f"Invalid FAULTY_LEADER slash record view={failed_v} at current view={v}"
                expected_failed = self.get_expected_leader(r, failed_v, last_committed_block)
                if offender != expected_failed:
                    return False, f"Invalid FAULTY_LEADER target '{offender}' != '{expected_failed}'"
            else:
                # Client slash record MUST attach signed client update metadata proving non-repudiation
                ev = s.get("evidence", {})
                opub = self.pubkeys_map.get(offender, "")
                ev_msg = canonical_client_update_msg(
                    round_id=r,
                    view_number=int(ev.get("view_number", 0)),
                    hospital_id=offender,
                    base_weight_hash=str(ev.get("base_weight_hash", "")),
                    commitment_ci=str(ev.get("commitment_ci", "")),
                    nonce=str(ev.get("nonce", "")),
                )
                if not verify_signature_hex(opub, ev_msg, str(ev.get("client_sig_hex", ""))):
                    return False, f"Unverified client slash evidence against '{offender}' (anti-framing check)"

        exp_credits, exp_window = compute_updated_governance_state(
            prev_credits=last_committed_block.credit_scores,
            prev_leader_window=last_committed_block.leader_window,
            proposer_id=block.proposer_id,
            included_commitments=block.included_commitments,
            slash_records=block.slash_records,
            window_size=self.genesis.leader_window_size,
            new_peers=block.new_peers,
        )
        for nid, sc in exp_credits.items():
            if abs(float(block.credit_scores.get(nid, -999.0)) - sc) > 1e-2:
                return False, f"Credit score mismatch for '{nid}': block={block.credit_scores.get(nid)} vs expected={sc}"
        if list(block.leader_window) != exp_window:
            return False, f"Leader window mismatch: {block.leader_window} != {exp_window}"

        with self._lock:
            self.proposals[(r, v)] = copy.deepcopy(block)
        return True, "OK"

    def on_pre_commit_qc(self, prepare_qc: QuorumCertificate) -> tuple[bool, str]:
        if prepare_qc.phase != "PREPARE" or not prepare_qc.is_valid(self.quorum, self.pubkeys_map):
            return False, "Invalid PrepareQC"
        with self._lock:
            self.prepare_qc = prepare_qc
            self.locked_qc = prepare_qc
            if self.high_qc is None or prepare_qc.view_number >= self.high_qc.view_number:
                self.high_qc = prepare_qc
        return True, "OK"

    def on_commit_qc(self, precommit_qc: QuorumCertificate) -> tuple[bool, str]:
        if precommit_qc.phase != "PRE_COMMIT" or not precommit_qc.is_valid(self.quorum, self.pubkeys_map):
            return False, "Invalid PreCommitQC"
        with self._lock:
            self.precommit_qc = precommit_qc
            if self.high_qc is None or precommit_qc.view_number >= self.high_qc.view_number:
                self.high_qc = precommit_qc
        return True, "OK"

    def record_new_view(self, round_id: int, target_view: int, sender_id: str, payload: dict[str, Any]) -> bool:
        """Records a Pacemaker `NEW_VIEW` message; returns True once `n - f` peers agree to enter `target_view`."""
        with self._lock:
            bucket = self.new_view_pool.setdefault((int(round_id), int(target_view)), {})
            bucket[sender_id] = payload
            if payload.get("high_qc"):
                cand_qc = QuorumCertificate.from_dict(payload["high_qc"])
                if cand_qc.is_valid(self.quorum, self.pubkeys_map):
                    if self.high_qc is None or cand_qc.view_number > self.high_qc.view_number:
                        self.high_qc = cand_qc
            return len(bucket) >= self.quorum

    def advance_to_view(self, round_id: int, new_view: int, failed_leader_id: str | None = None) -> None:
        with self._lock:
            if round_id == self.cur_round and new_view > self.cur_view:
                self.cur_view = int(new_view)
                if failed_leader_id:
                    self.failed_leaders_by_round.setdefault(int(round_id), set()).add(failed_leader_id)
                logger.warning(
                    f"[{self.node_id}] [PACEMAKER] View-Change triggered in Round {round_id} -> View {new_view} "
                    f"(failed_leader={failed_leader_id})"
                )
