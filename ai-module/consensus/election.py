#!/usr/bin/env python3
"""
Deterministic Weighted Round Robin Leader Election with Sliding Window & View-Change Rotation.
"""

from __future__ import annotations

import hashlib


def elect_leader_weighted_round_robin(
    round_id: int,
    view_number: int,
    prev_block_hash: str,
    credit_scores: dict[str, float],
    leader_window: list[str],
    genesis_leader: str | None = None,
) -> str:
    """
    Deterministically elects a single Round Leader for `(round_id, view_number)`
    with zero network messages:
    1. If `round_id == 1` and `view_number == 0` and `genesis_leader` has credit > 0,
       returns `genesis_leader`.
    2. For `view_number == 0`: selects via credit-weighted lottery from nodes with `credit > 0`
       excluding recent leaders in `leader_window`.
    3. For `view_number > 0` (HotStuff view-change after leader timeout/censorship/fault):
       rotates deterministically away from the failed view-0..view-(V-1) leaders so a faulty
       leader cannot immediately re-elect itself on view change.
    """
    positive_nodes = [nid for nid, sc in sorted(credit_scores.items()) if float(sc) > 0.0]
    if not positive_nodes:
        raise RuntimeError("No hospital node has positive credit score (> 0) for leader election!")

    if round_id == 1 and view_number == 0 and genesis_leader in positive_nodes:
        return genesis_leader

    def _lottery_pick(candidates: list[str], v_idx: int) -> str:
        weights = [max(1, int(round(float(credit_scores[nid]) * 100.0))) for nid in candidates]
        total_w = sum(weights)
        seed_bytes = f"{prev_block_hash}:{int(round_id)}:{int(v_idx)}".encode("utf-8")
        ticket = int(hashlib.sha256(seed_bytes).hexdigest(), 16) % total_w
        cum = 0
        for nid, w in zip(candidates, weights):
            cum += w
            if ticket < cum:
                return nid
        return candidates[-1]

    # View 0 base candidate pool excludes recent leaders in sliding window
    base_eligible = [nid for nid in positive_nodes if nid not in set(leader_window)]
    if not base_eligible:
        base_eligible = list(positive_nodes)

    if view_number == 0:
        return _lottery_pick(base_eligible, 0)

    # For view_number > 0: exclude leaders of prior failed views in this round (modulo N)
    excluded_failed: set[str] = set()
    for prev_v in range(view_number):
        if len(excluded_failed) >= len(positive_nodes) - 1:
            excluded_failed.clear()
        prev_leader = (
            genesis_leader
            if (round_id == 1 and prev_v == 0 and genesis_leader in positive_nodes)
            else _lottery_pick(
                [n for n in base_eligible if n not in excluded_failed]
                or [n for n in positive_nodes if n not in excluded_failed],
                prev_v,
            )
        )
        excluded_failed.add(prev_leader)

    view_candidates = [n for n in base_eligible if n not in excluded_failed]
    if not view_candidates:
        view_candidates = [n for n in positive_nodes if n not in excluded_failed]
    if not view_candidates:
        view_candidates = list(positive_nodes)

    return _lottery_pick(view_candidates, view_number)
