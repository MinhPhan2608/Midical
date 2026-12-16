#!/usr/bin/env python3
"""
Orthogonal Projection Calibration Merging (OPCM) & Weighted FedAvg Aggregators
for Decentralized Hospital Swarm Learning.
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any, Sequence

import torch

from dl_core.denseunet_foundation import apply_trainable_delta, is_trainable_param_key

logger = logging.getLogger("dl_core.opcm")


def opcm_project_matrix(
    delta_W_new: torch.Tensor,
    delta_W_merged_prev: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Projects delta_W_new onto the orthogonal subspace of delta_W_merged_prev using Truncated SVD.
    Removes directional interference that causes catastrophic forgetting across hospital domains.
    """
    orig_shape = delta_W_new.shape
    if delta_W_new.dim() < 2:
        return delta_W_new

    if delta_W_new.dim() > 2:
        W_new_2d = delta_W_new.reshape(orig_shape[0], -1)
        W_prev_2d = delta_W_merged_prev.reshape(orig_shape[0], -1)
    else:
        W_new_2d = delta_W_new
        W_prev_2d = delta_W_merged_prev

    d_out, d_in = W_new_2d.shape
    if d_out < 4 or d_in < 4:
        return delta_W_new

    try:
        U, S, Vh = torch.linalg.svd(W_prev_2d.float(), full_matrices=False)
        energy = torch.cumsum(S, dim=0) / (torch.sum(S) + 1e-8)
        mask_r = energy < alpha
        r_alpha = int(mask_r.sum().item()) + 1
        r_alpha = max(1, min(r_alpha, len(S)))

        U_sub = U[:, :r_alpha]
        V_sub = Vh[:r_alpha, :].T

        proj_coeff = U_sub.T @ W_new_2d.float() @ V_sub
        diag_coeff = torch.diag(proj_coeff)
        W_interfering = (U_sub * diag_coeff.unsqueeze(0)) @ V_sub.T

        W_proj = W_new_2d.float() - W_interfering
        return W_proj.to(delta_W_new.dtype).reshape(orig_shape)
    except Exception as exc:
        logger.warning(f"OPCM SVD projection fallback: {exc}. Retaining delta_W_new.")
        return delta_W_new


def federated_opcm_aggregate(
    global_theta: dict[str, torch.Tensor],
    client_models_dict: dict[str, dict[str, torch.Tensor]],
    client_order: Sequence[str] | None = None,
    alpha: float = 0.5,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """
    Performs Federated-OPCM aggregation over full client state dicts.
    Preserved for backward compatibility with existing unit tests.
    """
    if not client_models_dict:
        raise ValueError("Cannot perform OPCM aggregation on empty client_models_dict.")

    if client_order is None:
        client_order = sorted(client_models_dict.keys())
    else:
        client_order = [c for c in client_order if c in client_models_dict]
    if not client_order:
        client_order = sorted(client_models_dict.keys())

    with torch.no_grad():
        global_theta_cpu = {
            k: v.cpu().float() if v.dtype.is_floating_point else v.cpu()
            for k, v in global_theta.items()
        }

        U_accum: dict[str, torch.Tensor] = {}
        avg_task_norm = 0.0

        for t_idx, client_name in enumerate(client_order, start=1):
            raw_c_dict = client_models_dict[client_name]
            c_dict = {
                k: v.cpu().float() if v.dtype.is_floating_point else v.cpu()
                for k, v in raw_c_dict.items()
            }

            delta_k: dict[str, torch.Tensor] = {}
            current_norm_sq = 0.0

            for key, param in c_dict.items():
                if key in global_theta_cpu and param.dtype.is_floating_point:
                    diff = param - global_theta_cpu[key]
                    delta_k[key] = diff
                    current_norm_sq += torch.sum(diff ** 2).item()
                elif key in global_theta_cpu:
                    delta_k[key] = param

            task_norm = math.sqrt(current_norm_sq)
            avg_task_norm = ((t_idx - 1) * avg_task_norm + task_norm) / t_idx

            if t_idx == 1:
                U_accum = delta_k
            else:
                for key in delta_k.keys():
                    diff = delta_k[key]
                    prev_accum = U_accum[key]

                    if not diff.dtype.is_floating_point:
                        U_accum[key] = torch.maximum(prev_accum, diff) if prev_accum.shape == diff.shape else diff
                        continue

                    is_head = ("out.conv" in key) or ("head" in key)
                    if (
                        not is_head
                        and diff.dim() >= 2
                        and min(diff.shape[0], diff.numel() // diff.shape[0]) >= 4
                    ):
                        diff_proj = opcm_project_matrix(diff, prev_accum, alpha=alpha)
                    else:
                        diff_proj = diff

                    U_accum[key] = prev_accum + diff_proj

        accum_norm_sq = sum(
            torch.sum(v ** 2).item()
            for v in U_accum.values()
            if v.dtype.is_floating_point
        )
        accum_norm = math.sqrt(accum_norm_sq)
        lambda_T = accum_norm / (avg_task_norm + 1e-8) if accum_norm > 1e-12 else 1.0

        new_global_theta: dict[str, torch.Tensor] = {}
        for key, p_base in global_theta.items():
            if key in U_accum:
                if p_base.dtype.is_floating_point:
                    new_global_theta[key] = (
                        p_base.cpu().float() + (U_accum[key] / lambda_T)
                    ).to(p_base.dtype)
                else:
                    new_global_theta[key] = U_accum[key].to(p_base.dtype)
            else:
                new_global_theta[key] = copy.deepcopy(p_base).cpu()

        return new_global_theta, accum_norm, lambda_T


def _compute_credit_weights(order: Sequence[str], credit_scores: dict[str, float] | None) -> list[float]:
    """Computes strictly positive normalized client weights based on reputation credit scores."""
    if credit_scores:
        raw_w = [max(1.0, float(credit_scores.get(cid, 100.0))) for cid in order]
    else:
        raw_w = [1.0 for _ in order]
    total_w = sum(raw_w)
    return [w / total_w for w in raw_w]


def _ties_merge_tensor_list(
    deltas: list[torch.Tensor],
    weights: list[float],
    top_k: float,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
    """
    Runs magnitude-trimmed sign-consensus merging on a list of same-shaped tensors.
    Returns `(merged, trimmed_list, agree_mask_list, elected_sign)`.
    """
    per_client_trimmed: list[torch.Tensor] = []
    for d_i in deltas:
        flat = d_i.abs().reshape(-1)
        k_keep = max(1, int(flat.numel() * top_k))
        if top_k < 1.0 and k_keep < flat.numel():
            threshold = torch.topk(flat, k_keep, largest=True).values.min()
            t_i = torch.where(d_i.abs() >= threshold, d_i, torch.zeros_like(d_i))
        else:
            t_i = d_i
        per_client_trimmed.append(t_i)

    stacked = torch.stack(per_client_trimmed, dim=0)
    w_tensor = torch.tensor(weights, dtype=torch.float32).view(-1, *([1] * per_client_trimmed[0].dim()))
    elected_sign = torch.sign((stacked * w_tensor).sum(dim=0)).to(torch.float32)
    agree_mask = ((torch.sign(stacked) == elected_sign.unsqueeze(0)) & (stacked != 0)).to(torch.float32)
    valid_w = w_tensor * agree_mask
    denom = valid_w.sum(dim=0).clamp(min=1e-8)
    merged = torch.where(
        elected_sign != 0,
        (stacked * valid_w).sum(dim=0) / denom,
        torch.zeros_like(elected_sign),
    )
    agree_list = [agree_mask[idx] for idx in range(len(deltas))]
    return merged, per_client_trimmed, agree_list, elected_sign


def _apply_mscr_stem_gating(
    deltas_ordered: list[torch.Tensor],
    weights: list[float],
    masks_ordered: list[list[float]],
    top_k: float = 0.25,
) -> torch.Tensor:
    """
    Modality-Aware 8-Channel Stem Gating (Fed-MSCR, aligned with kaboom-ieee):
    For `stem.weight` `[out_ch, 8, 3, 3]` and each MRI modality `m in {0, 1, 2, 3}`,
    merges image channel `m` and paired binary availability channel `m + 4` strictly
    across active hospitals possessing modality `m` (`mask[m] > 0.5`).
    """
    agg_delta = torch.zeros_like(deltas_ordered[0])
    for m in range(4):
        idx_m = [i for i, cm in enumerate(masks_ordered) if len(cm) > m and cm[m] > 0.5]
        if not idx_m:
            continue
        w_sum = sum(weights[i] for i in idx_m)
        if w_sum <= 0.0:
            continue
        norm_w_m = [weights[i] / w_sum for i in idx_m]
        if len(idx_m) >= 2:
            d_img = [deltas_ordered[i][:, m, :, :] for i in idx_m]
            d_msk = [deltas_ordered[i][:, m + 4, :, :] for i in idx_m]
            m_img, _, _, _ = _ties_merge_tensor_list(d_img, norm_w_m, top_k=top_k)
            m_msk, _, _, _ = _ties_merge_tensor_list(d_msk, norm_w_m, top_k=top_k)
            agg_delta[:, m, :, :] = m_img
            agg_delta[:, m + 4, :, :] = m_msk
        else:
            i0 = idx_m[0]
            agg_delta[:, m, :, :] = deltas_ordered[i0][:, m, :, :]
            agg_delta[:, m + 4, :, :] = deltas_ordered[i0][:, m + 4, :, :]
    return agg_delta


def aggregate_trainable_deltas(
    global_theta: dict[str, torch.Tensor],
    client_deltas: dict[str, dict[str, torch.Tensor]],
    method: str = "opcm",
    client_order: Sequence[str] | None = None,
    credit_scores: dict[str, float] | None = None,
    alpha: float = 0.5,
    top_k: float = 0.25,
    client_masks: dict[str, Sequence[float]] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, torch.Tensor]], list[float], dict[str, Any]]:
    """
    Aggregates client trainable delta dictionaries (`delta_w_i`) onto `global_theta`.

    Supports:
      - `method="opcm"`: Orthogonal SVD projection (`effective_deltas[i] = Proj(delta_i)`)
        with norm-preserving calibration weight `agg_weights[i] = 1 / lambda_T`.
      - `method="fedavg"` / `"fedprox"`: Credit-weighted (or uniform) Federated Averaging where
        `effective_deltas[i] = delta_i` and `sum(agg_weights) == 1.0`.
      - `method="fed_ties"` (`"fed-ties"`, `"ties"`): TIES Merging (Trim top-k% magnitude ->
        weighted sign election -> disjoint sign-consensus renormalization), returning intermediate
        TIES proof tensors in `stats`.
      - `method="fed_mscr"` (`"fed-mscr"`, `"mscr"`): Modality-Aware Stem-Gated Sign-Consensus
        Merging (8-channel stem gating on `stem.weight` + `Fed-TIES` on all body/decoder layers).

    Returns:
        `(new_global_theta, effective_deltas_by_client, agg_weights_ordered, stats)`
    """
    if not client_deltas:
        raise ValueError("client_deltas cannot be empty for aggregation.")

    order = [c for c in (client_order or sorted(client_deltas.keys())) if c in client_deltas]
    if not order:
        order = sorted(client_deltas.keys())

    method = method.lower().strip()
    if method in ("fed-ties", "ties", "fedties"):
        method = "fed_ties"
    elif method in ("fed-mscr", "mscr", "fedmscr"):
        method = "fed_mscr"
    trainable_keys = [
        k for k in sorted(global_theta.keys())
        if is_trainable_param_key(k, global_theta[k]) and k in client_deltas[order[0]]
    ]

    effective_deltas: dict[str, dict[str, torch.Tensor]] = {cid: {} for cid in order}

    with torch.no_grad():
        if method in ("fedavg", "fedprox"):
            agg_weights = _compute_credit_weights(order, credit_scores)

            merged_delta: dict[str, torch.Tensor] = {}
            for k in trainable_keys:
                acc = torch.zeros_like(global_theta[k].detach().cpu().float())
                for w_i, cid in zip(agg_weights, order):
                    d_i = client_deltas[cid][k].detach().cpu().float()
                    effective_deltas[cid][k] = d_i
                    acc = acc + (w_i * d_i)
                merged_delta[k] = acc

            new_global = apply_trainable_delta(global_theta, merged_delta)
            return new_global, effective_deltas, agg_weights, {
                "method": method,
                "client_order": order,
                "lambda_T": 1.0,
            }

        if method in ("fed_ties", "fed_mscr"):
            agg_weights = _compute_credit_weights(order, credit_scores)
            clipped_top_k = min(1.0, max(1e-6, float(top_k)))
            masks_ordered = [
                [float(x) for x in (client_masks.get(cid, [1.0, 1.0, 1.0, 1.0]) if client_masks else [1.0, 1.0, 1.0, 1.0])]
                for cid in order
            ]

            trimmed_deltas: dict[str, dict[str, torch.Tensor]] = {cid: {} for cid in order}
            agree_masks: dict[str, dict[str, torch.Tensor]] = {cid: {} for cid in order}
            elected_signs: dict[str, torch.Tensor] = {}
            merged_delta_ties: dict[str, torch.Tensor] = {}
            stem_gated_applied = False

            for k in trainable_keys:
                raw_list = [client_deltas[cid][k].detach().cpu().float() for cid in order]
                if (
                    method == "fed_mscr"
                    and k == "stem.weight"
                    and raw_list[0].ndim == 4
                    and raw_list[0].shape[1] == 8
                ):
                    merged_k = _apply_mscr_stem_gating(raw_list, agg_weights, masks_ordered, top_k=clipped_top_k)
                    stem_gated_applied = True
                    elected_signs[k] = torch.sign(merged_k).to(torch.float32)
                    merged_delta_ties[k] = merged_k
                    for idx, cid in enumerate(order):
                        trimmed_deltas[cid][k] = raw_list[idx]
                        effective_deltas[cid][k] = raw_list[idx]
                        agree_masks[cid][k] = torch.ones_like(raw_list[idx])
                    continue

                merged_k, per_client_trimmed, agree_list, elected_sign = _ties_merge_tensor_list(
                    raw_list, agg_weights, top_k=clipped_top_k
                )
                elected_signs[k] = elected_sign
                merged_delta_ties[k] = merged_k
                for idx, cid in enumerate(order):
                    trimmed_deltas[cid][k] = per_client_trimmed[idx]
                    effective_deltas[cid][k] = per_client_trimmed[idx]
                    agree_masks[cid][k] = agree_list[idx]

            new_global = apply_trainable_delta(global_theta, merged_delta_ties)
            label = "Fed-MSCR" if method == "fed_mscr" else "Fed-TIES"
            logger.info(
                f"[{label} Aggregator] Merged {len(order)} hospitals with top_k={clipped_top_k:.2f} "
                f"(stem_gated={stem_gated_applied})"
            )
            return new_global, effective_deltas, agg_weights, {
                "method": method,
                "client_order": order,
                "top_k": clipped_top_k,
                "stem_gated": stem_gated_applied,
                "lambda_T": 1.0,
                "trimmed_deltas": trimmed_deltas,
                "agree_masks": agree_masks,
                "elected_signs": elected_signs,
                "merged_delta": merged_delta_ties,
            }

        # Default: OPCM orthogonal subspace merging
        U_accum: dict[str, torch.Tensor] = {}
        task_norms: list[float] = []

        for idx, cid in enumerate(order):
            d_dict = client_deltas[cid]
            norm_sq = sum(float(torch.sum(d_dict[k].detach().cpu().float() ** 2).item()) for k in trainable_keys)
            task_norms.append(math.sqrt(norm_sq))

            if idx == 0:
                for k in trainable_keys:
                    d0 = d_dict[k].detach().cpu().float()
                    effective_deltas[cid][k] = d0
                    U_accum[k] = d0.clone()
            else:
                for k in trainable_keys:
                    diff = d_dict[k].detach().cpu().float()
                    prev = U_accum[k]
                    is_head = ("seg_head" in k) or ("head" in k) or ("out.conv" in k)
                    if (
                        not is_head
                        and diff.dim() >= 2
                        and min(diff.shape[0], diff.numel() // diff.shape[0]) >= 4
                    ):
                        proj = opcm_project_matrix(diff, prev, alpha=alpha)
                    else:
                        proj = diff
                    effective_deltas[cid][k] = proj
                    U_accum[k] = prev + proj

        avg_norm = float(sum(task_norms) / len(task_norms)) if task_norms else 0.0
        accum_norm = math.sqrt(sum(float(torch.sum(v ** 2).item()) for v in U_accum.values()))
        if accum_norm > 1e-12 and avg_norm > 1e-12:
            lambda_T = accum_norm / avg_norm
            scale = 1.0 / lambda_T
        else:
            lambda_T = 1.0
            scale = 1.0 / len(order)

        agg_weights = [float(scale) for _ in order]
        merged_delta = {k: U_accum[k] * float(scale) for k in trainable_keys}
        new_global = apply_trainable_delta(global_theta, merged_delta)

        logger.info(
            f"[OPCM Delta Aggregator] Merged {len(order)} hospitals -> "
            f"||U_accum||={accum_norm:.4f}, avg_norm={avg_norm:.4f}, lambda_T={lambda_T:.4f}"
        )
        return new_global, effective_deltas, agg_weights, {
            "method": "opcm",
            "client_order": order,
            "accum_norm": accum_norm,
            "avg_norm": avg_norm,
            "lambda_T": lambda_T,
        }
