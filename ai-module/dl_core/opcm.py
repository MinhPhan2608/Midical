#!/usr/bin/env python3
"""
Orthogonal Projection Calibration Merging (OPCM) for Federated Continual Learning.
Based on BrainSegFounder SwinUNETR Federated-OPCM formulation.
"""

import copy
import logging
import math
from typing import Sequence

import torch

logger = logging.getLogger("dl_core.opcm")


def opcm_project_matrix(
    delta_W_new: torch.Tensor,
    delta_W_merged_prev: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """
    Projects delta_W_new onto the orthogonal subspace of delta_W_merged_prev using Truncated SVD.
    Removes directional interference that causes catastrophic forgetting.

    Args:
        delta_W_new: Update tensor of the incoming client (can be 2D, 3D, or 4D).
        delta_W_merged_prev: Accumulated update tensor from prior clients in current round.
        alpha: Energy threshold ratio for principal components (default 0.5).

    Returns:
        Projected delta_W_new tensor with identical shape and dtype.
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
        # Full matrices=False computes economic SVD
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
    Performs Federated-OPCM aggregation over a collection of client updates.

    Args:
        global_theta: Current global model parameters (anchor for round r).
        client_models_dict: Mapping of client identifier to local client state dict.
        client_order: Deterministic order of client aggregation. If None, sorted lexicographically.
        alpha: OPCM SVD energy threshold (default 0.5).

    Returns:
        (new_global_theta, accum_norm, lambda_T)
    """
    if not client_models_dict:
        raise ValueError("Cannot perform OPCM aggregation on empty client_models_dict.")

    if client_order is None:
        client_order = sorted(client_models_dict.keys())
    else:
        # Filter client_order to only include clients that actually submitted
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
                    # Non-floating point buffers (e.g. integer batch counters)
                    delta_k[key] = param

            task_norm = math.sqrt(current_norm_sq)
            avg_task_norm = ((t_idx - 1) * avg_task_norm + task_norm) / t_idx
            logger.info(
                f"[OPCM Aggregator] Client {t_idx}/{len(client_order)} ('{client_name}') "
                f"norm ||Delta_k|| = {task_norm:.4f} | Running target avg_norm = {avg_task_norm:.4f}"
            )

            if t_idx == 1:
                U_accum = delta_k
            else:
                for key in delta_k.keys():
                    diff = delta_k[key]
                    prev_accum = U_accum[key]

                    if not diff.dtype.is_floating_point:
                        # For non-floating point buffers, keep max or latest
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
        lambda_T = accum_norm / (avg_task_norm + 1e-8)

        logger.info(
            f"[OPCM Aggregator] Merged {len(client_order)} clients -> "
            f"||U_accum|| = {accum_norm:.4f} | avg_norm = {avg_task_norm:.4f} | lambda_T = {lambda_T:.4f}"
        )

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
