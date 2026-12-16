#!/usr/bin/env python3
"""
PyTorch -> ONNX -> Halo2 (EZKL) Arithmetic Verification Circuits for Swarm Learning:
1. `ClientUpdateVerifyCircuit`:
   - Keeps `delta_w_proj` and `w_local_proj` as 100% PRIVATE witnesses!
   - Outputs `[w_global_proj (D), recon_sq_err (1), delta_l2_sq (1)]` as PUBLIC Halo2 instances,
     enabling the Verifier to cryptographically verify:
       (a) The update originated from the exact Round R-1 global model (`w_global_proj`),
       (b) `w_local - w_global == delta_w` (`recon_sq_err ~ 0`),
       (c) Anti-poisoning L2 bound `||delta_w_proj||_2^2 <= tau_sq`!

2. `LeaderAggregationVerifyCircuit`:
   - Keeps `client_deltas_proj [max_clients, D]` as a PRIVATE witness!
   - Outputs `[w_prev_proj (D), w_next_proj (D), client_norms_sq (max_clients)]` as PUBLIC Halo2 instances,
     enabling every Replica to cryptographically verify that `w_next_proj = w_prev_proj + agg_weights @ client_deltas_proj`
     was honestly computed over bounded client updates without exposing individual hospital gradients!
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ClientUpdateVerifyCircuit(nn.Module):
    """
    Inputs (all private witness in Halo2; public commitment verified via public outputs):
      - `w_global_proj`: `[1, proj_dim]`
      - `delta_w_proj`:  `[1, proj_dim]`
      - `w_local_proj`:  `[1, proj_dim]`

    Public Output `[1, proj_dim + 2]`:
      - `[0, :proj_dim]`     -> `w_global_proj` (verified against true round global projection)
      - `[0, proj_dim]`      -> `sum((w_local_proj - w_global_proj - delta_w_proj)^2)` (must be ~ 0)
      - `[0, proj_dim + 1]`  -> `sum(delta_w_proj^2)` (must be `<= tau_sq`)
    """

    def __init__(self, proj_dim: int = 64):
        super().__init__()
        self.proj_dim = int(proj_dim)

    def forward(
        self,
        w_global_proj: torch.Tensor,
        delta_w_proj: torch.Tensor,
        w_local_proj: torch.Tensor,
    ) -> torch.Tensor:
        diff = w_local_proj - w_global_proj - delta_w_proj
        recon_sq_err = torch.sum(diff * diff, dim=1, keepdim=True)
        delta_l2_sq = torch.sum(delta_w_proj * delta_w_proj, dim=1, keepdim=True)
        return torch.cat([w_global_proj, recon_sq_err, delta_l2_sq], dim=1)


class LeaderAggregationVerifyCircuit(nn.Module):
    """
    Compiled once for `max_clients = N` (unused client slots padded with zeros).
    Inputs (all private witness in Halo2):
      - `w_prev_proj`:        `[1, proj_dim]`
      - `client_deltas_proj`: `[max_clients, proj_dim]`
      - `agg_weights`:        `[1, max_clients]`

    Public Output `[1, 2 * proj_dim + max_clients]`:
      - `[0, :proj_dim]`                  -> `w_prev_proj`
      - `[0, proj_dim : 2*proj_dim]`      -> `w_next_proj = w_prev_proj + agg_weights @ client_deltas_proj`
      - `[0, 2*proj_dim :]`               -> per-slot `sum(client_deltas_proj^2, dim=1)`
    """

    def __init__(self, max_clients: int = 4, proj_dim: int = 64):
        super().__init__()
        self.max_clients = int(max_clients)
        self.proj_dim = int(proj_dim)

    def forward(
        self,
        w_prev_proj: torch.Tensor,
        client_deltas_proj: torch.Tensor,
        agg_weights: torch.Tensor,
    ) -> torch.Tensor:
        delta_global = torch.matmul(agg_weights, client_deltas_proj)  # [1, proj_dim]
        w_next_proj = w_prev_proj + delta_global
        per_client_l2_sq = torch.sum(client_deltas_proj * client_deltas_proj, dim=1).unsqueeze(0)
        return torch.cat([w_prev_proj, w_next_proj, per_client_l2_sq], dim=1)


def _circuit_abs(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x) + torch.relu(-x)


class LeaderTIESVerifyCircuit(nn.Module):
    """
    Non-Linear Zero-Knowledge Circuit proving exact Fed-TIES Merging execution:
      1. Magnitude subset trimming validity: trim_{i,j} in {0, raw_{i,j}} and ||raw_i||_2^2 <= tau_sq.
      2. Binary disjoint agreement mask: agree_{i,j} in {0, 1}.
      3. Ternary sign election: gamma_j in {-1, 0, +1} aligned with sum_i(w_i * trim_{i,j}),
         and weighted_sum_j == 0 whenever gamma_j == 0.
      4. Disjoint sign-consensus mask completeness & soundness:
           - No omission of agreeing entries: (1 - agree_{i,j}) * relu(gamma_j * trim_{i,j}) == 0
           - No inclusion of opposing entries: agree_{i,j} * relu(-(gamma_j * trim_{i,j})) == 0
           - No inclusion when gamma_j == 0: agree_{i,j} * (1 - |gamma_j|) == 0
      5. Division-free disjoint coordinate-wise renormalization:
           denom_j = sum_i(w_i * agree_{i,j})
           denom_j * delta_ties_j == sum_i(w_i * agree_{i,j} * trim_{i,j})
           and (1 - |gamma_j|) * delta_ties_j == 0
    """

    NUM_CHECKS = 10

    def __init__(self, max_clients: int = 4, proj_dim: int = 64):
        super().__init__()
        self.max_clients = int(max_clients)
        self.proj_dim = int(proj_dim)

    def forward(
        self,
        w_prev_proj: torch.Tensor,          # [1, proj_dim]
        raw_deltas_proj: torch.Tensor,      # [max_clients, proj_dim]
        trimmed_deltas_proj: torch.Tensor,  # [max_clients, proj_dim]
        agree_mask: torch.Tensor,           # [max_clients, proj_dim]
        elected_sign: torch.Tensor,         # [1, proj_dim]
        client_weights: torch.Tensor,       # [1, max_clients]
        delta_ties_proj: torch.Tensor,      # [1, proj_dim]
    ) -> torch.Tensor:
        per_client_l2_sq = torch.sum(raw_deltas_proj * raw_deltas_proj, dim=1).unsqueeze(0)

        c_trim = _circuit_abs(trimmed_deltas_proj * (raw_deltas_proj - trimmed_deltas_proj)).sum(dim=(0, 1)).view(1, 1)
        c_agree_bin = _circuit_abs(agree_mask * (1.0 - agree_mask)).sum(dim=(0, 1)).view(1, 1)
        abs_gamma = _circuit_abs(elected_sign)
        c_sign_tern = _circuit_abs(abs_gamma * (1.0 - abs_gamma)).sum(dim=1, keepdim=True)

        weighted_sum = torch.matmul(client_weights, trimmed_deltas_proj)  # [1, proj_dim]
        c_sign_dir = torch.relu(-(elected_sign * weighted_sum)).sum(dim=1, keepdim=True)
        c_sign_zero = _circuit_abs((1.0 - abs_gamma) * weighted_sum).sum(dim=1, keepdim=True)

        signed_align = elected_sign * trimmed_deltas_proj  # [max_clients, proj_dim]
        c_agree_omit = ((1.0 - agree_mask) * torch.relu(signed_align)).sum(dim=(0, 1)).view(1, 1)
        c_agree_oppose = (agree_mask * torch.relu(-signed_align)).sum(dim=(0, 1)).view(1, 1)
        c_agree_zero_g = _circuit_abs(agree_mask * (1.0 - abs_gamma)).sum(dim=(0, 1)).view(1, 1)

        valid_w = client_weights.transpose(0, 1) * agree_mask  # [max_clients, proj_dim]
        denom = valid_w.sum(dim=0, keepdim=True)               # [1, proj_dim]
        numer = (valid_w * trimmed_deltas_proj).sum(dim=0, keepdim=True)
        c_ties_eq = _circuit_abs(denom * delta_ties_proj - numer).sum(dim=1, keepdim=True)
        c_ties_zero = _circuit_abs((1.0 - abs_gamma) * delta_ties_proj).sum(dim=1, keepdim=True)

        w_next_proj = w_prev_proj + delta_ties_proj
        checks = torch.cat(
            [
                c_trim,
                c_agree_bin,
                c_sign_tern,
                c_sign_dir,
                c_sign_zero,
                c_agree_omit,
                c_agree_oppose,
                c_agree_zero_g,
                c_ties_eq,
                c_ties_zero,
            ],
            dim=1,
        )

        return torch.cat([w_prev_proj, w_next_proj, per_client_l2_sq, client_weights, checks], dim=1)
