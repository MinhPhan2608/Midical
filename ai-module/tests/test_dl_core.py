#!/usr/bin/env python3
"""
Unit tests for `dl_core` (DenseUNet2DFoundation 8-channel, Frozen BN/ssl_head,
Deterministic Hashing, Fiat-Shamir Subspace Linearity, OPCM/FedAvg, and Pacing).
"""

import sys
import unittest
from pathlib import Path

import torch

_AI_MODULE_DIR = Path(__file__).resolve().parent.parent
if str(_AI_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_MODULE_DIR))

import dl_core


class TestDlCore(unittest.TestCase):

    def test_opcm_projection_removes_interference(self):
        torch.manual_seed(42)
        w_prev = torch.randn(32, 64)
        w_new = torch.randn(32, 64)

        w_proj = dl_core.opcm_project_matrix(w_new, w_prev, alpha=0.5)
        self.assertEqual(w_proj.shape, w_new.shape)
        self.assertGreater(torch.norm(w_proj - w_new).item(), 0.0)

    def test_opcm_project_matrix_3d_and_small_tensors(self):
        torch.manual_seed(42)
        w_prev_conv = torch.randn(16, 16, 3, 3)
        w_new_conv = torch.randn(16, 16, 3, 3)
        proj_conv = dl_core.opcm_project_matrix(w_new_conv, w_prev_conv, alpha=0.5)
        self.assertEqual(proj_conv.shape, w_new_conv.shape)

        bias_prev = torch.randn(2)
        bias_new = torch.randn(2)
        proj_bias = dl_core.opcm_project_matrix(bias_new, bias_prev, alpha=0.5)
        self.assertTrue(torch.equal(proj_bias, bias_new))

    def test_federated_opcm_aggregation(self):
        torch.manual_seed(100)
        global_theta = {
            "conv.weight": torch.randn(16, 16, 3, 3),
            "conv.bias": torch.randn(16),
            "step_count": torch.tensor(10, dtype=torch.int64),
        }
        client_models = {}
        for c_name in ["client_brats2020", "client_brats2021", "client_brats2022"]:
            client_models[c_name] = {
                "conv.weight": global_theta["conv.weight"] + torch.randn(16, 16, 3, 3) * 0.1,
                "conv.bias": global_theta["conv.bias"] + torch.randn(16) * 0.1,
                "step_count": torch.tensor(11, dtype=torch.int64),
            }

        new_theta, accum_norm, lambda_T = dl_core.federated_opcm_aggregate(
            global_theta=global_theta,
            client_models_dict=client_models,
            client_order=["client_brats2020", "client_brats2021", "client_brats2022"],
            alpha=0.5,
        )
        self.assertIn("conv.weight", new_theta)
        self.assertGreater(accum_norm, 0.0)
        self.assertGreater(lambda_T, 0.0)
        self.assertEqual(new_theta["step_count"].item(), 11)

    def test_denseunet_foundation_frozen_bn_and_ssl_head(self):
        torch.manual_seed(7)
        model = dl_core.build_denseunet_foundation(
            in_channels=8,
            num_classes=4,
            features=(8, 16, 32, 64),
            bottleneck=128,
            freeze_bn_stats=True,
        )
        # Seed non-trivial running_mean/running_var to ensure they stay frozen during local training
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-1.0, 1.0)
                m.running_var.uniform_(0.5, 2.0)

        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        local_sd, delta_sd, _ = dl_core.train_hospital_local_step(
            global_sd=init_sd,
            hospital_id="hospital_partial_mri",
            round_id=1,
            modality_mask=[0.0, 1.0, 1.0, 0.0],
            mode="simulate",
            sim_sleep_seconds=0.0,
            local_steps=2,
            spatial_hw=(32, 32),
        )

        # 1. ssl_head and running_* must NEVER appear in delta_sd and must remain bit-identical
        for k in init_sd:
            if "running_" in k or k.startswith("ssl_head."):
                self.assertNotIn(k, delta_sd)
                self.assertTrue(torch.equal(init_sd[k], local_sd[k]), f"Frozen tensor {k} changed!")

        # 2. Trainable segmentation weights updated and reconstruct local_sd cleanly
        self.assertGreater(len(delta_sd), 0)
        reconstructed = dl_core.apply_trainable_delta(init_sd, delta_sd)
        self.assertEqual(
            dl_core.compute_deterministic_weight_hash(reconstructed),
            dl_core.compute_deterministic_weight_hash(local_sd),
        )

    def test_fiat_shamir_projection_commutes_with_opcm_and_fedavg(self):
        torch.manual_seed(99)
        model = dl_core.build_denseunet_foundation(
            in_channels=8, num_classes=4, features=(8, 16, 32, 64), bottleneck=128
        )
        base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        deltas = {}
        for hid in ["h1", "h2", "h3"]:
            _, d_sd, _ = dl_core.train_hospital_local_step(
                global_sd=base_sd,
                hospital_id=hid,
                round_id=1,
                sim_sleep_seconds=0.0,
                local_steps=1,
                spatial_hw=(32, 32),
            )
            deltas[hid] = d_sd

        seed_str = "BLOCK0_HASH:1"
        w_prev_proj = dl_core.extract_fiat_shamir_projection(base_sd, seed_str, proj_dim=32)

        for method in ("opcm", "fedavg"):
            new_sd, eff_deltas, agg_w, _ = dl_core.aggregate_trainable_deltas(
                global_theta=base_sd,
                client_deltas=deltas,
                method=method,
                client_order=["h1", "h2", "h3"],
            )
            w_next_proj = dl_core.extract_fiat_shamir_projection(new_sd, seed_str, proj_dim=32)
            eff_mat = torch.cat(
                [dl_core.extract_fiat_shamir_projection(eff_deltas[c], seed_str, proj_dim=32) for c in ["h1", "h2", "h3"]],
                dim=0,
            )
            w_vec = torch.tensor(agg_w, dtype=torch.float32).unsqueeze(0)
            expected_next_proj = w_prev_proj + (w_vec @ eff_mat)
            max_err = torch.max(torch.abs(w_next_proj - expected_next_proj)).item()
            self.assertLess(max_err, 1e-5, f"Projection linearity failed for {method}: err={max_err}")

    def test_percentile_deadline_and_ema_smoothing(self):
        t_target, t_deadline = dl_core.calculate_percentile_deadline([10.0, 15.0, 100.0], 0.75, 0.20)
        self.assertGreater(t_target, 10.0)
        self.assertAlmostEqual(t_deadline, t_target * 1.20, places=4)
        self.assertAlmostEqual(dl_core.update_ema_latency(10.0, 20.0, gamma=0.75), 12.5, places=5)

    def test_fedprox_local_step_and_aggregation(self):
        torch.manual_seed(11)
        model = dl_core.build_denseunet_foundation(
            in_channels=8, num_classes=4, features=(8, 16, 32, 64), bottleneck=128
        )
        base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        _, delta_avg, _ = dl_core.train_hospital_local_step(
            global_sd=base_sd,
            hospital_id="h_prox",
            round_id=1,
            sim_sleep_seconds=0.0,
            local_steps=3,
            lr=1e-2,
            max_delta_l2=100.0,
            fedprox_mu=0.0,
            spatial_hw=(32, 32),
        )
        _, delta_prox, _ = dl_core.train_hospital_local_step(
            global_sd=base_sd,
            hospital_id="h_prox",
            round_id=1,
            sim_sleep_seconds=0.0,
            local_steps=3,
            lr=1e-2,
            max_delta_l2=100.0,
            fedprox_mu=10.0,
            spatial_hw=(32, 32),
        )
        l2_avg = sum(float(torch.sum(v ** 2).item()) for v in delta_avg.values()) ** 0.5
        l2_prox = sum(float(torch.sum(v ** 2).item()) for v in delta_prox.values()) ** 0.5
        self.assertGreater(l2_avg, 0.0)
        self.assertLess(l2_prox, l2_avg)

        # Server aggregation for fedprox matches credit-weighted fedavg + Fiat-Shamir linearity
        deltas = {"h1": delta_avg, "h2": delta_prox}
        credits = {"h1": 100.0, "h2": 300.0}
        sd_prox, _, w_prox, st_prox = dl_core.aggregate_trainable_deltas(
            global_theta=base_sd,
            client_deltas=deltas,
            method="fedprox",
            client_order=["h1", "h2"],
            credit_scores=credits,
        )
        sd_avg, _, w_avg, _ = dl_core.aggregate_trainable_deltas(
            global_theta=base_sd,
            client_deltas=deltas,
            method="fedavg",
            client_order=["h1", "h2"],
            credit_scores=credits,
        )
        self.assertEqual(st_prox["method"], "fedprox")
        self.assertEqual(w_prox, w_avg)
        self.assertEqual(
            dl_core.compute_deterministic_weight_hash(sd_prox),
            dl_core.compute_deterministic_weight_hash(sd_avg),
        )

    def test_fed_ties_matches_reference_and_fiat_shamir_projection(self):
        torch.manual_seed(123)
        base_sd = {
            "enc.weight": torch.randn(16, 16),
            "seg_head.bias": torch.randn(16),
            "running_mean": torch.zeros(16),
        }
        client_deltas = {
            f"h{i}": {
                "enc.weight": torch.randn(16, 16) * 0.2,
                "seg_head.bias": torch.randn(16) * 0.2,
            }
            for i in range(3)
        }
        order = ["h0", "h1", "h2"]
        credits = {"h0": 120.0, "h1": 100.0, "h2": 80.0}
        new_sd, _, agg_w, stats = dl_core.aggregate_trainable_deltas(
            global_theta=base_sd,
            client_deltas=client_deltas,
            method="fed_ties",
            client_order=order,
            credit_scores=credits,
            top_k=0.25,
        )

        # Reference aggregate_ties_merging formula from Benchmark notebook
        w_vals = [credits[c] for c in order]
        w_norm = [w / sum(w_vals) for w in w_vals]
        for a, b in zip(agg_w, w_norm):
            self.assertAlmostEqual(a, b, places=6)

        for k in ("enc.weight", "seg_head.bias"):
            trimmed = []
            for c in order:
                t = client_deltas[c][k].clone()
                flat = t.abs().reshape(-1)
                k_keep = max(1, int(flat.numel() * 0.25))
                thresh = torch.topk(flat, k_keep, largest=True).values.min()
                trimmed.append(torch.where(t.abs() >= thresh, t, torch.zeros_like(t)))
            stacked = torch.stack(trimmed, dim=0)
            wt = torch.tensor(w_norm).view(-1, *([1] * trimmed[0].dim()))
            e_sign = torch.sign((stacked * wt).sum(dim=0))
            a_mask = (torch.sign(stacked) == e_sign.unsqueeze(0)) & (stacked != 0)
            vw = wt * a_mask.float()
            ref_delta = torch.where(
                e_sign != 0, (stacked * vw).sum(dim=0) / vw.sum(dim=0).clamp(min=1e-8), torch.zeros_like(e_sign)
            )
            max_err = torch.max(torch.abs((new_sd[k] - base_sd[k]) - ref_delta)).item()
            self.assertLess(max_err, 1e-6, f"Fed-TIES mismatch on {k}: {max_err}")

        # Verify coordinate-wise Fiat-Shamir commutativity for Fed-TIES ZKP tensors
        seed_str = "TIES_SEED:1"
        w_prev_p = dl_core.extract_fiat_shamir_projection(base_sd, seed_str, proj_dim=32)
        w_next_p = dl_core.extract_fiat_shamir_projection(new_sd, seed_str, proj_dim=32)
        trim_p = torch.cat(
            [dl_core.extract_fiat_shamir_projection(stats["trimmed_deltas"][c], seed_str, proj_dim=32) for c in order],
            dim=0,
        )
        agree_p = torch.cat(
            [dl_core.extract_fiat_shamir_projection(stats["agree_masks"][c], seed_str, proj_dim=32) for c in order],
            dim=0,
        )
        sign_p = dl_core.extract_fiat_shamir_projection(stats["elected_signs"], seed_str, proj_dim=32)
        dties_p = dl_core.extract_fiat_shamir_projection(stats["merged_delta"], seed_str, proj_dim=32)
        self.assertLess(torch.max(torch.abs((w_prev_p + dties_p) - w_next_p)).item(), 1e-6)
        wt_p = torch.tensor(agg_w, dtype=torch.float32).view(-1, 1) * agree_p
        numer_p = (wt_p * trim_p).sum(dim=0, keepdim=True)
        denom_p = wt_p.sum(dim=0, keepdim=True)
        self.assertLess(torch.max(torch.abs(denom_p * dties_p - numer_p)).item(), 1e-6)
        self.assertLess(torch.max(torch.abs((1.0 - sign_p.abs()) * dties_p)).item(), 1e-6)

    def test_fed_mscr_stem_gating_and_body_ties_commutativity(self):
        torch.manual_seed(2026)
        base_sd = {
            "stem.weight": torch.zeros(4, 8, 3, 3),
            "enc.weight": torch.randn(8, 8, 3, 3),
            "seg_head.bias": torch.randn(4),
        }
        # Only h1 has FLAIR (m=0); h2 and h3 have missing FLAIR with huge spurious weight-decay drift on ch 0 & 4
        client_masks = {
            "h1": [1.0, 1.0, 1.0, 1.0],
            "h2": [0.0, 1.0, 1.0, 0.0],
            "h3": [0.0, 0.0, 1.0, 1.0],
        }
        client_deltas = {
            "h1": {
                "stem.weight": torch.ones(4, 8, 3, 3) * 0.5,
                "enc.weight": torch.randn(8, 8, 3, 3) * 0.1,
                "seg_head.bias": torch.randn(4) * 0.1,
            },
            "h2": {
                "stem.weight": torch.ones(4, 8, 3, 3) * (-10.0),
                "enc.weight": torch.randn(8, 8, 3, 3) * 0.1,
                "seg_head.bias": torch.randn(4) * 0.1,
            },
            "h3": {
                "stem.weight": torch.ones(4, 8, 3, 3) * (-10.0),
                "enc.weight": torch.randn(8, 8, 3, 3) * 0.1,
                "seg_head.bias": torch.randn(4) * 0.1,
            },
        }
        order = ["h1", "h2", "h3"]
        new_sd, _, agg_w, stats = dl_core.aggregate_trainable_deltas(
            global_theta=base_sd,
            client_deltas=client_deltas,
            method="fed_mscr",
            client_order=order,
            credit_scores={"h1": 100.0, "h2": 100.0, "h3": 100.0},
            top_k=0.25,
            client_masks=client_masks,
        )
        self.assertTrue(stats["stem_gated"])
        # Modality 0 (ch 0 & ch 4) MUST come strictly from h1 (+0.5), completely ignoring h2/h3 (-10.0)!
        self.assertTrue(torch.allclose(new_sd["stem.weight"][:, 0], torch.full((4, 3, 3), 0.5), atol=1e-6))
        self.assertTrue(torch.allclose(new_sd["stem.weight"][:, 4], torch.full((4, 3, 3), 0.5), atol=1e-6))

        # Body projection with exclude_prefixes=("stem.",) MUST commute with TIES ZKP equations
        seed_str = "MSCR_SEED:1"
        excl = ("stem.",)
        w_prev_p = dl_core.extract_fiat_shamir_projection(base_sd, seed_str, proj_dim=16, exclude_prefixes=excl)
        w_next_p = dl_core.extract_fiat_shamir_projection(new_sd, seed_str, proj_dim=16, exclude_prefixes=excl)
        dties_p = dl_core.extract_fiat_shamir_projection(stats["merged_delta"], seed_str, proj_dim=16, exclude_prefixes=excl)
        self.assertLess(torch.max(torch.abs((w_prev_p + dties_p) - w_next_p)).item(), 1e-6)


if __name__ == "__main__":
    unittest.main()
