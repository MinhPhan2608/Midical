#!/usr/bin/env python3
"""Unit tests for 8-channel NIfTI inference, SHA-256 weight verification, and training-pool conversion."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

_AI_MODULE_DIR = Path(__file__).resolve().parent.parent
if str(_AI_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_MODULE_DIR))

from dl_core import (
    build_denseunet_foundation,
    compute_deterministic_weight_hash,
    train_hospital_local_step,
)
from dl_core.inference import (
    GlobalModelCache,
    preprocess_case_for_training,
    run_nifti_inference,
)


class TestInferenceAndTrainingPool(unittest.TestCase):
    def test_missing_modality_nifti_inference_and_sha256_verification(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            work = Path(tmp)
            # Save a compact DenseUNet2DFoundation checkpoint
            torch.manual_seed(42)
            model = build_denseunet_foundation(
                in_channels=8, num_classes=4, features=(8, 16, 32, 64), bottleneck=128
            )
            sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
            ckpt_path = work / "stage2_compact.pt"
            torch.save({"model_state_dict": sd}, ckpt_path)
            true_hash = compute_deterministic_weight_hash(sd)

            # Create synthetic 2-modality NIfTI volumes (FLAIR + T1ce only -> missing T1 & T2)
            affine = np.diag([1.0, 1.0, 2.0, 1.0])
            flair_arr = np.zeros((128, 128, 12), dtype=np.float32)
            flair_arr[24:104, 24:104, 2:10] = 200.0
            flair_arr[50:78, 50:78, 4:8] = 600.0
            t1ce_arr = flair_arr * 0.8

            flair_p = work / "case_flair.nii.gz"
            t1ce_p = work / "case_t1ce.nii.gz"
            nib.save(nib.Nifti1Image(flair_arr, affine), str(flair_p))
            nib.save(nib.Nifti1Image(t1ce_arr, affine), str(t1ce_p))

            cache = GlobalModelCache(
                foundation_ckpt_path=ckpt_path,
                checkpoints_root=work / "checkpoints_out",
                device_pref="cpu",
            )
            out_mask = work / "pred_mask.nii.gz"
            events = []
            metrics = run_nifti_inference(
                model_cache=cache,
                modality_paths={"flair": flair_p, "t1": None, "t1ce": t1ce_p, "t2": None},
                output_mask_path=out_mask,
                round_id=0,
                expected_weight_hash=true_hash,
                batch_size=4,
                progress_cb=events.append,
            )

            self.assertTrue(out_mask.exists())
            self.assertEqual(metrics["modality_mask"], [1.0, 0.0, 1.0, 0.0])
            self.assertEqual(metrics["verified_weight_hash"], true_hash)
            self.assertEqual(metrics["orig_shape_xyz"], [128, 128, 12])
            self.assertEqual(events[-1]["stage"], "completed")

            pred_nii = nib.load(str(out_mask))
            self.assertEqual(pred_nii.shape, (128, 128, 12))

            # Tampered expected hash MUST raise ValueError
            cache_tamper = GlobalModelCache(
                foundation_ckpt_path=ckpt_path,
                checkpoints_root=work / "checkpoints_out",
                device_pref="cpu",
            )
            with self.assertRaises(ValueError):
                cache_tamper.get_model(round_id=0, expected_weight_hash="0" * 64)

            # Preprocess into hospital local training pool (.npz) and run deploy local step
            gt_arr = np.zeros((128, 128, 12), dtype=np.uint8)
            gt_arr[52:74, 52:74, 4:8] = 4  # Legacy BraTS ET=4 -> canonical 1
            gt_p = work / "gt_mask.nii.gz"
            nib.save(nib.Nifti1Image(gt_arr, affine), str(gt_p))

            data_dir = work / "local_dataset"
            prep_res = preprocess_case_for_training(
                modality_paths={"flair": flair_p, "t1ce": t1ce_p},
                gt_mask_path=gt_p,
                output_npz_path=data_dir / "sample_01.npz",
            )
            self.assertEqual(prep_res["slice_count"], 12)
            self.assertEqual(prep_res["tumor_slice_count"], 4)

            local_sd, delta_sd, _ = train_hospital_local_step(
                global_sd=sd,
                hospital_id="hospital_test",
                round_id=1,
                modality_mask=[1.0, 0.0, 1.0, 0.0],
                mode="deploy",
                sim_sleep_seconds=0.0,
                local_steps=1,
                data_dir=data_dir,
                spatial_hw=(64, 64),
            )
            self.assertGreater(len(delta_sd), 0)
            self.assertIn("seg_head.weight", local_sd)


if __name__ == "__main__":
    unittest.main()
