#!/usr/bin/env python3
"""
8-Channel Modality-Conditioned DenseUNet2D Inference & Training-Pool Preprocessing Engine.

Aligned 1-to-1 with the `kaboom-ieee` paper protocol:
  - Canonical RAS orientation (`nib.as_closest_canonical`)
  - 1 to 4 MRI sequences in order `[FLAIR, T1, T1ce, T2]` (absent modalities auto-masked to 0)
  - Negative-background correction + foreground p95 normalization clipped to `[0, 5]`
  - Full-FOV 240x240 slice-wise inference with 4 binary spatial availability channels
  - 3D Largest Connected Component (LCC) postprocessing (`second_lcc_min=100`, `et_min=40`)
  - Deterministic SHA-256 weight verification against committed Swarm ledger hash
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

_AI_MODULE_DIR = Path(__file__).resolve().parent.parent
_NETWORK_DIR = _AI_MODULE_DIR / "network"
_PROTOS_DIR = _NETWORK_DIR / "protos"
for _p in [str(_AI_MODULE_DIR), str(_NETWORK_DIR), str(_PROTOS_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dl_core.denseunet_foundation import (
    DenseUNet2DFoundation,
    build_denseunet_foundation,
    compute_deterministic_weight_hash,
    deserialize_tensor_dict,
    load_foundation_checkpoint,
)

logger = logging.getLogger("dl_core.inference")

MODALITY_ORDER = ("flair", "t1", "t1ce", "t2")
CLASS_LABELS = {0: "BG", 1: "ET", 2: "NCR_NET", 3: "ED"}


def select_inference_device(preferred: str = "auto") -> torch.device:
    pref = (preferred or "auto").lower().strip()
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fix_negative_background_volume(vol_xyz: np.ndarray, bg_thresh: float = -0.5) -> np.ndarray:
    v = np.asarray(vol_xyz, dtype=np.float32)
    med = float(np.median(v))
    if med < bg_thresh:
        bg_val = float(np.percentile(v, 10))
        tol = max(1e-3, abs(bg_val) * 1e-3)
        fg = v > (bg_val + tol)
        out = np.zeros_like(v, dtype=np.float32)
        if np.any(fg):
            out[fg] = np.clip(v[fg] - bg_val, 0.0, None)
        return out
    return np.clip(v, 0.0, None)


def p95_normalize_volume(vol_xyz: np.ndarray, clip_max: float = 5.0) -> np.ndarray:
    v = fix_negative_background_volume(vol_xyz)
    fg = v > 0.0
    if not np.any(fg):
        return np.zeros_like(v, dtype=np.float32)
    p95 = float(np.percentile(v[fg], 95))
    if p95 <= 1e-6:
        return np.zeros_like(v, dtype=np.float32)
    out = np.zeros_like(v, dtype=np.float32)
    out[fg] = np.clip(v[fg] / p95, 0.0, clip_max)
    return out


def canonicalize_seg_labels(seg_xyz: np.ndarray, seg_format: str = "auto") -> np.ndarray:
    """Maps BraTS or canonical {0,1,2,3} / {0,1,2,4} labels to canonical {0:BG, 1:ET, 2:NC, 3:ED}."""
    raw = np.rint(seg_xyz).astype(np.int32)
    out = np.zeros_like(raw, dtype=np.uint8)
    uniq = set(int(u) for u in np.unique(raw))
    if seg_format == "canonical" or (seg_format == "auto" and 4 not in uniq and uniq.issubset({0, 1, 2, 3})):
        out = np.clip(raw, 0, 3).astype(np.uint8)
        return out
    # BraTS legacy (4=ET, 1=NCR/NET, 2=ED) or BraTS 2023/2024 (3/4=ET, 1=NC, 2=ED)
    out[(raw == 3) | (raw == 4)] = 1
    out[raw == 1] = 2
    out[raw == 2] = 3
    return out


def postprocess_3d_volume(
    pred_zhw: np.ndarray,
    second_lcc_min_voxels: int = 100,
    et_min_voxels: int = 40,
) -> np.ndarray:
    out = pred_zhw.copy()
    tumor = out > 0
    if not np.any(tumor):
        return out

    coords = np.argwhere(tumor)
    z0, y0, x0 = coords.min(axis=0)
    z1, y1, x1 = coords.max(axis=0) + 1
    sub = out[z0:z1, y0:y1, x0:x1]
    sub_tumor = sub > 0

    labeled, n_comp = ndimage.label(sub_tumor)
    if n_comp > 1:
        sizes = ndimage.sum(sub_tumor, labeled, index=np.arange(1, n_comp + 1))
        order = np.argsort(sizes)[::-1]
        keep_ids = {int(order[0] + 1)}
        for idx in order[1:]:
            if sizes[idx] >= second_lcc_min_voxels:
                keep_ids.add(int(idx + 1))
        keep_mask = np.isin(labeled, list(keep_ids))
        sub[~keep_mask] = 0

    et_mask = sub == 1
    et_cnt = int(et_mask.sum())
    if 0 < et_cnt < et_min_voxels:
        nc_cnt = int((sub == 2).sum())
        sub[et_mask] = 2 if nc_cnt >= et_min_voxels else 3

    out[z0:z1, y0:y1, x0:x1] = sub
    return out


def preprocess_nifti_modalities(
    modality_paths: dict[str, str | Path | None],
    target_hw: tuple[int, int] = (240, 240),
) -> dict[str, Any]:
    """
    Loads 1 to 4 co-registered NIfTI sequences into canonical RAS `[Z, 4, 240, 240]` float32,
    returning normalized slices, binary `modality_mask`, original shape, affine, and voxel zooms.
    """
    available_refs: list[tuple[str, Path]] = []
    for mod in MODALITY_ORDER:
        p = modality_paths.get(mod)
        if p and Path(p).exists():
            available_refs.append((mod, Path(p)))

    if not available_refs:
        raise ValueError("At least one valid NIfTI modality file (flair, t1, t1ce, or t2) is required.")

    ref_mod, ref_path = available_refs[0]
    ref_nii = nib.as_closest_canonical(nib.load(str(ref_path)))
    ref_arr = ref_nii.get_fdata(dtype=np.float32)
    if ref_arr.ndim == 4:
        ref_arr = ref_arr[..., 0]
    if ref_arr.ndim != 3:
        raise ValueError(f"Expected 3D NIfTI volume for {ref_mod}, got shape {ref_arr.shape}")

    orig_x, orig_y, orig_z = ref_arr.shape
    zooms = tuple(float(z) for z in ref_nii.header.get_zooms()[:3])
    affine = ref_nii.affine.copy()

    vols = np.zeros((4, orig_x, orig_y, orig_z), dtype=np.float32)
    modality_mask = [0.0, 0.0, 0.0, 0.0]

    for c_idx, mod in enumerate(MODALITY_ORDER):
        p = modality_paths.get(mod)
        if not p or not Path(p).exists():
            continue
        modality_mask[c_idx] = 1.0
        if mod == ref_mod:
            arr = ref_arr
        else:
            m_nii = nib.as_closest_canonical(nib.load(str(p)))
            arr = m_nii.get_fdata(dtype=np.float32)
            if arr.ndim == 4:
                arr = arr[..., 0]
            if arr.shape != (orig_x, orig_y, orig_z):
                zf = (orig_x / arr.shape[0], orig_y / arr.shape[1], orig_z / arr.shape[2])
                arr = ndimage.zoom(arr, zf, order=1)
        vols[c_idx] = p95_normalize_volume(arr)

    th, tw = target_hw
    if (orig_x, orig_y) != (th, tw):
        zx, zy = th / orig_x, tw / orig_y
        img_zchw = np.zeros((orig_z, 4, th, tw), dtype=np.float32)
        for z in range(orig_z):
            for c_idx in range(4):
                if modality_mask[c_idx] > 0.5:
                    img_zchw[z, c_idx] = ndimage.zoom(vols[c_idx, :, :, z], (zx, zy), order=1)
    else:
        img_zchw = np.transpose(vols, (3, 0, 1, 2)).astype(np.float32)

    return {
        "img_zchw": img_zchw,
        "modality_mask": modality_mask,
        "orig_shape_xyz": (orig_x, orig_y, orig_z),
        "zooms_xyz": zooms,
        "affine": affine,
        "ref_modality": ref_mod,
    }


def _build_model_from_state_dict(sd: dict[str, torch.Tensor]) -> DenseUNet2DFoundation:
    f1 = int(sd["stem.weight"].shape[0])
    f2 = int(sd["down1.conv.weight"].shape[0])
    f3 = int(sd["down2.conv.weight"].shape[0])
    f4 = int(sd["down3.conv.weight"].shape[0])
    bn_dim = int(sd["bottleneck.conv1.weight"].shape[0])
    in_ch = int(sd["stem.weight"].shape[1])
    n_cls = int(sd["seg_head.weight"].shape[0])
    model = build_denseunet_foundation(
        in_channels=in_ch,
        num_classes=n_cls,
        features=(f1, f2, f3, f4),
        bottleneck=bn_dim,
        freeze_bn_stats=True,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


class GlobalModelCache:
    """
    Thread-safe cache for `DenseUNet2DFoundation` models indexed by `round_id`,
    supporting local checkpoint discovery, gRPC Swarm download fallback, and
    cryptographic SHA-256 verification against the committed ledger hash.
    """

    def __init__(
        self,
        foundation_ckpt_path: str | Path,
        checkpoints_root: str | Path,
        swarm_endpoints: list[str] | None = None,
        device_pref: str = "auto",
    ):
        self.foundation_ckpt_path = Path(foundation_ckpt_path)
        self.checkpoints_root = Path(checkpoints_root)
        self.swarm_endpoints = list(swarm_endpoints or [])
        self.device = select_inference_device(device_pref)

        self._lock = threading.RLock()
        self._loaded_round: int | None = None
        self._loaded_hash: str | None = None
        self._model: DenseUNet2DFoundation | None = None

    @property
    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "device": str(self.device),
                "loaded_round_id": self._loaded_round,
                "loaded_weight_hash": self._loaded_hash,
                "foundation_exists": self.foundation_ckpt_path.exists(),
            }

    def _find_local_round_checkpoint(self, round_id: int) -> Path | None:
        if round_id == 0:
            return self.foundation_ckpt_path if self.foundation_ckpt_path.exists() else None
        filename = f"global_round_{round_id:02d}.pt"
        if not self.checkpoints_root.exists():
            return None
        direct = self.checkpoints_root / filename
        if direct.exists():
            return direct
        for sub in sorted(self.checkpoints_root.iterdir()):
            cand = sub / filename
            if cand.exists():
                return cand
        return None

    def _download_round_from_swarm(self, round_id: int, expected_hash: str | None = None) -> dict[str, torch.Tensor] | None:
        if not self.swarm_endpoints:
            return None
        import grpc
        from protos import GRPC_STREAM_OPTIONS, swarm_fl_pb2, swarm_fl_pb2_grpc

        for ep in self.swarm_endpoints:
            try:
                buf = bytearray()
                with grpc.insecure_channel(ep, options=GRPC_STREAM_OPTIONS) as ch:
                    stub = swarm_fl_pb2_grpc.SwarmNodeServiceStub(ch)
                    stream = stub.DownloadGlobalWeight(
                        swarm_fl_pb2.WeightDownloadRequest(
                            round_id=round_id,
                            requester_id="inference_service",
                            expected_sha256=expected_hash or "",
                        ),
                        timeout=60.0,
                    )
                    for chunk in stream:
                        buf.extend(chunk.data_chunk)
                if buf:
                    return deserialize_tensor_dict(bytes(buf))
            except Exception as exc:
                logger.warning(f"Failed downloading Round {round_id} weight from {ep}: {exc}")
        return None

    def get_model(
        self,
        round_id: int = 0,
        expected_weight_hash: str | None = None,
        override_checkpoint_path: str | Path | None = None,
    ) -> tuple[DenseUNet2DFoundation, str]:
        with self._lock:
            if (
                self._model is not None
                and self._loaded_round == round_id
                and override_checkpoint_path is None
                and (not expected_weight_hash or self._loaded_hash == expected_weight_hash)
            ):
                return self._model, str(self._loaded_hash)

            sd: dict[str, torch.Tensor] | None = None
            if override_checkpoint_path and Path(override_checkpoint_path).exists():
                sd, _ = load_foundation_checkpoint(override_checkpoint_path)
            else:
                ckpt_path = self._find_local_round_checkpoint(round_id)
                if ckpt_path is not None:
                    sd, _ = load_foundation_checkpoint(ckpt_path)
                elif round_id > 0:
                    sd = self._download_round_from_swarm(round_id, expected_weight_hash)

            if sd is None:
                raise FileNotFoundError(
                    f"Global model checkpoint for Round {round_id} not found locally or on Swarm peers."
                )

            actual_hash = compute_deterministic_weight_hash(sd)
            if expected_weight_hash and actual_hash != expected_weight_hash:
                raise ValueError(
                    f"Global model SHA-256 verification failed for Round {round_id}: "
                    f"expected {expected_weight_hash[:16]}..., got {actual_hash[:16]}..."
                )

            model = _build_model_from_state_dict(sd).to(self.device)
            self._model = model
            self._loaded_round = round_id
            self._loaded_hash = actual_hash
            logger.info(
                f"Loaded & verified Global Model R={round_id} on {self.device} (SHA256={actual_hash[:16]}...)"
            )
            return model, actual_hash


def run_nifti_inference(
    model_cache: GlobalModelCache,
    modality_paths: dict[str, str | Path | None],
    output_mask_path: str | Path,
    round_id: int = 0,
    expected_weight_hash: str | None = None,
    override_checkpoint_path: str | Path | None = None,
    batch_size: int = 16,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Runs full 3D slice-by-slice 8-channel inference on 1..4 NIfTI modalities, saves the
    3D LCC postprocessed mask as `.nii.gz`, and returns volumetric & provenance metrics.
    """
    t0 = time.time()

    def _emit(stage: str, pct: int, message: str, extra: dict[str, Any] | None = None) -> None:
        if progress_cb:
            payload = {"stage": stage, "progress": pct, "message": message}
            if extra:
                payload.update(extra)
            progress_cb(payload)

    _emit("loading_model", 5, f"Loading and verifying Global Model Round {round_id}...")
    model, verified_hash = model_cache.get_model(
        round_id=round_id,
        expected_weight_hash=expected_weight_hash,
        override_checkpoint_path=override_checkpoint_path,
    )

    _emit("preprocessing", 15, "Loading canonical RAS NIfTI volumes & p95 normalizing...")
    prep = preprocess_nifti_modalities(modality_paths, target_hw=(240, 240))
    img_zchw: np.ndarray = prep["img_zchw"]
    modality_mask: list[float] = prep["modality_mask"]
    orig_x, orig_y, orig_z = prep["orig_shape_xyz"]
    sx, sy, sz = prep["zooms_xyz"]
    affine = prep["affine"]

    total_slices = img_zchw.shape[0]
    pred_zhw = np.zeros((total_slices, 240, 240), dtype=np.uint8)
    avail_t = torch.tensor(modality_mask, dtype=torch.float32, device=model_cache.device).view(1, 4, 1, 1)

    # Skip pure-empty axial slices for speed
    nonempty_z = [z for z in range(total_slices) if float(img_zchw[z].max()) > 1e-5]
    n_run = max(1, len(nonempty_z))

    _emit("inferring", 25, f"Running 8-channel DenseUNet2D on {len(nonempty_z)}/{total_slices} non-empty slices...")
    with torch.no_grad():
        for start in range(0, len(nonempty_z), max(1, batch_size)):
            batch_idx = nonempty_z[start : start + batch_size]
            x_mri = torch.from_numpy(img_zchw[batch_idx]).to(device=model_cache.device, dtype=torch.float32)
            x_masked = x_mri * avail_t
            m_planes = avail_t.expand(x_mri.shape[0], 4, x_mri.shape[2], x_mri.shape[3])
            x_8ch = torch.cat([x_masked, m_planes], dim=1)
            logits = model(x_8ch)
            preds = torch.argmax(logits, dim=1).detach().cpu().numpy().astype(np.uint8)
            for local_i, z_idx in enumerate(batch_idx):
                pred_zhw[z_idx] = preds[local_i]

            done_cnt = min(len(nonempty_z), start + len(batch_idx))
            pct = 25 + int(60 * (done_cnt / n_run))
            _emit(
                "inferring",
                pct,
                f"Inferred {done_cnt}/{len(nonempty_z)} slices",
                {"slices_done": done_cnt, "slices_total": len(nonempty_z)},
            )

    _emit("postprocessing", 88, "Applying 3D LCC postprocessing & mapping back to NIfTI space...")
    pred_zhw = postprocess_3d_volume(pred_zhw, second_lcc_min_voxels=100, et_min_voxels=40)

    if (orig_x, orig_y) != (240, 240):
        pred_xyz = np.zeros((orig_x, orig_y, orig_z), dtype=np.uint8)
        zx, zy = orig_x / 240.0, orig_y / 240.0
        for z in range(orig_z):
            if pred_zhw[z].any():
                pred_xyz[:, :, z] = ndimage.zoom(pred_zhw[z], (zx, zy), order=0).astype(np.uint8)
    else:
        pred_xyz = np.transpose(pred_zhw, (1, 2, 0)).astype(np.uint8)

    out_path = Path(output_mask_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_nii = nib.Nifti1Image(pred_xyz, affine)
    out_nii.header.set_data_dtype(np.uint8)
    nib.save(out_nii, str(out_path))

    voxel_vol_cm3 = (sx * sy * sz) / 1000.0
    et_vox = int((pred_xyz == 1).sum())
    nc_vox = int((pred_xyz == 2).sum())
    ed_vox = int((pred_xyz == 3).sum())
    tc_vox = et_vox + nc_vox
    wt_vox = et_vox + nc_vox + ed_vox

    tumor_z = np.where((pred_xyz > 0).any(axis=(0, 1)))[0]
    tumor_slice_range = [int(tumor_z[0]), int(tumor_z[-1])] if len(tumor_z) > 0 else []

    elapsed = round(time.time() - t0, 3)
    metrics = {
        "round_id": round_id,
        "verified_weight_hash": verified_hash,
        "device": str(model_cache.device),
        "modality_mask": modality_mask,
        "orig_shape_xyz": [orig_x, orig_y, orig_z],
        "voxel_spacing_mm": [round(sx, 3), round(sy, 3), round(sz, 3)],
        "wt_cm3": round(wt_vox * voxel_vol_cm3, 3),
        "tc_cm3": round(tc_vox * voxel_vol_cm3, 3),
        "et_cm3": round(et_vox * voxel_vol_cm3, 3),
        "ed_cm3": round(ed_vox * voxel_vol_cm3, 3),
        "nc_cm3": round(nc_vox * voxel_vol_cm3, 3),
        "wt_voxels": wt_vox,
        "tc_voxels": tc_vox,
        "et_voxels": et_vox,
        "total_slices": total_slices,
        "tumor_slice_range": tumor_slice_range,
        "elapsed_seconds": elapsed,
        "output_mask_path": str(out_path),
    }
    _emit("completed", 100, "Inference completed and mask saved.", {"metrics": metrics})
    return metrics


def preprocess_case_for_training(
    modality_paths: dict[str, str | Path | None],
    gt_mask_path: str | Path,
    output_npz_path: str | Path,
    seg_format: str = "auto",
) -> dict[str, Any]:
    """
    Converts a case's 1..4 NIfTI scans + ground-truth `.nii.gz` segmentation mask into a
    canonical 240x240 `.npz` file (`image` [Z, 4, 240, 240] float16 + `seg` [Z, 240, 240] uint8)
    inside the hospital node's local training dataset directory.
    """
    prep = preprocess_nifti_modalities(modality_paths, target_hw=(240, 240))
    orig_x, orig_y, orig_z = prep["orig_shape_xyz"]

    gt_nii = nib.as_closest_canonical(nib.load(str(gt_mask_path)))
    gt_arr = gt_nii.get_fdata(dtype=np.float32)
    if gt_arr.ndim == 4:
        gt_arr = gt_arr[..., 0]
    if gt_arr.shape != (orig_x, orig_y, orig_z):
        zf = (orig_x / gt_arr.shape[0], orig_y / gt_arr.shape[1], orig_z / gt_arr.shape[2])
        gt_arr = ndimage.zoom(gt_arr, zf, order=0)

    seg_xyz = canonicalize_seg_labels(gt_arr, seg_format=seg_format)
    if (orig_x, orig_y) != (240, 240):
        zx, zy = 240.0 / orig_x, 240.0 / orig_y
        seg_zhw = np.zeros((orig_z, 240, 240), dtype=np.uint8)
        for z in range(orig_z):
            seg_zhw[z] = ndimage.zoom(seg_xyz[:, :, z], (zx, zy), order=0).astype(np.uint8)
    else:
        seg_zhw = np.transpose(seg_xyz, (2, 0, 1)).astype(np.uint8)

    out_p = Path(output_npz_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        image=prep["img_zchw"].astype(np.float16),
        seg=seg_zhw,
        modality_mask=np.array(prep["modality_mask"], dtype=np.float32),
    )

    tumor_slices = int((seg_zhw > 0).any(axis=(1, 2)).sum())
    return {
        "output_npz_path": str(out_p),
        "slice_count": int(seg_zhw.shape[0]),
        "tumor_slice_count": tumor_slices,
        "modality_mask": prep["modality_mask"],
    }
