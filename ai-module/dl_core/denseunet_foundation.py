#!/usr/bin/env python3
"""
DenseUNet2DFoundation (8-Channel Multi-Modal Brain MRI Segmentation) &
Deterministic Weight/Delta/Projection Utilities for Decentralized Swarm Learning.

Key clinical & cryptographic invariants:
1. 8-channel input: 4 MRI sequences [FLAIR, T1, T1ce, T2] + 4 binary availability masks.
2. Frozen BatchNorm2d population statistics (`freeze_bn_stats=True`) across heterogeneous hospital scanners.
3. Frozen `ssl_head` during federated Stage-2/Swarm updates (`requires_grad=False`, excluded from delta).
4. Cross-platform deterministic SHA-256 hashing over sorted keys using little-endian float32/int64 bytes.
5. Fiat-Shamir deterministic coordinate projection shared across Clients, Leader, and Replicas per round.
"""

from __future__ import annotations

import copy
import hashlib
import io
import logging
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dl_core.denseunet_foundation")


class DenseUnit(nn.Module):
    def __init__(self, in_ch: int, growth_ch: int, dropout: float = 0.20):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, growth_ch, kernel_size=3, padding=1, bias=False)
        self.drop1 = nn.Dropout2d(dropout)

        self.bn2 = nn.BatchNorm2d(in_ch + growth_ch)
        self.conv2 = nn.Conv2d(in_ch + growth_ch, growth_ch, kernel_size=3, padding=1, bias=False)
        self.drop2 = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.drop1(self.conv1(F.relu(self.bn1(x), inplace=True)))
        y2 = self.drop2(self.conv2(F.relu(self.bn2(torch.cat([x, y1], dim=1)), inplace=True)))
        return torch.cat([x, y1, y2], dim=1)


class TransitionDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(F.relu(self.bn(x), inplace=True)))


class DenseUNet2DFoundation(nn.Module):
    """
    44.14M-parameter 2D Dense-UNet Foundation Model (BASE_FEATURES=(48, 96, 192, 384), bottleneck=768).
    When `freeze_bn_stats=True`, all BatchNorm2d layers stay in `.eval()` mode even during `.train()`
    and `ssl_head` parameters remain frozen.
    """

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 4,
        features: tuple[int, int, int, int] = (48, 96, 192, 384),
        bottleneck: int = 768,
        dropout: float = 0.20,
        freeze_bn_stats: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.features = tuple(features)
        self.bottleneck_dim = int(bottleneck)
        self.freeze_bn_stats = bool(freeze_bn_stats)

        f1, f2, f3, f4 = features
        self.stem = nn.Conv2d(in_channels, f1, kernel_size=3, padding=1, bias=False)

        self.enc1 = DenseUnit(f1, f1, dropout)
        c1 = 3 * f1
        self.down1 = TransitionDown(c1, f2)

        self.enc2 = DenseUnit(f2, f2, dropout)
        c2 = 3 * f2
        self.down2 = TransitionDown(c2, f3)

        self.enc3 = DenseUnit(f3, f3, dropout)
        c3 = 3 * f3
        self.down3 = TransitionDown(c3, f4)

        self.enc4 = DenseUnit(f4, f4, dropout)
        c4 = 3 * f4
        self.down4 = TransitionDown(c4, bottleneck)

        self.bottleneck = DenseUnit(bottleneck, bottleneck, dropout)
        cb = 3 * bottleneck

        self.up4 = nn.ConvTranspose2d(cb, f4, kernel_size=2, stride=2)
        dec4_in = f4 + c4
        self.dec4 = DenseUnit(dec4_in, f4, dropout)
        d4 = dec4_in + 2 * f4

        self.up3 = nn.ConvTranspose2d(d4, f3, kernel_size=2, stride=2)
        dec3_in = f3 + c3
        self.dec3 = DenseUnit(dec3_in, f3, dropout)
        d3 = dec3_in + 2 * f3

        self.up2 = nn.ConvTranspose2d(d3, f2, kernel_size=2, stride=2)
        dec2_in = f2 + c2
        self.dec2 = DenseUnit(dec2_in, f2, dropout)
        d2 = dec2_in + 2 * f2

        self.up1 = nn.ConvTranspose2d(d2, f1, kernel_size=2, stride=2)
        dec1_in = f1 + c1
        self.dec1 = DenseUnit(dec1_in, f1, dropout)
        d1 = dec1_in + 2 * f1

        self.ssl_head = nn.Conv2d(d1, 4, kernel_size=1)
        self.seg_head = nn.Conv2d(d1, num_classes, kernel_size=1)

        if self.freeze_bn_stats:
            self._enforce_frozen_invariants()

    def _enforce_frozen_invariants(self) -> None:
        for param in self.ssl_head.parameters():
            param.requires_grad = False
        for m in self.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()

    def train(self, mode: bool = True) -> DenseUNet2DFoundation:
        super().train(mode)
        if self.freeze_bn_stats:
            self._enforce_frozen_invariants()
        return self

    def _upcat(self, up: nn.Module, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        e1 = self.enc1(x)
        x = self.down1(e1)
        e2 = self.enc2(x)
        x = self.down2(e2)
        e3 = self.enc3(x)
        x = self.down3(e3)
        e4 = self.enc4(x)
        x = self.down4(e4)
        x = self.bottleneck(x)
        x = self.dec4(self._upcat(self.up4, x, e4))
        x = self.dec3(self._upcat(self.up3, x, e3))
        x = self.dec2(self._upcat(self.up2, x, e2))
        x = self.dec1(self._upcat(self.up1, x, e1))
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seg_head(self.forward_features(x))


def build_denseunet_foundation(
    in_channels: int = 8,
    num_classes: int = 4,
    features: tuple[int, int, int, int] = (48, 96, 192, 384),
    bottleneck: int = 768,
    dropout: float = 0.20,
    freeze_bn_stats: bool = True,
) -> DenseUNet2DFoundation:
    return DenseUNet2DFoundation(
        in_channels=in_channels,
        num_classes=num_classes,
        features=features,
        bottleneck=bottleneck,
        dropout=dropout,
        freeze_bn_stats=freeze_bn_stats,
    )


def load_foundation_checkpoint(ckpt_path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Loads `stage2_ft_best.pt` and returns `(clean_cpu_state_dict, metadata)`."""
    path = Path(ckpt_path)
    if not path.exists():
        raise FileNotFoundError(f"Foundation checkpoint not found: {path}")

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw_sd = ckpt["model_state_dict"]
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_sd = ckpt["state_dict"]
        meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
        meta = {}
    else:
        raise ValueError(f"Unsupported checkpoint format at {path}")

    clean_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        clean_key = k.replace("module.", "").replace("_orig_mod.", "")
        clean_sd[clean_key] = v.detach().cpu().contiguous()

    logger.info(
        f"Loaded DenseUNet2DFoundation checkpoint '{path.name}' "
        f"({len(clean_sd)} tensors, meta={meta})"
    )
    return clean_sd, meta


def is_trainable_param_key(key: str, tensor: torch.Tensor) -> bool:
    """True iff parameter is updated & transmitted during Swarm FL (excludes ssl_head & BN buffers)."""
    if not tensor.dtype.is_floating_point:
        return False
    if "running_mean" in key or "running_var" in key or "num_batches_tracked" in key:
        return False
    if key.startswith("ssl_head.") or ".ssl_head." in key:
        return False
    return True


def compute_deterministic_weight_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """
    Computes a platform-independent deterministic SHA-256 digest of a tensor dict.
    Sorts keys lexicographically and casts floats to `<f4` (little-endian float32)
    and integers to `<i8` (little-endian int64).
    """
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        hasher.update(key.encode("utf-8"))
        hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
        if tensor.dtype.is_floating_point:
            arr = tensor.to(torch.float32).numpy().astype("<f4", copy=False)
        else:
            arr = tensor.to(torch.int64).numpy().astype("<i8", copy=False)
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def compute_trainable_delta(
    local_sd: dict[str, torch.Tensor],
    global_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Computes `delta = local - global` in float32 strictly over trainable parameters."""
    delta: dict[str, torch.Tensor] = {}
    for k in sorted(global_sd.keys()):
        g_t = global_sd[k]
        if k in local_sd and is_trainable_param_key(k, g_t):
            diff = local_sd[k].detach().cpu().to(torch.float32) - g_t.detach().cpu().to(torch.float32)
            delta[k] = diff.contiguous()
    return delta


def apply_trainable_delta(
    global_sd: dict[str, torch.Tensor],
    delta_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Applies `delta_sd` onto `global_sd`, preserving frozen `ssl_head` and `BatchNorm` buffers."""
    updated: dict[str, torch.Tensor] = {}
    for k, g_t in global_sd.items():
        base = g_t.detach().cpu()
        if k in delta_sd and is_trainable_param_key(k, base):
            res = (base.to(torch.float32) + delta_sd[k].detach().cpu().to(torch.float32)).to(base.dtype)
            updated[k] = res.contiguous()
        else:
            updated[k] = base.clone().contiguous()
    return updated


def serialize_tensor_dict(tensor_dict: dict[str, torch.Tensor]) -> bytes:
    """Deterministically serializes a CPU tensor dict (sorted key insertion order)."""
    ordered = {k: tensor_dict[k].detach().cpu().contiguous() for k in sorted(tensor_dict.keys())}
    buf = io.BytesIO()
    torch.save(ordered, buf)
    return buf.getvalue()


def deserialize_tensor_dict(raw_bytes: bytes) -> dict[str, torch.Tensor]:
    buf = io.BytesIO(raw_bytes)
    loaded = torch.load(buf, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError("Deserialized payload is not a tensor dictionary.")
    return {k: v.detach().cpu().contiguous() for k, v in loaded.items()}


def extract_fiat_shamir_projection(
    tensor_dict: dict[str, torch.Tensor],
    seed_material: str,
    proj_dim: int = 256,
    exclude_prefixes: tuple[str, ...] = (),
) -> torch.Tensor:
    """
    Deterministically extracts a 1D float32 projection vector of shape `[1, proj_dim]`
    from trainable tensors in `tensor_dict` using Fiat-Shamir seed `seed_material`.

    Crucially, because linear operations commute with coordinate sampling:
      proj(w_prev + sum_i alpha_i * d_i) == proj(w_prev) + sum_i alpha_i * proj(d_i),
    using a round-level public seed `(prev_block_hash, round_id)` guarantees exact
    algebraic consistency across both Client ZKP and Leader Aggregation ZKP!
    When `exclude_prefixes` is provided (e.g. `("stem.",)` for `fed_mscr`), tensors
    starting with any excluded prefix are skipped so uniform body-layer merging commutes
    cleanly with the TIES ZKP circuit.
    """
    trainable_keys = [
        k for k in sorted(tensor_dict.keys())
        if is_trainable_param_key(k, tensor_dict[k])
        and (not exclude_prefixes or not k.startswith(exclude_prefixes))
    ]
    if not trainable_keys:
        raise ValueError("No trainable floating-point tensors found for projection.")

    # Prioritize seg_head + decoder layers alongside sampled backbone coordinates
    priority_parts: list[torch.Tensor] = []
    other_parts: list[torch.Tensor] = []
    for k in trainable_keys:
        flat = tensor_dict[k].detach().cpu().to(torch.float32).reshape(-1)
        if k.startswith(("seg_head", "dec1", "dec2")):
            priority_parts.append(flat)
        else:
            other_parts.append(flat)

    # Build a compact candidate pool deterministically without concatenating 44M floats at once
    rng_seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
    rng = np.random.default_rng(rng_seed)

    selected: list[torch.Tensor] = []
    if priority_parts:
        prio_vec = torch.cat(priority_parts, dim=0)
        take_prio = min(proj_dim // 2, prio_vec.numel())
        idx_p = rng.choice(prio_vec.numel(), size=take_prio, replace=(prio_vec.numel() < take_prio))
        selected.append(prio_vec[torch.from_numpy(idx_p).long()])

    rem = proj_dim - sum(t.numel() for t in selected)
    if rem > 0:
        pool_tensors = other_parts if other_parts else priority_parts
        per_key = max(1, (rem + len(pool_tensors) - 1) // len(pool_tensors))
        sampled_chunks: list[torch.Tensor] = []
        for k_idx, flat in enumerate(pool_tensors):
            k_rng = np.random.default_rng((rng_seed + k_idx * 7919) & 0xFFFFFFFFFFFFFFFF)
            cnt = min(per_key, flat.numel())
            inds = k_rng.choice(flat.numel(), size=cnt, replace=False)
            sampled_chunks.append(flat[torch.from_numpy(inds).long()])
        pool_vec = torch.cat(sampled_chunks, dim=0)
        idx_r = rng.choice(pool_vec.numel(), size=rem, replace=(pool_vec.numel() < rem))
        selected.append(pool_vec[torch.from_numpy(idx_r).long()])

    out = torch.cat(selected, dim=0)[:proj_dim].contiguous()
    return out.unsqueeze(0)  # [1, proj_dim]


def train_hospital_local_step(
    global_sd: dict[str, torch.Tensor],
    hospital_id: str,
    round_id: int,
    modality_mask: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    mode: str = "simulate",
    sim_sleep_seconds: float = 0.5,
    local_steps: int = 2,
    lr: float = 1e-4,
    max_delta_l2: float = 2.0,
    fedprox_mu: float = 0.0,
    data_dir: str | Path | None = None,
    model_builder=None,
    spatial_hw: tuple[int, int] = (64, 64),
    metrics_out: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], float]:
    """
    Executes hospital local training starting from `global_sd` with frozen BatchNorm stats & frozen `ssl_head`.
    - `simulate`: sleeps `sim_sleep_seconds` to model heterogeneous hospital GPU speed, then runs `local_steps`
      genuine PyTorch forward/backward updates on deterministic phantom 8-channel slices masked by `modality_mask`.
    - `deploy`: loads real `.nii`/`.nii.gz`/`.npy` slices from `data_dir` if present (falls back to phantom if empty).

    Returns `(local_sd, delta_sd, elapsed_seconds)`.
    """
    t0 = time.time()
    if mode == "simulate" and sim_sleep_seconds > 0:
        time.sleep(sim_sleep_seconds)

    # Auto-infer architecture dimensions from global_sd if using DenseUNet2DFoundation
    if model_builder is not None:
        model = model_builder()
    elif "stem.weight" in global_sd and "bottleneck.conv1.weight" in global_sd:
        f1 = int(global_sd["stem.weight"].shape[0])
        f2 = int(global_sd["down1.conv.weight"].shape[0])
        f3 = int(global_sd["down2.conv.weight"].shape[0])
        f4 = int(global_sd["down3.conv.weight"].shape[0])
        bn_dim = int(global_sd["bottleneck.conv1.weight"].shape[0])
        in_ch = int(global_sd["stem.weight"].shape[1])
        n_cls = int(global_sd["seg_head.weight"].shape[0])
        model = build_denseunet_foundation(
            in_channels=in_ch,
            num_classes=n_cls,
            features=(f1, f2, f3, f4),
            bottleneck=bn_dim,
            freeze_bn_stats=True,
        )
    else:
        # Generic tiny dict fallback for synthetic unit-test state dicts
        seed_int = int(hashlib.sha256(f"{hospital_id}:{round_id}".encode()).hexdigest()[:8], 16)
        g = torch.Generator().manual_seed(seed_int)
        local_sd = {}
        for k, v in global_sd.items():
            if is_trainable_param_key(k, v):
                noise = torch.randn(v.shape, generator=g, dtype=torch.float32) * 0.02
                local_sd[k] = (v.detach().cpu().float() + noise).to(v.dtype)
            else:
                local_sd[k] = v.detach().cpu().clone()
        delta_sd = compute_trainable_delta(local_sd, global_sd)
        return local_sd, delta_sd, time.time() - t0

    model.load_state_dict(global_sd, strict=True)
    model.train()  # Keeps BatchNorm2d in .eval() and ssl_head frozen!

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    global_anchor = (
        {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        if float(fedprox_mu) > 0.0
        else {}
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)

    seed_int = int(hashlib.sha256(f"{hospital_id}:{round_id}".encode("utf-8")).hexdigest()[:8], 16)
    gen = torch.Generator().manual_seed(seed_int)

    avail = torch.tensor(list(modality_mask)[:4], dtype=torch.float32).view(1, 4, 1, 1)
    H, W = spatial_hw

    real_slices: list[tuple[torch.Tensor, torch.Tensor]] = []
    if mode == "deploy" and data_dir is not None and Path(data_dir).exists():
        data_root = Path(data_dir)
        for npy_p in sorted(data_root.glob("*_image.npy"))[:8]:
            arr = np.load(npy_p, mmap_mode="r")
            mid = arr.shape[0] // 2
            x4 = torch.from_numpy(np.asarray(arr[mid : mid + 2], dtype=np.float32).copy())
            seg_p = Path(str(npy_p).replace("_image.npy", "_seg.npy"))
            if seg_p.exists():
                y_arr = np.load(seg_p, mmap_mode="r")
                y = torch.from_numpy(np.asarray(y_arr[mid : mid + 2], dtype=np.int64).copy())
            else:
                y = torch.zeros((x4.shape[0], x4.shape[2], x4.shape[3]), dtype=torch.long)
            if x4.shape[-2:] != (H, W):
                x4 = F.interpolate(x4, size=(H, W), mode="bilinear", align_corners=False)
                y = F.interpolate(y.unsqueeze(1).float(), size=(H, W), mode="nearest").squeeze(1).long()
            real_slices.append((x4, y))

        if not real_slices:
            for npz_p in sorted(data_root.glob("*.npz"))[:8]:
                with np.load(npz_p) as z:
                    if "image" not in z:
                        continue
                    img = z["image"]  # expected [D, 4, H, W] or [4, D, H, W]
                    if img.ndim == 4 and img.shape[0] == 4 and img.shape[1] != 4:
                        img = np.transpose(img, (1, 0, 2, 3))
                    seg = z["seg"] if "seg" in z else np.zeros((img.shape[0], img.shape[2], img.shape[3]), dtype=np.int64)
                    # Prefer tumor-bearing slices if available
                    fg_counts = (seg > 0).reshape(seg.shape[0], -1).sum(axis=1)
                    fg_idx = np.where(fg_counts > 0)[0]
                    if len(fg_idx) >= 2:
                        pick = fg_idx[np.linspace(0, len(fg_idx) - 1, 2, dtype=int)]
                    else:
                        mid = max(0, img.shape[0] // 2 - 1)
                        pick = np.arange(mid, min(img.shape[0], mid + 2))
                    x4 = torch.from_numpy(np.asarray(img[pick], dtype=np.float32).copy())
                    y = torch.from_numpy(np.asarray(seg[pick], dtype=np.int64).copy())
                    if x4.shape[-2:] != (H, W):
                        x4 = F.interpolate(x4, size=(H, W), mode="bilinear", align_corners=False)
                        y = F.interpolate(y.unsqueeze(1).float(), size=(H, W), mode="nearest").squeeze(1).long()
                    real_slices.append((x4, y))

    step_losses: list[float] = []
    for step in range(max(1, local_steps)):
        if real_slices:
            x_mri, target = real_slices[step % len(real_slices)]
        else:
            x_mri = torch.rand((2, 4, H, W), generator=gen, dtype=torch.float32)
            # Create synthetic structured lesion target matching 4 classes (BG, ET, NC, OE)
            target = torch.zeros((2, H, W), dtype=torch.long)
            c0, c1 = H // 3, 2 * H // 3
            target[:, c0:c1, c0:c1] = (round_id % 3) + 1

        x_masked = x_mri * avail
        avail_planes = avail.expand(x_mri.shape[0], 4, x_mri.shape[2], x_mri.shape[3])
        x_8ch = torch.cat([x_masked, avail_planes], dim=1)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x_8ch)
        loss = F.cross_entropy(logits, target)
        if float(fedprox_mu) > 0.0 and global_anchor:
            prox_reg = torch.zeros((), device=logits.device, dtype=logits.dtype)
            for n, p in model.named_parameters():
                if p.requires_grad and n in global_anchor:
                    prox_reg = prox_reg + torch.sum((p - global_anchor[n]) ** 2)
            loss = loss + 0.5 * float(fedprox_mu) * prox_reg
        step_losses.append(float(loss.detach().cpu().item()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()

    if metrics_out is not None:
        avg_loss = sum(step_losses) / max(1, len(step_losses))
        metrics_out["avg_train_loss"] = round(avg_loss, 6)
        metrics_out["final_train_loss"] = round(step_losses[-1], 6) if step_losses else 0.0
        metrics_out["steps"] = len(step_losses)
        metrics_out["used_real_data"] = bool(real_slices)

    local_sd = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    delta_sd = compute_trainable_delta(local_sd, global_sd)

    # Enforce L2 bound safety clip on honest hospital update
    total_sq = sum(float(torch.sum(d ** 2).item()) for d in delta_sd.values())
    total_norm = total_sq ** 0.5
    if total_norm > max_delta_l2 and total_norm > 1e-8:
        scale = (max_delta_l2 * 0.95) / total_norm
        delta_sd = {k: (d * scale).contiguous() for k, d in delta_sd.items()}
    local_sd = apply_trainable_delta(global_sd, delta_sd)

    return local_sd, delta_sd, time.time() - t0
