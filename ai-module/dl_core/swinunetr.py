#!/usr/bin/env python3
"""
MONAI 3D SwinUNETR Model Initialization, Pretrained Weight Loading,
and Serialization Utilities for P2P Swarm Network.
"""

import hashlib
import io
import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from monai.networks.nets import SwinUNETR

logger = logging.getLogger("dl_core.swinunetr")


def build_swinunetr_model(
    in_channels: int = 4,
    out_channels: int = 3,
    feature_size: int = 48,
    use_checkpoint: bool = False,
    spatial_dims: int = 3,
) -> SwinUNETR:
    """
    Constructs a MONAI 3D SwinUNETR architecture matching the BrainSegFounder foundation model.
    """
    model = SwinUNETR(
        in_channels=in_channels,
        out_channels=out_channels,
        feature_size=feature_size,
        use_checkpoint=use_checkpoint,
        spatial_dims=spatial_dims,
    )
    return model


def load_theta0_weights(
    model: nn.Module,
    weights_path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """
    Loads initial baseline weights theta_0 from checkpoint (e.g., model_weights_BRATS-finetune.pt).
    Sanitizes key prefixes ('module.', 'swin_vit' -> 'swinViT').
    Returns:
        (clean_state_dict, metadata)
    """
    path = Path(weights_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path.resolve()}")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_sd = ckpt["state_dict"]
        metadata = {
            "epoch": ckpt.get("epoch", 0),
            "best_acc": ckpt.get("best_acc", 0.0),
        }
    elif isinstance(ckpt, dict):
        raw_sd = ckpt
        metadata = {}
    else:
        raise ValueError(f"Unrecognized checkpoint format at {path}")

    clean_sd = {}
    for k, v in raw_sd.items():
        name = k.replace("module.", "").replace("swin_vit", "swinViT")
        clean_sd[name] = v.detach().cpu()

    load_res = model.load_state_dict(clean_sd, strict=False)
    if len(load_res.missing_keys) > 0:
        logger.warning(
            f"Missing keys during theta_0 loading ({len(load_res.missing_keys)}): {load_res.missing_keys[:5]}"
        )
    if len(load_res.unexpected_keys) > 0:
        logger.warning(
            f"Unexpected keys during theta_0 loading ({len(load_res.unexpected_keys)}): {load_res.unexpected_keys[:5]}"
        )

    logger.info(
        f"Loaded theta_0 foundation weights from {path.name} "
        f"({len(clean_sd)} layers, missing={len(load_res.missing_keys)}, unexpected={len(load_res.unexpected_keys)})"
    )
    return clean_sd, metadata


def serialize_state_dict(state_dict: dict[str, torch.Tensor]) -> bytes:
    """Serializes a model state dict to raw bytes using PyTorch format."""
    buffer = io.BytesIO()
    # Normalize tensors to CPU before serialization
    cpu_dict = {k: v.detach().cpu() for k, v in state_dict.items()}
    torch.save(cpu_dict, buffer)
    return buffer.getvalue()


def deserialize_state_dict(raw_bytes: bytes) -> dict[str, torch.Tensor]:
    """Deserializes raw bytes into a PyTorch state dict."""
    buffer = io.BytesIO(raw_bytes)
    return torch.load(buffer, map_location="cpu", weights_only=False)


def compute_state_dict_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Computes a deterministic SHA256 digest of state_dict parameter values."""
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key]
        hasher.update(key.encode("utf-8"))
        hasher.update(tensor.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()

