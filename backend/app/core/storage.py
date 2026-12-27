from __future__ import annotations

import re
from pathlib import Path

from app.config import settings

SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def ensure_storage_dirs() -> dict[str, Path]:
    root = Path(settings.STORAGE_ROOT)
    dirs = {
        "root": root,
        "scans": root / "scans",
        "masks": root / "masks",
        "local_datasets": root / "local_datasets",
        "node_logs": root / "node_logs",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def safe_filename(name: str) -> str:
    cleaned = SAFE_NAME_RE.sub("_", Path(name).name)
    return cleaned or "file.nii.gz"


def case_scan_path(case_id: str, modality: str, original_name: str) -> Path:
    dirs = ensure_storage_dirs()
    ext = ".nii.gz" if original_name.lower().endswith(".nii.gz") else ".nii"
    out_dir = dirs["scans"] / case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"{modality}{ext}"


def case_mask_path(case_id: str, filename: str = "pred_mask.nii.gz") -> Path:
    dirs = ensure_storage_dirs()
    out_dir = dirs["masks"] / case_id
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / filename


def hospital_dataset_dir(hospital_code: str) -> Path:
    dirs = ensure_storage_dirs()
    out = dirs["local_datasets"] / hospital_code
    out.mkdir(parents=True, exist_ok=True)
    return out
