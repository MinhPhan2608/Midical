"""
Deep Learning Core Module for Decentralized Hospital Swarm Learning:
- `DenseUNet2DFoundation` (8-channel multi-modal MRI with frozen BatchNorm & ssl_head)
- Multi-Cohort Merging (`OPCM`, Credit-Weighted `FedAvg`, `FedProx`, `Fed-TIES`)
- Deterministic Weight Hashing, Delta Extraction & Fiat-Shamir Subspace Projection
- Dynamic Latency Pacing Profiler
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("MONAI_LOG_LEVEL", "ERROR")
sys.modules.setdefault("tensorboard", None)
sys.modules.setdefault("tensorflow", None)

from dl_core.denseunet_foundation import (
    DenseUNet2DFoundation,
    apply_trainable_delta,
    build_denseunet_foundation,
    compute_deterministic_weight_hash,
    compute_trainable_delta,
    deserialize_tensor_dict,
    extract_fiat_shamir_projection,
    is_trainable_param_key,
    load_foundation_checkpoint,
    serialize_tensor_dict,
    train_hospital_local_step,
)
from dl_core.opcm import (
    aggregate_trainable_deltas,
    federated_opcm_aggregate,
    opcm_project_matrix,
)
from dl_core.profiler import (
    DynamicPacingProfiler,
    calculate_percentile_deadline,
    update_ema_latency,
)

# Unified deterministic hash export
compute_state_dict_hash = compute_deterministic_weight_hash

__all__ = [
    "DenseUNet2DFoundation",
    "build_denseunet_foundation",
    "load_foundation_checkpoint",
    "is_trainable_param_key",
    "compute_deterministic_weight_hash",
    "compute_state_dict_hash",
    "compute_trainable_delta",
    "apply_trainable_delta",
    "serialize_tensor_dict",
    "deserialize_tensor_dict",
    "extract_fiat_shamir_projection",
    "train_hospital_local_step",
    "opcm_project_matrix",
    "federated_opcm_aggregate",
    "aggregate_trainable_deltas",
    "DynamicPacingProfiler",
    "update_ema_latency",
    "calculate_percentile_deadline",
]
