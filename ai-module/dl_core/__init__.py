"""
Deep Learning Core Module for BrainSegFounder SwinUNETR,
Orthogonal Projection Calibration Merging (OPCM), and Dynamic Latency Pacing.
"""

import os
import sys

# Prevent optional third-party tensorboard/tensorflow hooks from triggering numpy incompatibilities
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("MONAI_LOG_LEVEL", "ERROR")
sys.modules.setdefault("tensorboard", None)
sys.modules.setdefault("tensorflow", None)

from dl_core.opcm import federated_opcm_aggregate, opcm_project_matrix
from dl_core.profiler import (
    DynamicPacingProfiler,
    calculate_percentile_deadline,
    update_ema_latency,
)
from dl_core.swinunetr import (
    build_swinunetr_model,
    compute_state_dict_hash,
    deserialize_state_dict,
    load_theta0_weights,
    serialize_state_dict,
)

__all__ = [
    "build_swinunetr_model",
    "load_theta0_weights",
    "serialize_state_dict",
    "deserialize_state_dict",
    "compute_state_dict_hash",
    "opcm_project_matrix",
    "federated_opcm_aggregate",
    "DynamicPacingProfiler",
    "update_ema_latency",
    "calculate_percentile_deadline",
]
