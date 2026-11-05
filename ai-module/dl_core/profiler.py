#!/usr/bin/env python3
"""
Dynamic Latency Pacing Profiler and Percentile Deadline Calculator.
Handles:
1. Client batch time profiling (skip 5 warm-up batches, measure next 10 batches).
2. Leader Exponential Moving Average (EMA) smoothing for client observed latency.
3. Percentile-based quorum deadline computation with network margin buffer.
"""

import logging
import time
from typing import Sequence

import numpy as np

logger = logging.getLogger("dl_core.profiler")


class DynamicPacingProfiler:
    """Profiles training batch durations on a hospital client node."""

    def __init__(
        self,
        warmup_batches: int = 5,
        profile_batches: int = 10,
    ):
        self.warmup_batches = int(warmup_batches)
        self.profile_batches = int(profile_batches)
        self.batch_times: list[float] = []
        self._current_batch_start: float | None = None
        self._total_batches_seen = 0

    def on_batch_start(self) -> None:
        self._current_batch_start = time.time()

    def on_batch_end(self) -> None:
        if self._current_batch_start is None:
            return
        elapsed = time.time() - self._current_batch_start
        self._total_batches_seen += 1

        if self._total_batches_seen > self.warmup_batches:
            if len(self.batch_times) < self.profile_batches:
                self.batch_times.append(elapsed)

        self._current_batch_start = None

    def is_profile_complete(self) -> bool:
        return len(self.batch_times) >= self.profile_batches

    def get_average_batch_time(self) -> float:
        if not self.batch_times:
            return 0.5  # Fallback default
        return float(np.mean(self.batch_times))

    def estimate_total_train_time(
        self,
        num_batches_per_epoch: int,
        epochs: int = 1,
    ) -> float:
        """
        Calculates T_est = t_batch * N_batches * E
        """
        t_batch = self.get_average_batch_time()
        t_est = t_batch * float(num_batches_per_epoch) * float(epochs)
        logger.info(
            f"Dynamic Pacing: t_batch={t_batch:.4f}s across {len(self.batch_times)} batches "
            f"-> T_est = {t_est:.2f}s ({t_est / 60.0:.2f} mins) for {num_batches_per_epoch} batches x {epochs} epochs."
        )
        return t_est


def update_ema_latency(
    prev_ema: float,
    observed_time: float,
    gamma: float = 0.75,
) -> float:
    r"""
    Computes smoothed expected time:
        \hat{T}_k^{(r)} = \gamma \hat{T}_k^{(r-1)} + (1 - \gamma) T_{k, observed}^{(r)}
    where \gamma \in [0.7, 0.8].
    """
    gamma = max(0.0, min(1.0, float(gamma)))
    updated = gamma * prev_ema + (1.0 - gamma) * observed_time
    return updated


def calculate_percentile_deadline(
    expected_times: Sequence[float] | dict[str, float],
    quorum_threshold: float = 0.75,
    beta_network: float = 0.20,
) -> tuple[float, float]:
    """
    Calculates Percentile-based Deadline:
        T_target = Percentile({T_k}, threshold=q)
        T_deadline = T_target * (1 + beta_network)

    Args:
        expected_times: Collection or mapping of expected times.
        quorum_threshold: Percentile threshold q in (0, 1] (e.g. 0.75 for P75).
        beta_network: Network transmission buffer margin in [0.15, 0.25] (default 0.20).

    Returns:
        (t_target, t_deadline) in seconds.
    """
    if isinstance(expected_times, dict):
        times = list(expected_times.values())
    else:
        times = list(expected_times)

    if not times:
        return 10.0, 12.0

    times_array = np.array(times, dtype=np.float64)
    # Convert threshold to percentile 0..100
    p_rank = float(quorum_threshold) * 100.0
    t_target = float(np.percentile(times_array, p_rank))
    t_deadline = t_target * (1.0 + float(beta_network))

    logger.info(
        f"Latency Pacing Deadline: input_times={np.round(times, 2).tolist()}, "
        f"Quorum q={quorum_threshold} (P{p_rank:.0f}) -> T_target={t_target:.2f}s, "
        f"T_deadline={t_deadline:.2f}s (beta={beta_network})"
    )
    return t_target, t_deadline
