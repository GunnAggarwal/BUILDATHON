"""
JEDAI Clock Validation Agent

Extracts waveform quality metrics from raw time-voltage numpy arrays.
Uses scipy for noise smoothing and numpy for sub-sample interpolation
at threshold crossings to achieve precise timing measurements.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.signal import savgol_filter

from src.core.schemas import WaveformMetrics
from src.utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default thresholds for quality scoring
# ---------------------------------------------------------------------------
_DEFAULT_THRESHOLDS: dict[str, Any] = {
    "min_quality_score": 40,
    "ideal_duty_cycle": 0.50,
    "ideal_overshoot_pct": 0.0,
    "ideal_undershoot_pct": 0.0,
    "max_jitter_ps": 50.0,
    "max_rise_time_ps": 200.0,
    "max_fall_time_ps": 200.0,
    # Weights for composite quality score (must sum to 1.0)
    "weight_duty_cycle": 0.20,
    "weight_jitter": 0.20,
    "weight_rise_time": 0.15,
    "weight_fall_time": 0.15,
    "weight_overshoot": 0.15,
    "weight_undershoot": 0.15,
}


def _find_rising_edge_crossings(
    time: np.ndarray, voltage: np.ndarray, threshold: float
) -> np.ndarray:
    """Return interpolated time values where voltage crosses *threshold* going up.

    Uses linear interpolation between the sample just below and just above the
    threshold to achieve sub-sample accuracy.
    """
    below = voltage[:-1] <= threshold
    above = voltage[1:] > threshold
    crossing_indices = np.where(below & above)[0]

    if len(crossing_indices) == 0:
        return np.array([])

    # Linear interpolation for precise crossing times
    v0 = voltage[crossing_indices]
    v1 = voltage[crossing_indices + 1]
    t0 = time[crossing_indices]
    t1 = time[crossing_indices + 1]

    dv = v1 - v0
    # Guard against zero-division (flat signal)
    safe_dv = np.where(np.abs(dv) < 1e-30, 1e-30, dv)
    frac = (threshold - v0) / safe_dv
    frac = np.clip(frac, 0.0, 1.0)

    return t0 + frac * (t1 - t0)


def _find_falling_edge_crossings(
    time: np.ndarray, voltage: np.ndarray, threshold: float
) -> np.ndarray:
    """Return interpolated time values where voltage crosses *threshold* going down."""
    above = voltage[:-1] >= threshold
    below = voltage[1:] < threshold
    crossing_indices = np.where(above & below)[0]

    if len(crossing_indices) == 0:
        return np.array([])

    v0 = voltage[crossing_indices]
    v1 = voltage[crossing_indices + 1]
    t0 = time[crossing_indices]
    t1 = time[crossing_indices + 1]

    dv = v0 - v1
    safe_dv = np.where(np.abs(dv) < 1e-30, 1e-30, dv)
    frac = (v0 - threshold) / safe_dv
    frac = np.clip(frac, 0.0, 1.0)

    return t0 + frac * (t1 - t0)


class ClockValidationAgent:
    """Analyses raw clock waveforms and produces :class:`WaveformMetrics`.

    The agent performs the following steps:

    1. Smooth the input voltage with a Savitzky-Golay filter to reduce noise.
    2. Identify the nominal high / low voltages and the midpoint.
    3. Compute frequency from the average period between rising-edge midpoint
       crossings.
    4. Compute duty cycle as the fraction of time the signal spends above the
       midpoint.
    5. Measure 10%-90% rise and 90%-10% fall times on the first edges found.
    6. Compute cycle-to-cycle RMS jitter from rising-edge period variations.
    7. Compute overshoot/undershoot relative to nominal swing.
    8. Derive a composite quality score (0-100).
    9. Mark the waveform valid if the score meets the threshold.

    Args:
        thresholds: Optional dict overriding default thresholds / weights.
    """

    def __init__(self, thresholds: dict | None = None) -> None:
        self._thresholds = {**_DEFAULT_THRESHOLDS, **(thresholds or {})}
        log.info(
            "clock_validation_agent_init",
            min_quality=self._thresholds["min_quality_score"],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, time: np.ndarray, voltage: np.ndarray) -> WaveformMetrics:
        """Run full validation on a raw clock waveform.

        Args:
            time: 1-D array of time values in **seconds**.
            voltage: 1-D array of voltage values in **volts**.

        Returns:
            A fully populated :class:`WaveformMetrics` instance.

        Raises:
            ValueError: If the arrays are empty, mismatched, or contain no
                detectable clock edges.
        """
        if time.size == 0 or voltage.size == 0:
            raise ValueError("Time and voltage arrays must not be empty.")
        if time.shape != voltage.shape:
            raise ValueError(
                f"Shape mismatch: time {time.shape} vs voltage {voltage.shape}."
            )

        log.info("clock_validation_start", samples=int(time.size))

        # --- Smoothing ---------------------------------------------------
        # Choose window length: must be odd and <= number of samples
        win_len = min(31, len(voltage))
        if win_len % 2 == 0:
            win_len -= 1
        if win_len < 5:
            # Too few samples for Savitzky-Golay; use raw data
            smoothed = voltage.copy()
        else:
            poly_order = min(3, win_len - 1)
            smoothed = savgol_filter(voltage, window_length=win_len, polyorder=poly_order)

        # --- Nominal levels ----------------------------------------------
        v_high_nominal = float(np.percentile(smoothed, 95))
        v_low_nominal = float(np.percentile(smoothed, 5))
        swing = v_high_nominal - v_low_nominal

        if swing < 1e-9:
            log.warning("clock_validation_flat_signal", swing=swing)
            # Return a "worst-case" metrics object
            return WaveformMetrics(
                frequency_mhz=0.0,
                duty_cycle=0.0,
                rise_time_ps=0.0,
                fall_time_ps=0.0,
                jitter_ps=0.0,
                overshoot_pct=0.0,
                undershoot_pct=0.0,
                quality_score=0.0,
                is_valid=False,
            )

        midpoint = (v_high_nominal + v_low_nominal) / 2.0

        # --- Metric computations -----------------------------------------
        frequency = self._compute_frequency(time, smoothed, midpoint)
        duty_cycle = self._compute_duty_cycle(time, smoothed, midpoint)
        rise_time = self._compute_rise_time(time, smoothed, v_low_nominal, v_high_nominal)
        fall_time = self._compute_fall_time(time, smoothed, v_low_nominal, v_high_nominal)
        jitter = self._compute_jitter(time, smoothed, midpoint)
        overshoot = self._compute_overshoot(voltage, v_high_nominal, swing)
        undershoot = self._compute_undershoot(voltage, v_low_nominal, swing)

        metrics_dict = {
            "frequency_mhz": frequency,
            "duty_cycle": duty_cycle,
            "rise_time_ps": rise_time,
            "fall_time_ps": fall_time,
            "jitter_ps": jitter,
            "overshoot_pct": overshoot,
            "undershoot_pct": undershoot,
        }

        quality = self._compute_quality_score(metrics_dict)
        is_valid = quality >= self._thresholds["min_quality_score"]

        wm = WaveformMetrics(
            **metrics_dict,
            quality_score=round(quality, 2),
            is_valid=is_valid,
        )

        log.info(
            "clock_validation_complete",
            frequency_mhz=wm.frequency_mhz,
            duty_cycle=round(wm.duty_cycle, 4),
            quality_score=wm.quality_score,
            is_valid=wm.is_valid,
        )
        return wm

    # ------------------------------------------------------------------
    # Private computations
    # ------------------------------------------------------------------

    def _compute_frequency(
        self, time: np.ndarray, voltage: np.ndarray, midpoint: float
    ) -> float:
        """Frequency (MHz) from average period between rising-edge midpoint crossings."""
        crossings = _find_rising_edge_crossings(time, voltage, midpoint)
        if len(crossings) < 2:
            log.warning("freq_insufficient_crossings", count=len(crossings))
            return 0.0

        periods = np.diff(crossings)
        avg_period_s = float(np.mean(periods))
        if avg_period_s <= 0:
            return 0.0

        freq_hz = 1.0 / avg_period_s
        return round(freq_hz / 1e6, 6)  # Hz → MHz

    def _compute_duty_cycle(
        self, time: np.ndarray, voltage: np.ndarray, midpoint: float
    ) -> float:
        """Duty cycle as fraction of total time the signal is above midpoint."""
        above = voltage > midpoint

        # Use trapezoidal-style weighting: each sample contributes its dt
        if len(time) < 2:
            return 0.5

        dt = np.diff(time)
        # For each interval, signal is "high" if the midpoint of the interval is above
        mid_above = above[:-1] & above[1:]  # both endpoints above
        time_high = float(np.sum(dt[mid_above]))
        total_time = float(time[-1] - time[0])

        if total_time <= 0:
            return 0.5

        dc = time_high / total_time
        return round(float(np.clip(dc, 0.0, 1.0)), 6)

    def _compute_rise_time(
        self,
        time: np.ndarray,
        voltage: np.ndarray,
        v_low: float,
        v_high: float,
    ) -> float:
        """10%-90% rise time (ps) from the first detected rising edge."""
        swing = v_high - v_low
        v10 = v_low + 0.10 * swing
        v90 = v_low + 0.90 * swing

        t10_crossings = _find_rising_edge_crossings(time, voltage, v10)
        t90_crossings = _find_rising_edge_crossings(time, voltage, v90)

        if len(t10_crossings) == 0 or len(t90_crossings) == 0:
            log.debug("rise_time_no_crossings")
            return 0.0

        # Find the first valid pair where t90 > t10
        for t10 in t10_crossings:
            candidates = t90_crossings[t90_crossings > t10]
            if len(candidates) > 0:
                rise_s = float(candidates[0] - t10)
                return round(rise_s * 1e12, 4)  # seconds → picoseconds

        return 0.0

    def _compute_fall_time(
        self,
        time: np.ndarray,
        voltage: np.ndarray,
        v_low: float,
        v_high: float,
    ) -> float:
        """90%-10% fall time (ps) from the first detected falling edge."""
        swing = v_high - v_low
        v90 = v_low + 0.90 * swing
        v10 = v_low + 0.10 * swing

        t90_crossings = _find_falling_edge_crossings(time, voltage, v90)
        t10_crossings = _find_falling_edge_crossings(time, voltage, v10)

        if len(t90_crossings) == 0 or len(t10_crossings) == 0:
            log.debug("fall_time_no_crossings")
            return 0.0

        for t90 in t90_crossings:
            candidates = t10_crossings[t10_crossings > t90]
            if len(candidates) > 0:
                fall_s = float(candidates[0] - t90)
                return round(fall_s * 1e12, 4)

        return 0.0

    def _compute_jitter(
        self, time: np.ndarray, voltage: np.ndarray, midpoint: float
    ) -> float:
        """RMS cycle-to-cycle jitter (ps) from rising-edge period variations."""
        crossings = _find_rising_edge_crossings(time, voltage, midpoint)
        if len(crossings) < 3:
            return 0.0

        periods = np.diff(crossings)
        if len(periods) < 2:
            return 0.0

        # Cycle-to-cycle variation
        period_diffs = np.diff(periods)
        rms_jitter_s = float(np.sqrt(np.mean(period_diffs ** 2)))
        return round(rms_jitter_s * 1e12, 4)  # seconds → ps

    def _compute_overshoot(
        self, voltage: np.ndarray, v_high_nominal: float, swing: float
    ) -> float:
        """Overshoot as percentage: how far max voltage exceeds nominal high."""
        v_max = float(np.max(voltage))
        if v_max <= v_high_nominal:
            return 0.0
        return round((v_max - v_high_nominal) / swing * 100.0, 4)

    def _compute_undershoot(
        self, voltage: np.ndarray, v_low_nominal: float, swing: float
    ) -> float:
        """Undershoot as percentage: how far min voltage drops below nominal low."""
        v_min = float(np.min(voltage))
        if v_min >= v_low_nominal:
            return 0.0
        return round((v_low_nominal - v_min) / swing * 100.0, 4)

    def _compute_quality_score(self, metrics_dict: dict) -> float:
        """Weighted composite quality score in range [0, 100].

        Each sub-metric is scored 0-100 based on how close it is to ideal,
        then combined with configurable weights.
        """
        th = self._thresholds

        # --- Duty cycle score (100 when exactly 0.5, 0 when deviation >= 0.5) ---
        dc_dev = abs(metrics_dict["duty_cycle"] - th["ideal_duty_cycle"])
        dc_score = max(0.0, 100.0 * (1.0 - dc_dev / 0.5))

        # --- Jitter score (100 when 0, 0 when >= max) ---
        max_jitter = th["max_jitter_ps"]
        jitter_score = max(
            0.0, 100.0 * (1.0 - metrics_dict["jitter_ps"] / max_jitter)
        ) if max_jitter > 0 else 100.0

        # --- Rise time score ---
        max_rt = th["max_rise_time_ps"]
        rt_score = max(
            0.0, 100.0 * (1.0 - metrics_dict["rise_time_ps"] / max_rt)
        ) if max_rt > 0 else 100.0

        # --- Fall time score ---
        max_ft = th["max_fall_time_ps"]
        ft_score = max(
            0.0, 100.0 * (1.0 - metrics_dict["fall_time_ps"] / max_ft)
        ) if max_ft > 0 else 100.0

        # --- Overshoot score (100 when 0%, linearly to 0 at 20%) ---
        os_score = max(0.0, 100.0 * (1.0 - metrics_dict["overshoot_pct"] / 20.0))

        # --- Undershoot score ---
        us_score = max(0.0, 100.0 * (1.0 - metrics_dict["undershoot_pct"] / 20.0))

        # Weighted sum
        quality = (
            th["weight_duty_cycle"] * dc_score
            + th["weight_jitter"] * jitter_score
            + th["weight_rise_time"] * rt_score
            + th["weight_fall_time"] * ft_score
            + th["weight_overshoot"] * os_score
            + th["weight_undershoot"] * us_score
        )

        return float(np.clip(quality, 0.0, 100.0))
