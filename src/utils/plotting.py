"""
JEDAI Plotting Utilities

Matplotlib-based visualisation helpers for waveform analysis, metric
history tracking, radar comparisons, and convergence plots.

All plots use the ``Agg`` backend (non-interactive) so they work in
headless CI/server environments.  Dark theme is applied globally for
a modern appearance.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # noqa: E402 — must be before pyplot import

import matplotlib.pyplot as plt
import numpy as np

from src.core.schemas import (
    IterationRecord,
    SimulationMetrics,
    TargetConfig,
    WaveformMetrics,
)
from src.utils.logger import get_logger

log = get_logger(__name__)

# Apply dark background globally
plt.style.use("dark_background")

# Accent colours for consistency across charts
_ACCENT_BLUE = "#00b4d8"
_ACCENT_GREEN = "#06d6a0"
_ACCENT_RED = "#ef476f"
_ACCENT_ORANGE = "#ffd166"
_ACCENT_PURPLE = "#b388ff"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _save_figure(fig: plt.Figure, save_path: Path) -> Path:
    """Save *fig* to *save_path* (PNG/SVG/PDF) and close it."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("plot_saved", path=str(save_path))
    return save_path


# ---------------------------------------------------------------------------
# 1. Waveform plot
# ---------------------------------------------------------------------------

def plot_waveform(
    time: np.ndarray | list[float],
    voltage: np.ndarray | list[float],
    metrics: WaveformMetrics | None = None,
    save_path: Path | str = Path("waveform.png"),
) -> Path:
    """Plot an annotated clock waveform.

    Draws the voltage-vs-time trace and, when *metrics* is provided, overlays
    rise/fall time markers and a text box summarising key metrics.

    Args:
        time: Time array (seconds).
        voltage: Voltage array (volts).
        metrics: Optional :class:`WaveformMetrics` to annotate.
        save_path: Destination file path (created if missing).

    Returns:
        The resolved *save_path* after writing.
    """
    save_path = Path(save_path)
    time_arr = np.asarray(time)
    voltage_arr = np.asarray(voltage)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_facecolor("#1a1a2e")

    # Time axis: use ns if range is small enough, else µs
    t_range = float(time_arr[-1] - time_arr[0]) if len(time_arr) > 1 else 1.0
    if t_range < 1e-6:
        t_scale, t_unit = 1e9, "ns"
    elif t_range < 1e-3:
        t_scale, t_unit = 1e6, "µs"
    else:
        t_scale, t_unit = 1e3, "ms"

    t_plot = time_arr * t_scale

    ax.plot(t_plot, voltage_arr, color=_ACCENT_BLUE, linewidth=1.0, label="V_out")

    # Nominal high/low lines
    v_high = float(np.percentile(voltage_arr, 95))
    v_low = float(np.percentile(voltage_arr, 5))
    midpoint = (v_high + v_low) / 2.0

    ax.axhline(v_high, color=_ACCENT_GREEN, linestyle="--", linewidth=0.7, alpha=0.6, label=f"V_H = {v_high:.3f} V")
    ax.axhline(v_low, color=_ACCENT_RED, linestyle="--", linewidth=0.7, alpha=0.6, label=f"V_L = {v_low:.3f} V")
    ax.axhline(midpoint, color="grey", linestyle=":", linewidth=0.5, alpha=0.5)

    # Rise / fall annotation lines at 10% and 90%
    swing = v_high - v_low
    if swing > 1e-9:
        v10 = v_low + 0.1 * swing
        v90 = v_low + 0.9 * swing
        ax.axhline(v10, color=_ACCENT_ORANGE, linestyle=":", linewidth=0.5, alpha=0.4, label="10% / 90%")
        ax.axhline(v90, color=_ACCENT_ORANGE, linestyle=":", linewidth=0.5, alpha=0.4)

    # Metrics text box
    if metrics is not None:
        text_lines = [
            f"Freq:  {metrics.frequency_mhz:.2f} MHz",
            f"Duty:  {metrics.duty_cycle:.3f}",
            f"Rise:  {metrics.rise_time_ps:.1f} ps",
            f"Fall:  {metrics.fall_time_ps:.1f} ps",
            f"Jitter: {metrics.jitter_ps:.2f} ps",
            f"OS:  {metrics.overshoot_pct:.1f}%",
            f"US:  {metrics.undershoot_pct:.1f}%",
            f"QScore: {metrics.quality_score:.1f}",
            f"Valid: {'✓' if metrics.is_valid else '✗'}",
        ]
        props = dict(boxstyle="round,pad=0.5", facecolor="#16213e", alpha=0.85, edgecolor=_ACCENT_BLUE)
        ax.text(
            0.98, 0.97, "\n".join(text_lines),
            transform=ax.transAxes, fontsize=8, verticalalignment="top",
            horizontalalignment="right", fontfamily="monospace",
            color="white", bbox=props,
        )

    ax.set_xlabel(f"Time ({t_unit})", fontsize=10)
    ax.set_ylabel("Voltage (V)", fontsize=10)
    ax.set_title("JEDAI Clock Waveform Analysis", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.6)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return _save_figure(fig, save_path)


# ---------------------------------------------------------------------------
# 2. Metric history
# ---------------------------------------------------------------------------

def plot_metric_history(
    history: list[IterationRecord],
    metric_name: str,
    save_path: Path | str = Path("metric_history.png"),
) -> Path:
    """Line plot of a single metric across optimisation iterations.

    Args:
        history: List of iteration records (chronological order).
        metric_name: Dot-free attribute name on ``WaveformMetrics`` or
            ``SimulationMetrics`` (e.g. ``"delay_ps"``).
        save_path: Destination file path.

    Returns:
        The resolved *save_path*.
    """
    save_path = Path(save_path)
    iters: list[int] = []
    values: list[float] = []

    for rec in history:
        val = _extract_metric(rec, metric_name)
        if val is not None:
            iters.append(rec.iteration_number)
            values.append(val)

    if not values:
        log.warning("plot_metric_history_no_data", metric=metric_name)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, f"No data for '{metric_name}'", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="grey")
        fig.tight_layout()
        return _save_figure(fig, save_path)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_facecolor("#1a1a2e")
    ax.plot(iters, values, marker="o", color=_ACCENT_BLUE, linewidth=1.5, markersize=5)
    ax.fill_between(iters, values, alpha=0.15, color=_ACCENT_BLUE)

    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel(metric_name, fontsize=10)
    ax.set_title(f"Metric History — {metric_name}", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return _save_figure(fig, save_path)


# ---------------------------------------------------------------------------
# 3. Radar / spider chart
# ---------------------------------------------------------------------------

def plot_comparison_radar(
    current: SimulationMetrics,
    targets: TargetConfig,
    save_path: Path | str = Path("radar.png"),
) -> Path:
    """Radar (spider) chart of normalised simulation metrics vs targets.

    Each axis is normalised so the target equals 1.0.  Values < 1 are
    better for lower-is-better metrics, and worse for higher-is-better.

    Args:
        current: Current simulation metrics.
        targets: Target configuration.
        save_path: Destination file path.

    Returns:
        The resolved *save_path*.
    """
    save_path = Path(save_path)

    # Collect comparable axes
    axes_info: list[tuple[str, float, float]] = []
    for attr in ["delay_ps", "dynamic_power_mw", "static_power_mw", "leakage_power_mw"]:
        val = getattr(current, attr, None)
        tgt = getattr(targets, attr, None)
        if val is not None and tgt is not None and tgt > 0:
            axes_info.append((attr, val, tgt))

    for attr in ["gain_db", "bandwidth_mhz", "phase_margin_deg", "slew_rate_vus"]:
        val = getattr(current, attr, None)
        tgt = getattr(targets, attr, None)
        if val is not None and tgt is not None and tgt > 0:
            axes_info.append((attr, val, tgt))

    if not axes_info:
        log.warning("radar_no_axes")
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, "No comparable metrics", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="grey")
        fig.tight_layout()
        return _save_figure(fig, save_path)

    labels = [a[0] for a in axes_info]
    current_norm = [a[1] / a[2] for a in axes_info]
    target_norm = [1.0] * len(axes_info)

    n = len(labels)
    angles = [i / n * 2 * math.pi for i in range(n)]
    angles += angles[:1]  # close polygon
    current_norm += current_norm[:1]
    target_norm += target_norm[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#0f0f23")
    ax.set_facecolor("#1a1a2e")

    ax.plot(angles, target_norm, color=_ACCENT_GREEN, linewidth=2, label="Target")
    ax.fill(angles, target_norm, color=_ACCENT_GREEN, alpha=0.1)

    ax.plot(angles, current_norm, color=_ACCENT_BLUE, linewidth=2, label="Current")
    ax.fill(angles, current_norm, color=_ACCENT_BLUE, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("Metrics vs Targets (normalised)", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1), fontsize=9)

    fig.tight_layout()
    return _save_figure(fig, save_path)


# ---------------------------------------------------------------------------
# 4. Convergence / improvement bar chart
# ---------------------------------------------------------------------------

def plot_convergence(
    history: list[IterationRecord],
    save_path: Path | str = Path("convergence.png"),
) -> Path:
    """Bar chart of ``improvement_pct`` across iterations.

    Args:
        history: List of iteration records.
        save_path: Destination file path.

    Returns:
        The resolved *save_path*.
    """
    save_path = Path(save_path)

    iters: list[int] = []
    improvements: list[float] = []

    for rec in history:
        if rec.comparison is not None:
            iters.append(rec.iteration_number)
            improvements.append(rec.comparison.improvement_pct)

    if not improvements:
        log.warning("convergence_no_data")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No comparison data yet", transform=ax.transAxes,
                ha="center", va="center", fontsize=14, color="grey")
        fig.tight_layout()
        return _save_figure(fig, save_path)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_facecolor("#1a1a2e")

    colors = [_ACCENT_GREEN if v >= 0 else _ACCENT_RED for v in improvements]
    ax.bar(iters, improvements, color=colors, edgecolor="white", linewidth=0.3, width=0.7)

    ax.axhline(0, color="white", linewidth=0.5)
    ax.set_xlabel("Iteration", fontsize=10)
    ax.set_ylabel("Improvement %", fontsize=10)
    ax.set_title("Convergence — Per-Iteration Improvement", fontsize=13, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.2)
    fig.tight_layout()
    return _save_figure(fig, save_path)


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _extract_metric(record: IterationRecord, name: str) -> float | None:
    """Try to extract *name* from waveform or simulation sub-models."""
    if record.waveform is not None:
        val = getattr(record.waveform, name, None)
        if val is not None:
            return float(val)
    if record.simulation is not None:
        val = getattr(record.simulation, name, None)
        if val is not None:
            return float(val)
    return None
