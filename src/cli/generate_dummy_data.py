"""
JEDAI — Generate Dummy / Synthetic Data

Click command that creates six realistic IC test scenarios under
``data/synthetic/``.  Each scenario produces:

* ``waveform.json``          — WaveformData (1000+ sample points)
* ``simulation_results.csv`` — CSV with simulation metric columns
* ``design_params.json``     — DesignParameters as JSON
* ``iteration_history.json`` — list of past IterationRecord objects

The waveform generator builds clock signals with numpy using:
  - tanh-shaped rise/fall transitions
  - additive Gaussian cycle-to-cycle jitter
  - damped-sinusoid ringing for overshoot/undershoot
"""

from __future__ import annotations

import csv
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
import numpy as np

from src.core.constants import SYNTHETIC_DIR
from src.core.schemas import (
    ComparisonResult,
    DesignParameters,
    IterationRecord,
    Recommendation,
    RootCauseReport,
    SimulationMetrics,
    WaveformData,
    WaveformMetrics,
)
from src.utils.file_io import save_json, ensure_dir
from src.utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Waveform synthesis helpers
# ---------------------------------------------------------------------------

def _generate_clock_waveform(
    frequency_mhz: float = 100.0,
    duty_cycle: float = 0.50,
    rise_time_ps: float = 30.0,
    fall_time_ps: float = 30.0,
    jitter_ps: float = 2.0,
    overshoot_pct: float = 0.0,
    undershoot_pct: float = 0.0,
    supply_v: float = 1.0,
    num_periods: int = 10,
    points_per_period: int = 1000,
    seed: int = 42,
) -> tuple[list[float], list[float]]:
    """Synthesise a clock waveform with realistic impairments.

    Returns (time_s, voltage_v) as Python lists of floats.

    The algorithm:
    1. Create an ideal square wave at the requested frequency / duty-cycle.
    2. Replace the sharp edges with ``tanh`` transitions whose 10-90%
       width matches *rise_time_ps* and *fall_time_ps*.
    3. Add cycle-to-cycle Gaussian jitter by randomly perturbing each
       edge position.
    4. Superimpose a damped-sinusoid ringing after each edge to model
       overshoot / undershoot.
    """
    rng = np.random.default_rng(seed)

    period_s = 1.0 / (frequency_mhz * 1e6)          # one period in seconds
    total_time = num_periods * period_s
    n_points = num_periods * points_per_period
    dt = total_time / n_points

    time = np.linspace(0.0, total_time, n_points, endpoint=False)
    voltage = np.zeros(n_points, dtype=np.float64)

    # --- build edge list (rising / falling) with jitter ----------------
    edges: list[tuple[float, str]] = []               # (time_s, "rise"|"fall")
    for k in range(num_periods):
        t_start = k * period_s
        rise_t = t_start + rng.normal(0, jitter_ps * 1e-12)
        fall_t = t_start + duty_cycle * period_s + rng.normal(0, jitter_ps * 1e-12)
        edges.append((rise_t, "rise"))
        edges.append((fall_t, "fall"))
    # terminal falling edge
    edges.append((num_periods * period_s, "fall"))

    # --- tanh transition helper ----------------------------------------
    # tanh goes from ~ -1 to +1 over argument range [-3, 3].
    # For a 10%-90% rise time of *rt*, the 10%-90% excursion of
    # 0.5*(1+tanh(x)) spans x in [-1.472, 1.472], so scale = rt/(2*1.472).
    def _tanh_scale(rise_time_s: float) -> float:
        return max(rise_time_s / (2.0 * 1.472), dt)

    rise_scale = _tanh_scale(rise_time_ps * 1e-12)
    fall_scale = _tanh_scale(fall_time_ps * 1e-12)

    # --- compose voltage from edges -----------------------------------
    # Start low
    voltage[:] = 0.0
    for edge_time, kind in edges:
        if kind == "rise":
            voltage += supply_v * 0.5 * (1.0 + np.tanh((time - edge_time) / rise_scale))
        else:
            voltage -= supply_v * 0.5 * (1.0 + np.tanh((time - edge_time) / fall_scale))

    # Clip to reasonable range (before adding ringing)
    voltage = np.clip(voltage, -0.2 * supply_v, 1.3 * supply_v)

    # --- add ringing (damped sinusoid after each edge) -----------------
    if overshoot_pct > 0 or undershoot_pct > 0:
        ring_freq = 5e9   # 5 GHz ringing frequency
        decay_tau = 40e-12  # 40 ps decay constant

        for edge_time, kind in edges:
            mask = time >= edge_time
            dt_edge = time[mask] - edge_time
            ring = np.exp(-dt_edge / decay_tau) * np.sin(2 * np.pi * ring_freq * dt_edge)

            if kind == "rise":
                amplitude = supply_v * (overshoot_pct / 100.0) * 0.8
            else:
                amplitude = supply_v * (undershoot_pct / 100.0) * 0.8

            voltage[mask] += amplitude * ring

    # Small amount of broadband noise
    voltage += rng.normal(0, supply_v * 0.002, n_points)

    sample_rate = 1.0 / dt
    return time.tolist(), voltage.tolist(), sample_rate


# ---------------------------------------------------------------------------
# CSV writer helper
# ---------------------------------------------------------------------------

def _write_simulation_csv(path: Path, sim: SimulationMetrics) -> None:
    """Write a single-row simulation-results CSV."""
    field_map = {
        "Delay (ps)": sim.delay_ps,
        "Dynamic Power (mW)": sim.dynamic_power_mw,
        "Static Power (mW)": sim.static_power_mw,
        "Leakage Power (mW)": sim.leakage_power_mw,
        "Gain (dB)": sim.gain_db,
        "Bandwidth (MHz)": sim.bandwidth_mhz,
        "Phase Margin (deg)": sim.phase_margin_deg,
        "Slew Rate (V/us)": sim.slew_rate_vus,
    }
    ensure_dir(path.parent)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(list(field_map.keys()))
        writer.writerow([
            "" if v is None else str(v) for v in field_map.values()
        ])


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

def _ts() -> str:
    """UTC ISO timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _scenario_perfect_clock() -> dict[str, Any]:
    """Clean 100 MHz clock — baseline/golden scenario."""
    name = "perfect_clock"

    design = DesignParameters(
        pmos_width_nm=180, nmos_width_nm=120,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=10.0,
        num_stages=3, finger_count=1,
    )
    sim = SimulationMetrics(
        delay_ps=120, dynamic_power_mw=0.4,
        static_power_mw=0.005, leakage_power_mw=0.002,
        gain_db=22.0, bandwidth_mhz=500.0,
        phase_margin_deg=65.0, slew_rate_vus=800.0,
    )
    waveform_metrics = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.50,
        rise_time_ps=30.0, fall_time_ps=30.0,
        jitter_ps=2.0, overshoot_pct=0.5, undershoot_pct=0.3,
        quality_score=95.0, is_valid=True,
    )

    time_s, voltage_v, sr = _generate_clock_waveform(
        frequency_mhz=100, duty_cycle=0.50,
        rise_time_ps=30, fall_time_ps=30,
        jitter_ps=2.0, overshoot_pct=0, undershoot_pct=0,
        supply_v=1.0, seed=1,
    )

    history = [
        IterationRecord(
            iteration_number=0, timestamp=_ts(),
            design_name="6T_inverter_chain", input_source="synthetic",
            design_params=design, waveform=waveform_metrics, simulation=sim,
            status="passed", converged=True,
            stop_reason="all_targets_met",
            notes="Golden baseline — all targets met on first pass.",
        ),
    ]
    return dict(
        name=name, design=design, sim=sim,
        waveform_data=WaveformData(time_s=time_s, voltage_v=voltage_v, sample_rate_hz=sr, label="clock_out"),
        history=history,
    )


def _scenario_jittery_clock() -> dict[str, Any]:
    name = "jittery_clock"

    design = DesignParameters(
        pmos_width_nm=180, nmos_width_nm=120,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=0.85, load_capacitance_ff=10.0,
        num_stages=3, finger_count=1,
    )
    sim = SimulationMetrics(
        delay_ps=180, dynamic_power_mw=0.35,
        static_power_mw=0.008, leakage_power_mw=0.004,
        gain_db=18.0, bandwidth_mhz=400.0,
        phase_margin_deg=50.0, slew_rate_vus=600.0,
    )
    waveform_metrics = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.55,
        rise_time_ps=45.0, fall_time_ps=48.0,
        jitter_ps=25.0, overshoot_pct=10.0, undershoot_pct=4.0,
        quality_score=52.0, is_valid=True,
    )

    time_s, voltage_v, sr = _generate_clock_waveform(
        frequency_mhz=100, duty_cycle=0.55,
        rise_time_ps=45, fall_time_ps=48,
        jitter_ps=25.0, overshoot_pct=10.0, undershoot_pct=4.0,
        supply_v=0.85, seed=2,
    )

    root_cause = RootCauseReport(
        summary="High cycle-to-cycle jitter caused by reduced supply voltage headroom and resulting noise sensitivity.",
        suspected_causes=[
            "Reduced Vdd (0.85 V) lowers noise margin",
            "Power supply noise coupling",
            "Asymmetric duty cycle indicates pull-up/pull-down imbalance",
        ],
        severity="high",
        affected_metrics=["jitter_ps", "overshoot_pct", "duty_cycle"],
    )
    recs = [
        Recommendation(
            parameter="supply_voltage_v", current_value=0.85,
            recommended_value=1.0, reason="Restore nominal supply to increase noise margin",
            confidence=0.9, expected_impact="Reduce jitter by ~60%",
        ),
        Recommendation(
            parameter="pmos_width_nm", current_value=180,
            recommended_value=200, reason="Strengthen pull-up to correct duty-cycle asymmetry",
            confidence=0.7, expected_impact="Duty cycle closer to 50%",
        ),
    ]
    history = [
        IterationRecord(
            iteration_number=0, timestamp=_ts(),
            design_name="6T_inverter_chain", input_source="synthetic",
            design_params=design, waveform=waveform_metrics, simulation=sim,
            root_cause=root_cause, recommendations=recs,
            status="failed", converged=False,
            notes="Jitter and overshoot exceed targets.",
        ),
    ]
    return dict(
        name=name, design=design, sim=sim,
        waveform_data=WaveformData(time_s=time_s, voltage_v=voltage_v, sample_rate_hz=sr, label="clock_out"),
        history=history,
    )


def _scenario_weak_driver() -> dict[str, Any]:
    name = "weak_driver"

    design = DesignParameters(
        pmos_width_nm=90, nmos_width_nm=90,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=50.0,
        num_stages=3, finger_count=1,
    )
    sim = SimulationMetrics(
        delay_ps=350, dynamic_power_mw=0.15,
        static_power_mw=0.003, leakage_power_mw=0.001,
        gain_db=15.0, bandwidth_mhz=200.0,
        phase_margin_deg=70.0, slew_rate_vus=250.0,
    )
    waveform_metrics = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.48,
        rise_time_ps=120.0, fall_time_ps=115.0,
        jitter_ps=8.0, overshoot_pct=1.0, undershoot_pct=0.5,
        quality_score=40.0, is_valid=True,
    )

    time_s, voltage_v, sr = _generate_clock_waveform(
        frequency_mhz=100, duty_cycle=0.48,
        rise_time_ps=120, fall_time_ps=115,
        jitter_ps=8.0, overshoot_pct=1.0, undershoot_pct=0.5,
        supply_v=1.0, seed=3,
    )

    root_cause = RootCauseReport(
        summary="Very slow edge rates and large delay caused by undersized driver transistors "
                "unable to charge a 50 fF load capacitance.",
        suspected_causes=[
            "PMOS/NMOS widths (90 nm) too small for 50 fF load",
            "High RC time constant at output node",
            "Possible timing violations at 100 MHz",
        ],
        severity="critical",
        affected_metrics=["rise_time_ps", "fall_time_ps", "delay_ps"],
    )
    recs = [
        Recommendation(
            parameter="pmos_width_nm", current_value=90,
            recommended_value=360, reason="Quadruple PMOS width to improve rise time",
            confidence=0.95, expected_impact="Rise time ≈ 30-40 ps",
        ),
        Recommendation(
            parameter="nmos_width_nm", current_value=90,
            recommended_value=240, reason="Increase NMOS width proportionally for balanced edges",
            confidence=0.90, expected_impact="Fall time ≈ 30-40 ps",
        ),
        Recommendation(
            parameter="finger_count", current_value=1,
            recommended_value=2, reason="Multi-finger layout reduces effective resistance",
            confidence=0.6, expected_impact="Additional 15% edge improvement",
        ),
    ]
    history = [
        IterationRecord(
            iteration_number=0, timestamp=_ts(),
            design_name="6T_inverter_chain", input_source="synthetic",
            design_params=design, waveform=waveform_metrics, simulation=sim,
            root_cause=root_cause, recommendations=recs,
            status="failed", converged=False,
            notes="Driver too weak for the load capacitance.",
        ),
    ]
    return dict(
        name=name, design=design, sim=sim,
        waveform_data=WaveformData(time_s=time_s, voltage_v=voltage_v, sample_rate_hz=sr, label="clock_out"),
        history=history,
    )


def _scenario_power_heavy() -> dict[str, Any]:
    name = "power_heavy"

    design = DesignParameters(
        pmos_width_nm=2000, nmos_width_nm=1500,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=10.0,
        num_stages=3, finger_count=4,
    )
    sim = SimulationMetrics(
        delay_ps=80, dynamic_power_mw=2.5,
        static_power_mw=0.05, leakage_power_mw=0.03,
        gain_db=30.0, bandwidth_mhz=800.0,
        phase_margin_deg=55.0, slew_rate_vus=2000.0,
    )
    waveform_metrics = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.50,
        rise_time_ps=12.0, fall_time_ps=10.0,
        jitter_ps=1.5, overshoot_pct=3.0, undershoot_pct=2.5,
        quality_score=72.0, is_valid=True,
    )

    time_s, voltage_v, sr = _generate_clock_waveform(
        frequency_mhz=100, duty_cycle=0.50,
        rise_time_ps=12, fall_time_ps=10,
        jitter_ps=1.5, overshoot_pct=3.0, undershoot_pct=2.5,
        supply_v=1.0, seed=4,
    )

    root_cause = RootCauseReport(
        summary="Excessive dynamic power (2.5 mW) caused by dramatically oversized transistors. "
                "Speed is excellent but power budget is 5× over target.",
        suspected_causes=[
            "PMOS width (2000 nm) and NMOS width (1500 nm) far exceed minimum required",
            "Finger count of 4 further multiplies effective W",
            "Large gate capacitances cause high switching energy",
        ],
        severity="high",
        affected_metrics=["dynamic_power_mw"],
    )
    recs = [
        Recommendation(
            parameter="pmos_width_nm", current_value=2000,
            recommended_value=360, reason="Reduce PMOS width — current size is 11× minimum needed",
            confidence=0.92, expected_impact="Power reduction to ~0.5 mW",
        ),
        Recommendation(
            parameter="nmos_width_nm", current_value=1500,
            recommended_value=240, reason="Proportionally reduce NMOS width",
            confidence=0.90, expected_impact="Balanced power/delay tradeoff",
        ),
        Recommendation(
            parameter="finger_count", current_value=4,
            recommended_value=1, reason="Single finger sufficient for 10 fF load",
            confidence=0.85, expected_impact="Further 20% power savings",
        ),
    ]
    history = [
        IterationRecord(
            iteration_number=0, timestamp=_ts(),
            design_name="6T_inverter_chain", input_source="synthetic",
            design_params=design, waveform=waveform_metrics, simulation=sim,
            root_cause=root_cause, recommendations=recs,
            status="failed", converged=False,
            notes="Oversized design — excellent speed but unacceptable power.",
        ),
    ]
    return dict(
        name=name, design=design, sim=sim,
        waveform_data=WaveformData(time_s=time_s, voltage_v=voltage_v, sample_rate_hz=sr, label="clock_out"),
        history=history,
    )


def _scenario_tradeoff_case() -> dict[str, Any]:
    """Delay improved (250 → 180 ps) but power worsened (0.3 → 0.8 mW)."""
    name = "tradeoff_case"

    # --- Iteration 0 (initial) ----------------------------------------
    design_0 = DesignParameters(
        pmos_width_nm=150, nmos_width_nm=100,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=0.9, load_capacitance_ff=15.0,
        num_stages=3, finger_count=1,
    )
    sim_0 = SimulationMetrics(
        delay_ps=250, dynamic_power_mw=0.3,
        static_power_mw=0.005, leakage_power_mw=0.002,
    )
    wm_0 = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.50,
        rise_time_ps=65.0, fall_time_ps=60.0,
        jitter_ps=10.0, overshoot_pct=2.0, undershoot_pct=1.0,
        quality_score=60.0, is_valid=True,
    )
    rec_0 = [
        Recommendation(
            parameter="pmos_width_nm", current_value=150,
            recommended_value=300, reason="Increase PMOS width to reduce delay",
            confidence=0.85, expected_impact="Delay < 200 ps",
        ),
        Recommendation(
            parameter="nmos_width_nm", current_value=100,
            recommended_value=200, reason="Proportional NMOS scaling",
            confidence=0.80, expected_impact="Balanced edges",
        ),
    ]
    iter_0 = IterationRecord(
        iteration_number=0, timestamp=_ts(),
        design_name="6T_inverter_chain", input_source="synthetic",
        design_params=design_0, waveform=wm_0, simulation=sim_0,
        recommendations=rec_0,
        status="failed", converged=False,
        notes="Initial iteration — delay too high.",
    )

    # --- Iteration 1 (delay better, power worse) ----------------------
    design_1 = DesignParameters(
        pmos_width_nm=300, nmos_width_nm=200,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=0.9, load_capacitance_ff=15.0,
        num_stages=3, finger_count=1,
    )
    sim_1 = SimulationMetrics(
        delay_ps=180, dynamic_power_mw=0.8,
        static_power_mw=0.01, leakage_power_mw=0.005,
    )
    wm_1 = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.51,
        rise_time_ps=35.0, fall_time_ps=33.0,
        jitter_ps=6.0, overshoot_pct=4.0, undershoot_pct=2.0,
        quality_score=70.0, is_valid=True,
    )
    comparison_1 = ComparisonResult(
        delta_delay_ps=-70.0, delta_power_mw=0.5,
        delta_area_pct=50.0, improvement_pct=15.0,
        metric_deltas={"delay_ps": -70.0, "dynamic_power_mw": 0.5},
        regressions=["dynamic_power_mw"],
        improvements=["delay_ps", "rise_time_ps", "fall_time_ps"],
    )
    root_cause_1 = RootCauseReport(
        summary="Delay improved significantly but doubling transistor widths caused "
                "proportional increase in switching power.",
        suspected_causes=[
            "Doubled transistor widths increased gate capacitance and switching energy",
            "Power increase is expected and proportional to width increase",
        ],
        severity="medium",
        affected_metrics=["dynamic_power_mw"],
    )
    iter_1 = IterationRecord(
        iteration_number=1, timestamp=_ts(),
        design_name="6T_inverter_chain", input_source="synthetic",
        design_params=design_1, waveform=wm_1, simulation=sim_1,
        comparison=comparison_1, root_cause=root_cause_1,
        recommendations=[
            Recommendation(
                parameter="supply_voltage_v", current_value=0.9,
                recommended_value=0.85, reason="Reduce Vdd to lower dynamic power (P ∝ V²)",
                confidence=0.75, expected_impact="~15% power reduction",
            ),
        ],
        status="running", converged=False,
        notes="Tradeoff: delay improved 28% but power increased 167%.",
    )

    # Final design/sim is iteration 1's values
    time_s, voltage_v, sr = _generate_clock_waveform(
        frequency_mhz=100, duty_cycle=0.51,
        rise_time_ps=35, fall_time_ps=33,
        jitter_ps=6.0, overshoot_pct=4.0, undershoot_pct=2.0,
        supply_v=0.9, seed=5,
    )

    return dict(
        name=name, design=design_1, sim=sim_1,
        waveform_data=WaveformData(time_s=time_s, voltage_v=voltage_v, sample_rate_hz=sr, label="clock_out"),
        history=[iter_0, iter_1],
    )


def _scenario_near_convergence() -> dict[str, Any]:
    """Three iterations with decreasing improvement (5% → 2% → 0.5%)."""
    name = "near_convergence"

    # --- Iteration 0 ---------------------------------------------------
    design_0 = DesignParameters(
        pmos_width_nm=200, nmos_width_nm=140,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=10.0,
        num_stages=3, finger_count=1,
    )
    sim_0 = SimulationMetrics(
        delay_ps=160, dynamic_power_mw=0.50,
        static_power_mw=0.006, leakage_power_mw=0.003,
        gain_db=21.0, bandwidth_mhz=480.0,
    )
    wm_0 = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.49,
        rise_time_ps=38.0, fall_time_ps=36.0,
        jitter_ps=5.0, overshoot_pct=2.0, undershoot_pct=1.0,
        quality_score=78.0, is_valid=True,
    )
    iter_0 = IterationRecord(
        iteration_number=0, timestamp=_ts(),
        design_name="6T_inverter_chain", input_source="synthetic",
        design_params=design_0, waveform=wm_0, simulation=sim_0,
        status="running", converged=False,
        notes="Initial near-optimal design.",
        recommendations=[
            Recommendation(
                parameter="pmos_width_nm", current_value=200,
                recommended_value=210, reason="Minor width increase for small delay improvement",
                confidence=0.70, expected_impact="~5% improvement",
            ),
        ],
    )

    # --- Iteration 1 (5% improvement) ----------------------------------
    design_1 = DesignParameters(
        pmos_width_nm=210, nmos_width_nm=145,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=10.0,
        num_stages=3, finger_count=1,
    )
    sim_1 = SimulationMetrics(
        delay_ps=152, dynamic_power_mw=0.52,
        static_power_mw=0.006, leakage_power_mw=0.003,
        gain_db=21.5, bandwidth_mhz=490.0,
    )
    wm_1 = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.50,
        rise_time_ps=35.0, fall_time_ps=34.0,
        jitter_ps=4.5, overshoot_pct=1.8, undershoot_pct=0.9,
        quality_score=82.0, is_valid=True,
    )
    comp_1 = ComparisonResult(
        delta_delay_ps=-8.0, delta_power_mw=0.02,
        improvement_pct=5.0,
        metric_deltas={"delay_ps": -8.0, "dynamic_power_mw": 0.02},
        improvements=["delay_ps", "jitter_ps"],
        regressions=["dynamic_power_mw"],
    )
    iter_1 = IterationRecord(
        iteration_number=1, timestamp=_ts(),
        design_name="6T_inverter_chain", input_source="synthetic",
        design_params=design_1, waveform=wm_1, simulation=sim_1,
        comparison=comp_1, status="running", converged=False,
        notes="5% overall improvement.",
        recommendations=[
            Recommendation(
                parameter="nmos_width_nm", current_value=145,
                recommended_value=148, reason="Fine-tune NMOS width",
                confidence=0.60, expected_impact="~2% improvement",
            ),
        ],
    )

    # --- Iteration 2 (2% improvement) ----------------------------------
    design_2 = DesignParameters(
        pmos_width_nm=210, nmos_width_nm=148,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=10.0,
        num_stages=3, finger_count=1,
    )
    sim_2 = SimulationMetrics(
        delay_ps=149, dynamic_power_mw=0.53,
        static_power_mw=0.006, leakage_power_mw=0.003,
        gain_db=21.6, bandwidth_mhz=492.0,
    )
    wm_2 = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.50,
        rise_time_ps=34.0, fall_time_ps=33.0,
        jitter_ps=4.2, overshoot_pct=1.6, undershoot_pct=0.8,
        quality_score=85.0, is_valid=True,
    )
    comp_2 = ComparisonResult(
        delta_delay_ps=-3.0, delta_power_mw=0.01,
        improvement_pct=2.0,
        metric_deltas={"delay_ps": -3.0, "dynamic_power_mw": 0.01},
        improvements=["delay_ps"],
        regressions=["dynamic_power_mw"],
    )
    iter_2 = IterationRecord(
        iteration_number=2, timestamp=_ts(),
        design_name="6T_inverter_chain", input_source="synthetic",
        design_params=design_2, waveform=wm_2, simulation=sim_2,
        comparison=comp_2, status="running", converged=False,
        notes="2% improvement — approaching convergence.",
        recommendations=[
            Recommendation(
                parameter="pmos_width_nm", current_value=210,
                recommended_value=212, reason="Marginal width tweak",
                confidence=0.45, expected_impact="<1% improvement",
            ),
        ],
    )

    # --- Iteration 3 (0.5% — converged) --------------------------------
    design_3 = DesignParameters(
        pmos_width_nm=212, nmos_width_nm=148,
        pmos_length_nm=45, nmos_length_nm=45,
        supply_voltage_v=1.0, load_capacitance_ff=10.0,
        num_stages=3, finger_count=1,
    )
    sim_3 = SimulationMetrics(
        delay_ps=148, dynamic_power_mw=0.535,
        static_power_mw=0.006, leakage_power_mw=0.003,
        gain_db=21.7, bandwidth_mhz=493.0,
    )
    wm_3 = WaveformMetrics(
        frequency_mhz=100.0, duty_cycle=0.50,
        rise_time_ps=33.5, fall_time_ps=32.5,
        jitter_ps=4.1, overshoot_pct=1.5, undershoot_pct=0.8,
        quality_score=86.0, is_valid=True,
    )
    comp_3 = ComparisonResult(
        delta_delay_ps=-1.0, delta_power_mw=0.005,
        improvement_pct=0.5,
        metric_deltas={"delay_ps": -1.0, "dynamic_power_mw": 0.005},
        improvements=["delay_ps"],
        regressions=[],
    )
    iter_3 = IterationRecord(
        iteration_number=3, timestamp=_ts(),
        design_name="6T_inverter_chain", input_source="synthetic",
        design_params=design_3, waveform=wm_3, simulation=sim_3,
        comparison=comp_3,
        status="converged", converged=True,
        stop_reason="improvement_stalled",
        notes="0.5% improvement — below threshold, converged.",
    )

    # Waveform for the final iteration
    time_s, voltage_v, sr = _generate_clock_waveform(
        frequency_mhz=100, duty_cycle=0.50,
        rise_time_ps=33.5, fall_time_ps=32.5,
        jitter_ps=4.1, overshoot_pct=1.5, undershoot_pct=0.8,
        supply_v=1.0, seed=6,
    )

    return dict(
        name=name, design=design_3, sim=sim_3,
        waveform_data=WaveformData(time_s=time_s, voltage_v=voltage_v, sample_rate_hz=sr, label="clock_out"),
        history=[iter_0, iter_1, iter_2, iter_3],
    )


# ---------------------------------------------------------------------------
# Main Click command
# ---------------------------------------------------------------------------

ALL_SCENARIOS = [
    _scenario_perfect_clock,
    _scenario_jittery_clock,
    _scenario_weak_driver,
    _scenario_power_heavy,
    _scenario_tradeoff_case,
    _scenario_near_convergence,
]


def generate_all_scenarios(output_dir: Path, scenario: str = "all") -> None:
    scenario_map: dict[str, Any] = {
        "perfect_clock": _scenario_perfect_clock,
        "jittery_clock": _scenario_jittery_clock,
        "weak_driver": _scenario_weak_driver,
        "power_heavy": _scenario_power_heavy,
        "tradeoff_case": _scenario_tradeoff_case,
        "near_convergence": _scenario_near_convergence,
    }

    if scenario == "all":
        to_generate = list(scenario_map.items())
    else:
        to_generate = [(scenario, scenario_map[scenario])]

    click.echo(f"Generating {len(to_generate)} scenario(s) in {output_dir}")

    for name, builder_fn in to_generate:
        click.echo(f"  → {name} ...", nl=False)

        data = builder_fn()
        scenario_dir = ensure_dir(output_dir / data["name"])

        # 1. waveform.json
        waveform_data: WaveformData = data["waveform_data"]
        save_json(waveform_data.model_dump(), scenario_dir / "waveform.json")

        # 2. simulation_results.csv
        sim: SimulationMetrics = data["sim"]
        _write_simulation_csv(scenario_dir / "simulation_results.csv", sim)

        # 3. design_params.json
        design: DesignParameters = data["design"]
        save_json(design.model_dump(), scenario_dir / "design_params.json")

        # 4. iteration_history.json
        history: list[IterationRecord] = data["history"]
        save_json(
            [rec.model_dump() for rec in history],
            scenario_dir / "iteration_history.json",
        )

        click.echo(" done")
        log.info(
            "scenario_generated",
            scenario=name,
            path=str(scenario_dir),
            waveform_points=len(waveform_data.time_s),
            history_entries=len(history),
        )

@click.command("generate-dummy-data")
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False),
    default=None,
    help="Override output directory (default: data/synthetic/).",
)
@click.option(
    "--scenario",
    type=click.Choice(
        ["all", "perfect_clock", "jittery_clock", "weak_driver",
         "power_heavy", "tradeoff_case", "near_convergence"],
        case_sensitive=False,
    ),
    default="all",
    help="Generate a specific scenario or all.",
)
def generate_dummy_data(output_dir: str | None, scenario: str) -> None:
    """Generate synthetic IC test data for the JEDAI pipeline.

    Creates 6 realistic scenarios under data/synthetic/, each with
    waveform JSON, simulation CSV, design parameters, and iteration
    history files.
    """
    base_dir = Path(output_dir) if output_dir else SYNTHETIC_DIR
    generate_all_scenarios(base_dir, scenario)


# Allow running directly: python -m src.cli.generate_dummy_data
if __name__ == "__main__":
    generate_dummy_data()
