"""
JEDAI Test Fixtures

Shared pytest fixtures for all test modules.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.core.schemas import (
    ComparisonResult,
    DesignParameters,
    IterationRecord,
    LLMConfig,
    Recommendation,
    RootCauseReport,
    SimulationMetrics,
    TargetConfig,
    ThresholdConfig,
    WaveformMetrics,
)


# ---------------------------------------------------------------------------
# Waveform data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def good_clock_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean 100MHz clock waveform as numpy arrays."""
    freq = 100e6  # 100 MHz
    periods = 10
    points_per_period = 1000
    total_points = periods * points_per_period

    t = np.linspace(0, periods / freq, total_points, endpoint=False)
    period = 1.0 / freq
    rise_time = 50e-12  # 50ps
    v_high = 1.0
    v_low = 0.0

    voltage = np.zeros_like(t)
    for i in range(periods):
        t_start = i * period
        t_mid = t_start + period * 0.5

        # Rising edge (tanh transition)
        mask_rise = (t >= t_start) & (t < t_mid)
        t_rise_center = t_start + rise_time * 3
        voltage[mask_rise] = v_low + (v_high - v_low) * (
            0.5 + 0.5 * np.tanh((t[mask_rise] - t_rise_center) / (rise_time / 4))
        )

        # Falling edge
        mask_fall = (t >= t_mid) & (t < (i + 1) * period)
        t_fall_center = t_mid + rise_time * 3
        voltage[mask_fall] = v_high - (v_high - v_low) * (
            0.5 + 0.5 * np.tanh((t[mask_fall] - t_fall_center) / (rise_time / 4))
        )

    return t, voltage


@pytest.fixture
def bad_clock_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Generate a noisy 100MHz clock with jitter, overshoot, and duty cycle error."""
    freq = 100e6
    periods = 10
    points_per_period = 1000
    total_points = periods * points_per_period

    t = np.linspace(0, periods / freq, total_points, endpoint=False)
    period = 1.0 / freq
    rise_time = 120e-12  # slow edges

    voltage = np.zeros_like(t)
    for i in range(periods):
        t_start = i * period + np.random.normal(0, 0.5e-12)  # jitter
        t_mid = t_start + period * 0.55  # duty cycle error

        mask_rise = (t >= t_start) & (t < t_mid)
        t_rise_center = t_start + rise_time * 2
        voltage[mask_rise] = 0.5 + 0.5 * np.tanh(
            (t[mask_rise] - t_rise_center) / (rise_time / 4)
        )

        mask_fall = (t >= t_mid) & (t < (i + 1) * period)
        t_fall_center = t_mid + rise_time * 2
        voltage[mask_fall] = 1.0 - (
            0.5 + 0.5 * np.tanh((t[mask_fall] - t_fall_center) / (rise_time / 4))
        )

    # Add overshoot ringing
    voltage += 0.08 * np.sin(2 * np.pi * freq * 5 * t) * np.exp(-t * freq * 2)
    # Add noise
    voltage += np.random.normal(0, 0.01, total_points)

    return t, voltage


# ---------------------------------------------------------------------------
# Schema fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_waveform_metrics() -> WaveformMetrics:
    return WaveformMetrics(
        frequency_mhz=100.0,
        duty_cycle=0.50,
        rise_time_ps=50.0,
        fall_time_ps=50.0,
        jitter_ps=3.0,
        overshoot_pct=2.0,
        undershoot_pct=1.0,
        quality_score=92.0,
        is_valid=True,
    )


@pytest.fixture
def sample_simulation_metrics() -> SimulationMetrics:
    return SimulationMetrics(
        delay_ps=150.0,
        dynamic_power_mw=0.5,
        static_power_mw=0.01,
        leakage_power_mw=0.005,
        gain_db=20.0,
        bandwidth_mhz=500.0,
        phase_margin_deg=60.0,
        slew_rate_vus=1000.0,
    )


@pytest.fixture
def sample_design_params() -> DesignParameters:
    return DesignParameters(
        pmos_width_nm=180,
        nmos_width_nm=120,
        pmos_length_nm=45,
        nmos_length_nm=45,
        supply_voltage_v=1.0,
        load_capacitance_ff=10.0,
        num_stages=3,
        finger_count=1,
    )


@pytest.fixture
def sample_targets() -> TargetConfig:
    return TargetConfig(
        frequency_mhz=100.0,
        duty_cycle=0.50,
        rise_time_ps=50.0,
        fall_time_ps=50.0,
        jitter_ps=5.0,
        delay_ps=150.0,
        dynamic_power_mw=0.5,
    )


@pytest.fixture
def sample_thresholds() -> ThresholdConfig:
    return ThresholdConfig(
        min_improvement_pct=1.0,
        patience=3,
        max_iterations=20,
        min_quality_score=40,
    )


@pytest.fixture
def sample_root_cause() -> RootCauseReport:
    return RootCauseReport(
        summary="Delay exceeds target due to weak driver strength.",
        suspected_causes=["Weak driver strength (small W/L ratio)", "Excessive load capacitance"],
        severity="medium",
        affected_metrics=["delay_ps", "rise_time_ps"],
    )


@pytest.fixture
def sample_recommendation() -> Recommendation:
    return Recommendation(
        parameter="nmos_width_nm",
        current_value=120.0,
        recommended_value=180.0,
        reason="Increase NMOS width to reduce delay",
        confidence=0.8,
    )


@pytest.fixture
def sample_iteration_record(
    sample_waveform_metrics,
    sample_simulation_metrics,
    sample_design_params,
) -> IterationRecord:
    return IterationRecord(
        iteration_number=0,
        design_name="6T_inverter_chain",
        input_source="test",
        design_params=sample_design_params,
        waveform=sample_waveform_metrics,
        simulation=sample_simulation_metrics,
        status="passed",
    )


# ---------------------------------------------------------------------------
# File fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    """Provide a temporary directory."""
    return tmp_path


@pytest.fixture
def sample_waveform_json(tmp_path: Path, good_clock_arrays) -> Path:
    """Create a temporary waveform JSON file."""
    t, v = good_clock_arrays
    data = {
        "time_s": t.tolist(),
        "voltage_v": v.tolist(),
        "label": "test_clock",
    }
    path = tmp_path / "waveform.json"
    with open(path, "w") as f:
        json.dump(data, f)
    return path


@pytest.fixture
def sample_simulation_csv(tmp_path: Path) -> Path:
    """Create a temporary simulation results CSV file."""
    csv_content = "delay_ps,dynamic_power_mw,static_power_mw,leakage_power_mw,gain_db,bandwidth_mhz,phase_margin_deg,slew_rate_vus\n150.0,0.5,0.01,0.005,20.0,500.0,60.0,1000.0\n"
    path = tmp_path / "simulation_results.csv"
    with open(path, "w", encoding="utf-8") as f:
        f.write(csv_content)
    return path


@pytest.fixture
def sample_db_path(tmp_path: Path) -> Path:
    """Provide a temporary database path."""
    return tmp_path / "test.db"
