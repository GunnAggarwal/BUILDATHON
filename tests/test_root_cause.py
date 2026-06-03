"""
Tests for root-cause analysis agent.
"""

from __future__ import annotations

import pytest

from src.agents.root_cause_agent import RootCauseAgent
from src.core.schemas import (
    DesignParameters,
    SimulationMetrics,
    TargetConfig,
    WaveformMetrics,
)


class TestRootCauseAgent:
    @pytest.fixture
    def agent(self, sample_targets):
        return RootCauseAgent(targets=sample_targets)

    def test_weak_driver_diagnosis(self, agent):
        """High delay should diagnose weak driver."""
        waveform = WaveformMetrics(
            frequency_mhz=100, duty_cycle=0.5,
            rise_time_ps=120, fall_time_ps=110,
            jitter_ps=5, overshoot_pct=2, undershoot_pct=1,
        )
        simulation = SimulationMetrics(
            delay_ps=350,  # >> 150 target
            dynamic_power_mw=0.15,
        )
        params = DesignParameters(pmos_width_nm=90, nmos_width_nm=90)

        report = agent.diagnose(waveform, simulation, params)
        assert any("driver" in c.lower() or "w/l" in c.lower() for c in report.suspected_causes)
        assert report.severity in ("medium", "high", "critical")

    def test_power_heavy_diagnosis(self, agent):
        """High power should diagnose oversized transistors."""
        waveform = WaveformMetrics(
            frequency_mhz=100, duty_cycle=0.5,
            rise_time_ps=30, fall_time_ps=30,
            jitter_ps=2, overshoot_pct=1, undershoot_pct=0.5,
        )
        simulation = SimulationMetrics(
            delay_ps=80,
            dynamic_power_mw=2.5,  # >> 0.5 target
        )
        params = DesignParameters(pmos_width_nm=2000, nmos_width_nm=1500)

        report = agent.diagnose(waveform, simulation, params)
        assert any("width" in c.lower() or "oversized" in c.lower() or "size" in c.lower()
                    for c in report.suspected_causes)

    def test_good_design_low_severity(self, agent, sample_waveform_metrics, sample_simulation_metrics, sample_design_params):
        """A design meeting targets should have low severity."""
        report = agent.diagnose(sample_waveform_metrics, sample_simulation_metrics, sample_design_params)
        assert report.severity == "low"

    def test_duty_cycle_imbalance(self, agent):
        """Bad duty cycle should diagnose PMOS/NMOS imbalance."""
        waveform = WaveformMetrics(
            frequency_mhz=100, duty_cycle=0.65,
            rise_time_ps=50, fall_time_ps=50,
            jitter_ps=3, overshoot_pct=2, undershoot_pct=1,
        )
        simulation = SimulationMetrics(delay_ps=150, dynamic_power_mw=0.5)

        report = agent.diagnose(waveform, simulation)
        assert any("pmos" in c.lower() or "nmos" in c.lower() or "imbalance" in c.lower()
                    for c in report.suspected_causes)
