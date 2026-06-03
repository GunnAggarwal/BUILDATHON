"""
Tests for recommendation generation and validation.
"""

from __future__ import annotations

import pytest

from src.agents.llm_optimization_agent import LLMOptimizationAgent
from src.core.schemas import (
    DesignParameters,
    LLMConfig,
    RootCauseReport,
    SimulationMetrics,
    TargetConfig,
    WaveformMetrics,
)


class TestLLMOptimizationAgent:
    @pytest.fixture
    def agent(self):
        """Create agent with no API key so it falls back to rule-based."""
        return LLMOptimizationAgent(config=LLMConfig(), api_key=None)

    def test_rule_based_fallback(self, agent, sample_targets):
        """Without an API key, should use rule-based recommendations."""
        waveform = WaveformMetrics(
            frequency_mhz=100, duty_cycle=0.5,
            rise_time_ps=120, fall_time_ps=110,
            jitter_ps=5, overshoot_pct=2, undershoot_pct=1,
        )
        simulation = SimulationMetrics(delay_ps=350, dynamic_power_mw=0.15)
        root_cause = RootCauseReport(
            summary="Weak driver.",
            suspected_causes=["Weak driver strength"],
            severity="high",
        )
        params = DesignParameters(pmos_width_nm=90, nmos_width_nm=90)

        recommendations = agent.recommend(
            waveform=waveform,
            simulation=simulation,
            root_cause=root_cause,
            params=params,
            targets=sample_targets,
        )

        assert len(recommendations) > 0
        for r in recommendations:
            assert 0 <= r.confidence <= 1
            assert r.parameter is not None
            assert r.reason is not None

    def test_power_reduction_recommendations(self, agent, sample_targets):
        """When power is too high, should recommend reducing widths."""
        waveform = WaveformMetrics(
            frequency_mhz=100, duty_cycle=0.5,
            rise_time_ps=30, fall_time_ps=30,
            jitter_ps=2, overshoot_pct=1, undershoot_pct=0.5,
        )
        simulation = SimulationMetrics(delay_ps=80, dynamic_power_mw=2.5)
        root_cause = RootCauseReport(
            summary="Power too high.",
            suspected_causes=["Oversized transistors"],
            severity="high",
        )
        params = DesignParameters(pmos_width_nm=2000, nmos_width_nm=1500)

        recommendations = agent.recommend(
            waveform=waveform,
            simulation=simulation,
            root_cause=root_cause,
            params=params,
            targets=sample_targets,
        )

        assert len(recommendations) > 0
        # At least one recommendation should reduce a width
        width_recs = [
            r for r in recommendations
            if "width" in r.parameter and r.recommended_value < r.current_value
        ]
        assert len(width_recs) > 0

    def test_recommendations_have_valid_structure(self, agent, sample_targets):
        """All recommendations should be well-formed."""
        waveform = WaveformMetrics(
            frequency_mhz=100, duty_cycle=0.5,
            rise_time_ps=80, fall_time_ps=80,
            jitter_ps=10, overshoot_pct=5, undershoot_pct=3,
        )
        simulation = SimulationMetrics(delay_ps=250, dynamic_power_mw=0.8)
        root_cause = RootCauseReport(
            summary="Multiple issues.",
            suspected_causes=["Slow edges", "High jitter"],
            severity="medium",
        )
        params = DesignParameters(pmos_width_nm=150, nmos_width_nm=100)

        recommendations = agent.recommend(
            waveform=waveform,
            simulation=simulation,
            root_cause=root_cause,
            params=params,
            targets=sample_targets,
        )

        for r in recommendations:
            assert isinstance(r.parameter, str)
            assert isinstance(r.current_value, (int, float))
            assert isinstance(r.recommended_value, (int, float))
            assert isinstance(r.reason, str)
            assert len(r.reason) > 0
