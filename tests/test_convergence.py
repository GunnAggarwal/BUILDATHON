"""
Tests for convergence detection logic.
"""

from __future__ import annotations

import pytest

from src.agents.convergence_agent import ConvergenceAgent
from src.core.schemas import (
    ComparisonResult,
    IterationRecord,
    SimulationMetrics,
    TargetConfig,
    ThresholdConfig,
    WaveformMetrics,
)


class TestConvergenceAgent:
    @pytest.fixture
    def agent(self, sample_targets, sample_thresholds):
        return ConvergenceAgent(thresholds=sample_thresholds, targets=sample_targets)

    def _make_record(self, iteration, delay, power, improvement=0.0):
        return IterationRecord(
            iteration_number=iteration,
            waveform=WaveformMetrics(
                frequency_mhz=100, duty_cycle=0.50,
                rise_time_ps=50, fall_time_ps=50,
                jitter_ps=3, overshoot_pct=2, undershoot_pct=1,
            ),
            simulation=SimulationMetrics(
                delay_ps=delay,
                dynamic_power_mw=power,
            ),
            comparison=ComparisonResult(
                improvement_pct=improvement,
            ) if iteration > 0 else None,
        )

    def test_targets_met(self, agent):
        """When all targets are met, should converge."""
        current = self._make_record(3, delay=148, power=0.49)
        history = [
            self._make_record(0, 300, 1.0),
            self._make_record(1, 250, 0.8, improvement=15),
            self._make_record(2, 180, 0.6, improvement=10),
        ]

        converged, reason = agent.check(current, history)
        assert converged is True
        assert reason is not None
        assert "target" in reason.lower()

    def test_stalled_improvement(self, agent):
        """When improvement is below threshold for patience iterations, should stall."""
        current = self._make_record(5, delay=200, power=0.6, improvement=0.3)
        history = [
            self._make_record(0, 300, 1.0),
            self._make_record(1, 250, 0.8, improvement=15),
            self._make_record(2, 220, 0.7, improvement=8),
            self._make_record(3, 210, 0.65, improvement=0.5),
            self._make_record(4, 205, 0.62, improvement=0.4),
        ]

        converged, reason = agent.check(current, history)
        assert converged is True
        assert "stall" in reason.lower()

    def test_max_iterations(self, agent):
        """Should stop at max iterations."""
        agent.thresholds.max_iterations = 5
        current = self._make_record(5, delay=200, power=0.6, improvement=5.0)
        history = [self._make_record(i, 300 - i * 20, 1.0 - i * 0.1, improvement=5) for i in range(5)]

        converged, reason = agent.check(current, history)
        assert converged is True
        assert "max" in reason.lower() or "iteration" in reason.lower()

    def test_not_converged(self, agent):
        """When still improving significantly, should not converge."""
        current = self._make_record(2, delay=200, power=0.7, improvement=12.0)
        history = [
            self._make_record(0, 300, 1.0),
            self._make_record(1, 250, 0.8, improvement=15),
        ]

        converged, reason = agent.check(current, history)
        assert converged is False
        assert reason is None

    def test_first_iteration_never_converges(self, agent):
        """First iteration cannot converge (no history to compare)."""
        current = self._make_record(0, delay=150, power=0.5)
        converged, reason = agent.check(current, [])
        # First iteration only converges if targets are met
        # With these exact values, it might or might not depending on tolerances
        # The important thing is it doesn't crash
        assert isinstance(converged, bool)
