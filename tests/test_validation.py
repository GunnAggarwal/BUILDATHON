"""
Tests for clock waveform validation agent.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.agents.clock_validation_agent import ClockValidationAgent


class TestClockValidationAgent:
    @pytest.fixture
    def agent(self):
        return ClockValidationAgent()

    def test_good_clock_passes(self, agent, good_clock_arrays):
        time, voltage = good_clock_arrays
        metrics = agent.validate(time, voltage)

        assert metrics.is_valid is True
        assert metrics.quality_score >= 60
        assert 80 < metrics.frequency_mhz < 120  # ~100MHz
        assert 0.40 < metrics.duty_cycle < 0.60

    def test_bad_clock_detected(self, agent, bad_clock_arrays):
        time, voltage = bad_clock_arrays
        metrics = agent.validate(time, voltage)

        # Bad clock should have lower quality score
        assert metrics.quality_score < 90

    def test_flat_signal_handled(self, agent):
        """A constant-voltage signal should be handled gracefully."""
        t = np.linspace(0, 1e-7, 1000)
        v = np.ones_like(t) * 0.5

        metrics = agent.validate(t, v)
        assert metrics.is_valid is False
        assert metrics.quality_score < 20

    def test_frequency_extraction(self, agent, good_clock_arrays):
        time, voltage = good_clock_arrays
        metrics = agent.validate(time, voltage)

        # Should be close to 100 MHz
        assert abs(metrics.frequency_mhz - 100.0) < 20.0

    def test_metrics_are_non_negative(self, agent, good_clock_arrays):
        time, voltage = good_clock_arrays
        metrics = agent.validate(time, voltage)

        assert metrics.rise_time_ps >= 0
        assert metrics.fall_time_ps >= 0
        assert metrics.jitter_ps >= 0
        assert metrics.overshoot_pct >= 0
        assert metrics.undershoot_pct >= 0
