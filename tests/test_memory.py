"""
Tests for memory agent and database operations.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.agents.memory_agent import MemoryAgent
from src.core.schemas import (
    DesignParameters,
    IterationRecord,
    SimulationMetrics,
    WaveformMetrics,
)


class TestMemoryAgent:
    @pytest.fixture
    def memory(self, sample_db_path):
        return MemoryAgent(db_path=sample_db_path)

    def test_store_and_retrieve(self, memory, sample_iteration_record):
        memory.store(sample_iteration_record)
        records = memory.get_history(limit=10)
        assert len(records) >= 1

    def test_get_latest(self, memory):
        for i in range(3):
            record = IterationRecord(
                iteration_number=i,
                design_name="test",
                waveform=WaveformMetrics(
                    frequency_mhz=100, duty_cycle=0.5,
                    rise_time_ps=50, fall_time_ps=50,
                    jitter_ps=3, overshoot_pct=2, undershoot_pct=1,
                ),
                simulation=SimulationMetrics(
                    delay_ps=200.0 - i * 20,
                    dynamic_power_mw=0.5,
                ),
            )
            memory.store(record)

        latest = memory.get_latest()
        assert latest is not None
        assert latest.iteration_number == 2

    def test_clear(self, memory, sample_iteration_record):
        memory.store(sample_iteration_record)
        assert len(memory.get_history()) >= 1

        memory.clear()
        assert len(memory.get_history()) == 0

    def test_empty_history(self, memory):
        records = memory.get_history()
        assert records == []

    def test_get_latest_empty(self, memory):
        assert memory.get_latest() is None
