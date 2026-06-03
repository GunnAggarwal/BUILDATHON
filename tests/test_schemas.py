"""
Tests for Pydantic schema validation.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.core.schemas import (
    ComparisonResult,
    DesignParameters,
    IterationRecord,
    Recommendation,
    RootCauseReport,
    SimulationMetrics,
    TargetConfig,
    ThresholdConfig,
    WaveformData,
    WaveformMetrics,
)


class TestWaveformMetrics:
    def test_valid_creation(self):
        m = WaveformMetrics(
            frequency_mhz=100.0,
            duty_cycle=0.50,
            rise_time_ps=50.0,
            fall_time_ps=50.0,
            jitter_ps=3.0,
            overshoot_pct=2.0,
            undershoot_pct=1.0,
        )
        assert m.frequency_mhz == 100.0
        assert m.is_valid is True
        assert m.quality_score == 100.0

    def test_duty_cycle_range(self):
        with pytest.raises(ValidationError):
            WaveformMetrics(
                frequency_mhz=100, duty_cycle=1.5,
                rise_time_ps=50, fall_time_ps=50,
                jitter_ps=3, overshoot_pct=2, undershoot_pct=1,
            )

    def test_negative_frequency_rejected(self):
        with pytest.raises(ValidationError):
            WaveformMetrics(
                frequency_mhz=-10, duty_cycle=0.5,
                rise_time_ps=50, fall_time_ps=50,
                jitter_ps=3, overshoot_pct=2, undershoot_pct=1,
            )

    def test_serialization_roundtrip(self, sample_waveform_metrics):
        json_str = sample_waveform_metrics.model_dump_json()
        restored = WaveformMetrics.model_validate_json(json_str)
        assert restored == sample_waveform_metrics

    def test_extra_fields_rejected(self):
        with pytest.raises(ValidationError):
            WaveformMetrics(
                frequency_mhz=100, duty_cycle=0.5,
                rise_time_ps=50, fall_time_ps=50,
                jitter_ps=3, overshoot_pct=2, undershoot_pct=1,
                bogus_field=42,
            )


class TestSimulationMetrics:
    def test_valid_creation(self):
        m = SimulationMetrics(delay_ps=150, dynamic_power_mw=0.5)
        assert m.delay_ps == 150.0
        assert m.static_power_mw == 0.0
        assert m.leakage_power_mw == 0.0

    def test_total_power(self, sample_simulation_metrics):
        expected = 0.5 + 0.01 + 0.005
        assert abs(sample_simulation_metrics.total_power_mw - expected) < 1e-9

    def test_optional_fields_default_none(self):
        m = SimulationMetrics(delay_ps=100, dynamic_power_mw=0.3)
        assert m.gain_db is None
        assert m.bandwidth_mhz is None


class TestDesignParameters:
    def test_valid_creation(self):
        p = DesignParameters(pmos_width_nm=180, nmos_width_nm=120)
        assert p.supply_voltage_v == 1.0
        assert p.num_stages == 3

    def test_minimum_width_enforced(self):
        with pytest.raises(ValidationError):
            DesignParameters(pmos_width_nm=10, nmos_width_nm=120)

    def test_voltage_range(self):
        with pytest.raises(ValidationError):
            DesignParameters(pmos_width_nm=180, nmos_width_nm=120, supply_voltage_v=5.0)


class TestRecommendation:
    def test_valid_creation(self, sample_recommendation):
        assert sample_recommendation.confidence == 0.8
        assert sample_recommendation.parameter == "nmos_width_nm"

    def test_confidence_out_of_range(self):
        with pytest.raises(ValidationError):
            Recommendation(
                parameter="x", current_value=1, recommended_value=2,
                reason="test", confidence=1.5,
            )


class TestIterationRecord:
    def test_auto_generated_fields(self):
        r = IterationRecord(iteration_number=0)
        assert len(r.iteration_id) == 8
        assert r.timestamp is not None
        assert r.status == "pending"

    def test_full_record_roundtrip(self, sample_iteration_record):
        json_str = sample_iteration_record.model_dump_json()
        restored = IterationRecord.model_validate_json(json_str)
        assert restored.iteration_number == sample_iteration_record.iteration_number
        assert restored.waveform is not None
        assert restored.simulation is not None


class TestWaveformData:
    def test_valid_creation(self):
        wd = WaveformData(
            time_s=[0.0, 1e-9, 2e-9],
            voltage_v=[0.0, 1.0, 0.0],
        )
        assert len(wd.time_s) == 3
        assert wd.label == "clock_out"
