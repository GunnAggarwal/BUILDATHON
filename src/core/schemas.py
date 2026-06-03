"""
JEDAI Data Schemas

Pydantic v2 models defining the shared data contract for every agent,
service, and storage layer. All inter-module communication uses these models.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Waveform
# ---------------------------------------------------------------------------

class WaveformMetrics(BaseModel):
    """Metrics extracted from a clock waveform analysis."""
    model_config = ConfigDict(extra="forbid")

    frequency_mhz: float = Field(ge=0, description="Clock frequency in MHz")
    duty_cycle: float = Field(ge=0, le=1, description="Duty cycle as fraction 0-1")
    rise_time_ps: float = Field(ge=0, description="10%-90% rise time in picoseconds")
    fall_time_ps: float = Field(ge=0, description="90%-10% fall time in picoseconds")
    jitter_ps: float = Field(ge=0, description="Cycle-to-cycle RMS jitter in picoseconds")
    overshoot_pct: float = Field(ge=0, description="Overshoot as percentage of swing")
    undershoot_pct: float = Field(ge=0, description="Undershoot as percentage of swing")
    quality_score: float = Field(
        ge=0, le=100, default=100.0,
        description="Overall waveform quality 0-100"
    )
    is_valid: bool = Field(default=True, description="Whether waveform passes validation")


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

class SimulationMetrics(BaseModel):
    """Metrics extracted from circuit simulation results."""
    model_config = ConfigDict(extra="forbid")

    delay_ps: float = Field(ge=0, description="Propagation delay in picoseconds")
    dynamic_power_mw: float = Field(ge=0, description="Dynamic (switching) power in mW")
    static_power_mw: float = Field(ge=0, default=0.0, description="Static power in mW")
    leakage_power_mw: float = Field(ge=0, default=0.0, description="Leakage power in mW")
    gain_db: Optional[float] = Field(default=None, description="Voltage gain in dB")
    bandwidth_mhz: Optional[float] = Field(default=None, ge=0, description="Bandwidth in MHz")
    phase_margin_deg: Optional[float] = Field(default=None, description="Phase margin in degrees")
    slew_rate_vus: Optional[float] = Field(default=None, ge=0, description="Slew rate in V/µs")

    @property
    def total_power_mw(self) -> float:
        """Total power = dynamic + static + leakage."""
        return self.dynamic_power_mw + self.static_power_mw + self.leakage_power_mw


# ---------------------------------------------------------------------------
# Design Parameters
# ---------------------------------------------------------------------------

class DesignParameters(BaseModel):
    """Tunable transistor-level design parameters."""
    model_config = ConfigDict(extra="forbid")

    pmos_width_nm: float = Field(ge=45, description="PMOS transistor width in nm")
    nmos_width_nm: float = Field(ge=45, description="NMOS transistor width in nm")
    pmos_length_nm: float = Field(ge=45, default=45, description="PMOS gate length in nm")
    nmos_length_nm: float = Field(ge=45, default=45, description="NMOS gate length in nm")
    supply_voltage_v: float = Field(ge=0.5, le=1.2, default=1.0, description="Supply voltage")
    load_capacitance_ff: float = Field(ge=0, default=10.0, description="Load capacitance in fF")
    num_stages: int = Field(ge=1, default=3, description="Number of inverter stages")
    finger_count: int = Field(ge=1, default=1, description="Transistor finger count")


# ---------------------------------------------------------------------------
# Root Cause
# ---------------------------------------------------------------------------

class RootCauseReport(BaseModel):
    """Structured root-cause analysis output."""
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="One-paragraph diagnosis summary")
    suspected_causes: list[str] = Field(
        description="List of suspected root causes, ranked by likelihood"
    )
    severity: str = Field(
        default="medium",
        description="Overall severity: low, medium, high, critical"
    )
    affected_metrics: list[str] = Field(
        default_factory=list,
        description="Which metrics are most impacted"
    )


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------

class Recommendation(BaseModel):
    """A single parameter change recommendation."""
    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(description="Parameter name to change")
    current_value: float = Field(description="Current parameter value")
    recommended_value: float = Field(description="Suggested new value")
    reason: str = Field(description="Why this change is recommended")
    confidence: float = Field(
        ge=0, le=1,
        description="Confidence score 0-1 for this recommendation"
    )
    expected_impact: Optional[str] = Field(
        default=None,
        description="Expected effect on metrics"
    )


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

class ComparisonResult(BaseModel):
    """Result of comparing two consecutive iterations."""
    model_config = ConfigDict(extra="forbid")

    delta_delay_ps: float = Field(default=0.0, description="Change in delay (negative = improved)")
    delta_power_mw: float = Field(default=0.0, description="Change in total power")
    delta_area_pct: float = Field(default=0.0, description="Change in estimated area %")
    improvement_pct: float = Field(default=0.0, description="Overall weighted improvement %")
    metric_deltas: dict[str, float] = Field(
        default_factory=dict,
        description="Per-metric deltas"
    )
    regressions: list[str] = Field(
        default_factory=list,
        description="Metrics that got worse"
    )
    improvements: list[str] = Field(
        default_factory=list,
        description="Metrics that improved"
    )


# ---------------------------------------------------------------------------
# Iteration Record
# ---------------------------------------------------------------------------

class IterationRecord(BaseModel):
    """
    Complete record of one optimization iteration.
    This is the central data object stored in the database and passed
    between agents.
    """
    model_config = ConfigDict(extra="forbid")

    iteration_id: str = Field(
        default_factory=lambda: str(uuid.uuid4())[:8],
        description="Unique short ID for this iteration"
    )
    iteration_number: int = Field(ge=0, description="Sequential iteration number")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO timestamp"
    )
    design_name: str = Field(default="6T_inverter_chain", description="Circuit being optimized")
    input_source: str = Field(default="synthetic", description="Where input data came from")

    # Core data
    design_params: Optional[DesignParameters] = None
    waveform: Optional[WaveformMetrics] = None
    simulation: Optional[SimulationMetrics] = None
    root_cause: Optional[RootCauseReport] = None
    recommendations: list[Recommendation] = Field(default_factory=list)
    comparison: Optional[ComparisonResult] = None

    # Status
    status: str = Field(default="pending", description="pending|running|passed|failed|converged")
    converged: bool = Field(default=False)
    stop_reason: Optional[str] = Field(default=None)
    notes: Optional[str] = Field(default=None, description="Free-form notes for this iteration")


# ---------------------------------------------------------------------------
# Waveform Data (raw time-voltage arrays are stored as these)
# ---------------------------------------------------------------------------

class WaveformData(BaseModel):
    """Raw waveform data as time-voltage arrays."""
    model_config = ConfigDict(extra="forbid")

    time_s: list[float] = Field(description="Time points in seconds")
    voltage_v: list[float] = Field(description="Voltage points in volts")
    sample_rate_hz: Optional[float] = Field(default=None, description="Sample rate if uniform")
    label: str = Field(default="clock_out", description="Signal name")


# ---------------------------------------------------------------------------
# Config models (loaded from YAML)
# ---------------------------------------------------------------------------

class TargetConfig(BaseModel):
    """Target metric values loaded from targets.yaml."""
    frequency_mhz: float = 100.0
    duty_cycle: float = 0.50
    rise_time_ps: float = 50.0
    fall_time_ps: float = 50.0
    jitter_ps: float = 5.0
    max_overshoot_pct: float = 5.0
    max_undershoot_pct: float = 5.0
    delay_ps: float = 150.0
    dynamic_power_mw: float = 0.5
    static_power_mw: float = 0.01
    leakage_power_mw: float = 0.005


class ThresholdConfig(BaseModel):
    """Convergence and validation thresholds."""
    min_improvement_pct: float = 1.0
    patience: int = 3
    max_iterations: int = 20
    min_quality_score: int = 40


class LLMConfig(BaseModel):
    """LLM provider configuration."""
    provider: str = "google"
    model: str = "gemini-2.5-flash"
    temperature: float = 0.1
    max_tokens: int = 4096
    max_retries: int = 3
    timeout_seconds: int = 30
    require_json: bool = True
    max_recommendations: int = 5
    min_confidence: float = 0.3
