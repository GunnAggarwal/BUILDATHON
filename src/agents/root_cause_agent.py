"""
JEDAI Root-Cause Analysis Agent

Rule-based diagnostic engine that inspects waveform and simulation
metrics, compares them against targets, and produces a structured
:class:`RootCauseReport` with suspected causes ranked by likelihood.
"""

from __future__ import annotations

from typing import Optional

from src.core.schemas import (
    DesignParameters,
    RootCauseReport,
    SimulationMetrics,
    TargetConfig,
    WaveformMetrics,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


class RootCauseAgent:
    """Diagnoses performance issues using domain-specific rules.

    Each rule compares one or more metrics against their targets and,
    when triggered, appends suspected physical root causes.  Severity
    is computed from how many metrics exceed 3× their targets.

    Args:
        targets: Target metric values.  Defaults are used when ``None``.
    """

    def __init__(self, targets: TargetConfig | None = None) -> None:
        self._targets = targets or TargetConfig()
        log.info("root_cause_agent_init")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def diagnose(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
        params: DesignParameters | None = None,
    ) -> RootCauseReport:
        """Run rule-based root-cause analysis.

        Args:
            waveform: Current waveform metrics.
            simulation: Current simulation metrics.
            params: Optional design parameters (used for width-ratio
                context).

        Returns:
            A :class:`RootCauseReport` with diagnosis results.
        """
        log.info("root_cause_diagnosis_start")

        causes: list[str] = []
        affected: list[str] = []
        metrics_over_3x: int = 0
        metrics_over_2x: int = 0

        # ---------------------------------------------------------------
        # Rule 1 — Delay too high
        # ---------------------------------------------------------------
        if self._targets.delay_ps > 0:
            ratio = simulation.delay_ps / self._targets.delay_ps
            if ratio > 2.0:
                causes.extend([
                    "Weak driver strength (small W/L ratio)",
                    "Excessive load capacitance",
                    "Too many stages",
                ])
                affected.append("delay_ps")
                metrics_over_2x += 1
                if ratio > 3.0:
                    metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Rule 2 — Dynamic power too high
        # ---------------------------------------------------------------
        if self._targets.dynamic_power_mw > 0:
            ratio = simulation.dynamic_power_mw / self._targets.dynamic_power_mw
            if ratio > 2.0:
                causes.extend([
                    "Oversized transistor widths",
                    "Excessive switching activity",
                    "Supply voltage too high",
                ])
                affected.append("dynamic_power_mw")
                metrics_over_2x += 1
                if ratio > 3.0:
                    metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Rule 3 — Duty cycle far from 0.5
        # ---------------------------------------------------------------
        dc_deviation = abs(waveform.duty_cycle - self._targets.duty_cycle)
        if dc_deviation > 0.05:
            causes.extend([
                "PMOS/NMOS width imbalance",
                "Threshold voltage mismatch",
            ])
            affected.append("duty_cycle")
            if dc_deviation > 0.15:
                metrics_over_2x += 1
            if dc_deviation > 0.25:
                metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Rule 4 — Jitter too high
        # ---------------------------------------------------------------
        if self._targets.jitter_ps > 0:
            ratio = waveform.jitter_ps / self._targets.jitter_ps
            if ratio > 3.0:
                causes.extend([
                    "Noisy supply rail",
                    "Weak feedback loop",
                    "Insufficient decoupling",
                ])
                affected.append("jitter_ps")
                metrics_over_3x += 1
                metrics_over_2x += 1
            elif ratio > 2.0:
                causes.extend([
                    "Noisy supply rail",
                    "Weak feedback loop",
                ])
                affected.append("jitter_ps")
                metrics_over_2x += 1

        # ---------------------------------------------------------------
        # Rule 5 — Rise time too slow
        # ---------------------------------------------------------------
        if self._targets.rise_time_ps > 0:
            ratio = waveform.rise_time_ps / self._targets.rise_time_ps
            if ratio > 2.0:
                causes.extend([
                    "Insufficient drive strength",
                    "Large parasitic capacitance",
                ])
                affected.append("rise_time_ps")
                metrics_over_2x += 1
                if ratio > 3.0:
                    metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Rule 6 — Fall time too slow
        # ---------------------------------------------------------------
        if self._targets.fall_time_ps > 0:
            ratio = waveform.fall_time_ps / self._targets.fall_time_ps
            if ratio > 2.0:
                causes.extend([
                    "Insufficient drive strength",
                    "Large parasitic capacitance",
                ])
                affected.append("fall_time_ps")
                metrics_over_2x += 1
                if ratio > 3.0:
                    metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Rule 7 — Overshoot excessive
        # ---------------------------------------------------------------
        if waveform.overshoot_pct > 10.0:
            causes.extend([
                "Underdamped output node",
                "Inductive interconnect effects",
            ])
            affected.append("overshoot_pct")
            metrics_over_2x += 1
            if waveform.overshoot_pct > 20.0:
                metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Rule 8 — Undershoot excessive (bonus rule)
        # ---------------------------------------------------------------
        if waveform.undershoot_pct > 10.0:
            causes.extend([
                "Underdamped output node",
                "Ground bounce",
            ])
            affected.append("undershoot_pct")
            metrics_over_2x += 1
            if waveform.undershoot_pct > 20.0:
                metrics_over_3x += 1

        # ---------------------------------------------------------------
        # Deduplicate causes while preserving order
        # ---------------------------------------------------------------
        seen: set[str] = set()
        unique_causes: list[str] = []
        for c in causes:
            if c not in seen:
                seen.add(c)
                unique_causes.append(c)

        # ---------------------------------------------------------------
        # Determine severity
        # ---------------------------------------------------------------
        if metrics_over_3x >= 2:
            severity = "critical"
        elif metrics_over_3x >= 1:
            severity = "high"
        elif metrics_over_2x >= 1:
            severity = "medium"
        else:
            severity = "low"

        # ---------------------------------------------------------------
        # Build summary
        # ---------------------------------------------------------------
        if not unique_causes:
            summary = (
                "All metrics are within acceptable bounds.  No significant "
                "root-cause issues detected."
            )
        else:
            summary = (
                f"Detected {len(unique_causes)} potential root cause(s) "
                f"affecting {len(set(affected))} metric(s).  "
                f"Severity: {severity}.  "
                f"Metrics over 2× target: {metrics_over_2x}, over 3× target: {metrics_over_3x}."
            )

        report = RootCauseReport(
            summary=summary,
            suspected_causes=unique_causes,
            severity=severity,
            affected_metrics=list(dict.fromkeys(affected)),  # unique, ordered
        )

        log.info(
            "root_cause_diagnosis_complete",
            severity=severity,
            num_causes=len(unique_causes),
            affected=affected,
        )
        return report
