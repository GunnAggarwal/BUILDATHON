"""
JEDAI LLM Optimisation Agent

Sends metrics and root-cause analysis to an LLM (via the ``instructor``
library for structured outputs) and returns design-parameter
recommendations.  Falls back to a deterministic rule-based engine when
the LLM is unavailable.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from src.core.schemas import (
    DesignParameters,
    IterationRecord,
    LLMConfig,
    Recommendation,
    RootCauseReport,
    SimulationMetrics,
    TargetConfig,
    WaveformMetrics,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


class LLMOptimizationAgent:
    """Generates design-parameter recommendations via LLM or rule fallback.

    The agent first tries the LLM path using Google Generative AI via
    the ``instructor`` library.  If the API key is missing, the library
    is not installed, or the call fails, it transparently falls back to
    a physics-aware rule-based engine that requires no credentials.

    Args:
        config: LLM configuration.  Defaults to sensible values.
        api_key: Explicit API key.  When ``None`` the agent reads
            ``GOOGLE_API_KEY`` (or ``GEMINI_API_KEY``) from the
            environment.
    """

    def __init__(
        self,
        config: LLMConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        self._config = config or LLMConfig()
        self._api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        self._llm_available = False

        # Probe for instructor + google-genai availability
        if self._api_key:
            try:
                import instructor  # noqa: F401
                import google.genai  # noqa: F401
                self._llm_available = True
            except ImportError:
                log.warning("llm_libraries_missing", detail="instructor or google-genai not installed")
        else:
            log.info("llm_no_api_key", detail="Will use rule-based fallback")

        log.info(
            "llm_optimization_agent_init",
            llm_available=self._llm_available,
            model=self._config.model,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def recommend(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
        root_cause: RootCauseReport,
        params: DesignParameters,
        targets: TargetConfig,
        history: list[IterationRecord] | None = None,
    ) -> list[Recommendation]:
        """Generate parameter-change recommendations.

        Tries the LLM path first; falls back to rules on any failure.

        Args:
            waveform: Current waveform metrics.
            simulation: Current simulation metrics.
            root_cause: Root-cause report for context.
            params: Current design parameters.
            targets: Target metric values.
            history: Optional prior iteration records.

        Returns:
            List of :class:`Recommendation` objects.
        """
        if self._llm_available:
            try:
                recs = self._llm_recommend(
                    waveform, simulation, root_cause, params, targets, history
                )
                if recs:
                    log.info("llm_recommendations_received", count=len(recs))
                    return recs
                log.warning("llm_returned_empty_recommendations")
            except Exception as exc:
                log.error("llm_recommend_failed", error=str(exc))

        # Fallback
        recs = self._rule_based_recommend(
            waveform, simulation, root_cause, params, targets, history
        )
        log.info("rule_based_recommendations", count=len(recs))
        return recs

    # ------------------------------------------------------------------
    # LLM path
    # ------------------------------------------------------------------

    def _llm_recommend(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
        root_cause: RootCauseReport,
        params: DesignParameters,
        targets: TargetConfig,
        history: list[IterationRecord] | None = None,
    ) -> list[Recommendation]:
        """Call the LLM via instructor and return structured recommendations."""
        import instructor
        import google.genai as genai
        from pydantic import BaseModel, Field

        # Build a response schema for instructor
        class RecommendationList(BaseModel):
            """Structured list of parameter recommendations from the LLM."""
            recommendations: list[Recommendation] = Field(
                description="List of parameter change recommendations"
            )

        # Create client
        client = genai.Client(api_key=self._api_key)
        instructor_client = instructor.from_genai(client)

        # Build prompt
        prompt = self._build_prompt(waveform, simulation, root_cause, params, targets, history)

        response = instructor_client.chat.completions.create(
            model=self._config.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_model=RecommendationList,
            max_retries=self._config.max_retries,
        )

        # Filter low-confidence recommendations
        recs = [
            r for r in response.recommendations
            if r.confidence >= self._config.min_confidence
        ]

        return recs[: self._config.max_recommendations]

    def _build_prompt(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
        root_cause: RootCauseReport,
        params: DesignParameters,
        targets: TargetConfig,
        history: list[IterationRecord] | None,
    ) -> str:
        """Assemble the LLM prompt with all contextual information."""
        history_summary = ""
        if history:
            recent = history[-5:]
            lines = []
            for rec in recent:
                sim_str = ""
                if rec.simulation:
                    sim_str = f"delay={rec.simulation.delay_ps:.1f}ps, power={rec.simulation.dynamic_power_mw:.4f}mW"
                lines.append(f"  Iter {rec.iteration_number}: {sim_str}")
            history_summary = "\n".join(lines)

        prompt = f"""You are an expert analog/mixed-signal IC designer optimizing a CMOS inverter chain.

## Current Design Parameters
- PMOS width: {params.pmos_width_nm:.1f} nm
- NMOS width: {params.nmos_width_nm:.1f} nm
- PMOS length: {params.pmos_length_nm:.1f} nm
- NMOS length: {params.nmos_length_nm:.1f} nm
- Supply voltage: {params.supply_voltage_v:.3f} V
- Load capacitance: {params.load_capacitance_ff:.1f} fF
- Num stages: {params.num_stages}
- Finger count: {params.finger_count}

## Current Metrics
- Delay: {simulation.delay_ps:.2f} ps (target: {targets.delay_ps:.1f} ps)
- Dynamic power: {simulation.dynamic_power_mw:.4f} mW (target: {targets.dynamic_power_mw:.4f} mW)
- Frequency: {waveform.frequency_mhz:.2f} MHz (target: {targets.frequency_mhz:.1f} MHz)
- Duty cycle: {waveform.duty_cycle:.4f} (target: {targets.duty_cycle:.3f})
- Rise time: {waveform.rise_time_ps:.2f} ps (target: {targets.rise_time_ps:.1f} ps)
- Fall time: {waveform.fall_time_ps:.2f} ps (target: {targets.fall_time_ps:.1f} ps)
- Jitter: {waveform.jitter_ps:.2f} ps (target: {targets.jitter_ps:.1f} ps)
- Overshoot: {waveform.overshoot_pct:.2f}%
- Undershoot: {waveform.undershoot_pct:.2f}%

## Root Cause Analysis
- Severity: {root_cause.severity}
- Summary: {root_cause.summary}
- Suspected causes: {', '.join(root_cause.suspected_causes) if root_cause.suspected_causes else 'None'}

## Recent History
{history_summary if history_summary else 'No prior iterations.'}

## Task
Recommend up to {self._config.max_recommendations} parameter changes to improve the design.
For each recommendation, provide:
- parameter: one of [pmos_width_nm, nmos_width_nm, pmos_length_nm, nmos_length_nm, supply_voltage_v, load_capacitance_ff, num_stages, finger_count]
- current_value: the current value
- recommended_value: the new value
- reason: physics-based justification
- confidence: 0.0 to 1.0
- expected_impact: description of expected metric changes

Consider trade-offs between delay, power, and signal integrity.
Prioritize changes that address the root-cause issues identified above.
"""
        return prompt

    # ------------------------------------------------------------------
    # Rule-based fallback
    # ------------------------------------------------------------------

    def _rule_based_recommend(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
        root_cause: RootCauseReport,
        params: DesignParameters,
        targets: TargetConfig,
        history: list[IterationRecord] | None = None,
    ) -> list[Recommendation]:
        """Deterministic rule-based recommendations — works offline."""
        recs: list[Recommendation] = []

        # --- Rule 1: Delay too high → increase transistor widths by 20% ---
        if targets.delay_ps > 0 and simulation.delay_ps > targets.delay_ps * 1.1:
            scale = 1.20
            recs.append(Recommendation(
                parameter="nmos_width_nm",
                current_value=params.nmos_width_nm,
                recommended_value=round(params.nmos_width_nm * scale, 1),
                reason=(
                    f"Delay ({simulation.delay_ps:.1f} ps) exceeds target "
                    f"({targets.delay_ps:.1f} ps).  Wider NMOS improves pull-down "
                    f"drive strength and reduces propagation delay."
                ),
                confidence=0.8,
                expected_impact="~15-20% reduction in delay_ps, slight increase in power",
            ))
            recs.append(Recommendation(
                parameter="pmos_width_nm",
                current_value=params.pmos_width_nm,
                recommended_value=round(params.pmos_width_nm * scale, 1),
                reason=(
                    f"Delay ({simulation.delay_ps:.1f} ps) exceeds target.  "
                    f"Wider PMOS improves pull-up drive strength."
                ),
                confidence=0.75,
                expected_impact="~10-15% reduction in delay_ps, increase in dynamic power",
            ))

        # --- Rule 2: Power too high → decrease widths by 15% ---
        if targets.dynamic_power_mw > 0 and simulation.dynamic_power_mw > targets.dynamic_power_mw * 1.1:
            # Only shrink if delay is acceptable
            if simulation.delay_ps <= targets.delay_ps * 1.2:
                scale = 0.85
                recs.append(Recommendation(
                    parameter="nmos_width_nm",
                    current_value=params.nmos_width_nm,
                    recommended_value=round(max(90.0, params.nmos_width_nm * scale), 1),
                    reason=(
                        f"Dynamic power ({simulation.dynamic_power_mw:.4f} mW) exceeds "
                        f"target ({targets.dynamic_power_mw:.4f} mW).  Reducing NMOS "
                        f"width decreases gate capacitance and switching power."
                    ),
                    confidence=0.7,
                    expected_impact="~10-15% reduction in dynamic power, slight delay increase",
                ))
                recs.append(Recommendation(
                    parameter="pmos_width_nm",
                    current_value=params.pmos_width_nm,
                    recommended_value=round(max(90.0, params.pmos_width_nm * scale), 1),
                    reason=(
                        f"Dynamic power too high.  Reducing PMOS width lowers "
                        f"capacitive load."
                    ),
                    confidence=0.65,
                    expected_impact="~10% reduction in dynamic power",
                ))

        # --- Rule 3: Duty cycle off-centre → adjust PMOS/NMOS ratio ---
        dc_error = waveform.duty_cycle - targets.duty_cycle
        if abs(dc_error) > 0.03:
            if dc_error > 0:
                # Duty cycle too high → signal is high too long → weaken PMOS
                new_pmos = round(params.pmos_width_nm * 0.92, 1)
                recs.append(Recommendation(
                    parameter="pmos_width_nm",
                    current_value=params.pmos_width_nm,
                    recommended_value=max(90.0, new_pmos),
                    reason=(
                        f"Duty cycle ({waveform.duty_cycle:.3f}) is above target "
                        f"({targets.duty_cycle:.3f}).  Reducing PMOS width weakens "
                        f"pull-up, shortening the high phase."
                    ),
                    confidence=0.7,
                    expected_impact="Duty cycle closer to 0.50",
                ))
            else:
                # Duty cycle too low → strengthen PMOS
                new_pmos = round(params.pmos_width_nm * 1.10, 1)
                recs.append(Recommendation(
                    parameter="pmos_width_nm",
                    current_value=params.pmos_width_nm,
                    recommended_value=new_pmos,
                    reason=(
                        f"Duty cycle ({waveform.duty_cycle:.3f}) is below target "
                        f"({targets.duty_cycle:.3f}).  Increasing PMOS width "
                        f"strengthens pull-up, lengthening the high phase."
                    ),
                    confidence=0.7,
                    expected_impact="Duty cycle closer to 0.50",
                ))

        # --- Rule 4: Jitter too high → increase supply voltage slightly ---
        if targets.jitter_ps > 0 and waveform.jitter_ps > targets.jitter_ps * 1.5:
            new_vdd = round(min(1.2, params.supply_voltage_v * 1.03), 4)
            if new_vdd > params.supply_voltage_v:
                recs.append(Recommendation(
                    parameter="supply_voltage_v",
                    current_value=params.supply_voltage_v,
                    recommended_value=new_vdd,
                    reason=(
                        f"Jitter ({waveform.jitter_ps:.2f} ps) is significantly above "
                        f"target ({targets.jitter_ps:.1f} ps).  A modest supply voltage "
                        f"increase improves noise margins and reduces timing variability."
                    ),
                    confidence=0.6,
                    expected_impact="~10-20% jitter reduction, slight power increase",
                ))

        # --- Rule 5: Rise/fall time too high → increase drive ---
        if targets.rise_time_ps > 0 and waveform.rise_time_ps > targets.rise_time_ps * 1.5:
            recs.append(Recommendation(
                parameter="nmos_width_nm",
                current_value=params.nmos_width_nm,
                recommended_value=round(params.nmos_width_nm * 1.15, 1),
                reason=(
                    f"Rise time ({waveform.rise_time_ps:.1f} ps) exceeds target "
                    f"({targets.rise_time_ps:.1f} ps).  Wider NMOS improves edge rate."
                ),
                confidence=0.65,
                expected_impact="Faster edges, lower rise time",
            ))

        if targets.fall_time_ps > 0 and waveform.fall_time_ps > targets.fall_time_ps * 1.5:
            recs.append(Recommendation(
                parameter="pmos_width_nm",
                current_value=params.pmos_width_nm,
                recommended_value=round(params.pmos_width_nm * 1.15, 1),
                reason=(
                    f"Fall time ({waveform.fall_time_ps:.1f} ps) exceeds target "
                    f"({targets.fall_time_ps:.1f} ps).  Wider PMOS improves edge rate."
                ),
                confidence=0.65,
                expected_impact="Faster edges, lower fall time",
            ))

        # Deduplicate by parameter: keep the first (highest-priority) per param
        seen_params: set[str] = set()
        deduped: list[Recommendation] = []
        for r in recs:
            if r.parameter not in seen_params:
                seen_params.add(r.parameter)
                deduped.append(r)

        # Limit to max_recommendations
        max_recs = self._config.max_recommendations
        return deduped[:max_recs]
