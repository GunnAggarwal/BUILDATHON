"""
JEDAI Recommendation Service

Orchestrates root-cause analysis → LLM recommendations → validation pipeline.
"""

from __future__ import annotations

from src.agents.llm_optimization_agent import LLMOptimizationAgent
from src.agents.root_cause_agent import RootCauseAgent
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


class RecommendationService:
    """
    Chains root-cause diagnosis with LLM/rule-based recommendations.

    Usage:
        svc = RecommendationService(targets=targets, llm_config=llm_config)
        root_cause, recommendations = svc.get_recommendations(
            waveform, simulation, params, history
        )
    """

    def __init__(
        self,
        targets: TargetConfig | None = None,
        llm_config: LLMConfig | None = None,
        api_key: str | None = None,
    ) -> None:
        self.targets = targets or TargetConfig()
        self.root_cause_agent = RootCauseAgent(targets=self.targets)
        self.llm_agent = LLMOptimizationAgent(
            config=llm_config,
            api_key=api_key,
        )

    def get_recommendations(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
        params: DesignParameters,
        history: list[IterationRecord] | None = None,
    ) -> tuple[RootCauseReport, list[Recommendation]]:
        """
        Run the full recommendation pipeline.

        1. Diagnose root causes from current metrics.
        2. Generate recommendations via LLM (or rule-based fallback).

        Returns:
            Tuple of (root_cause_report, list_of_recommendations).
        """
        log.info("recommendation_pipeline_started")

        # Step 1: Root-cause analysis
        root_cause = self.root_cause_agent.diagnose(
            waveform=waveform,
            simulation=simulation,
            params=params,
        )
        log.info(
            "root_cause_complete",
            severity=root_cause.severity,
            causes=len(root_cause.suspected_causes),
        )

        # Step 2: LLM / rule-based recommendations
        recommendations = self.llm_agent.recommend(
            waveform=waveform,
            simulation=simulation,
            root_cause=root_cause,
            params=params,
            targets=self.targets,
            history=history,
        )
        log.info(
            "recommendations_generated",
            count=len(recommendations),
            avg_confidence=(
                sum(r.confidence for r in recommendations) / len(recommendations)
                if recommendations
                else 0.0
            ),
        )

        return root_cause, recommendations
