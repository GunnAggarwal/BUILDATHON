"""
JEDAI Comparison Service

Orchestrates metric comparison between consecutive iterations.
"""

from __future__ import annotations

from src.agents.comparison_agent import ComparisonAgent
from src.core.schemas import ComparisonResult, IterationRecord, TargetConfig
from src.utils.logger import get_logger

log = get_logger(__name__)


class ComparisonService:
    """
    Service for comparing optimization iterations.

    Usage:
        svc = ComparisonService(targets=targets)
        result = svc.compare(current_record, previous_record)
    """

    def __init__(self, targets: TargetConfig | None = None) -> None:
        self.agent = ComparisonAgent(targets=targets)

    def compare(
        self,
        current: IterationRecord,
        previous: IterationRecord,
    ) -> ComparisonResult:
        """
        Compare two iteration records.

        Args:
            current: The current (newer) iteration record.
            previous: The previous iteration record.

        Returns:
            ComparisonResult with deltas, improvements, and regressions.
        """
        log.info(
            "comparison_started",
            current_iter=current.iteration_number,
            previous_iter=previous.iteration_number,
        )

        result = self.agent.compare(current, previous)

        log.info(
            "comparison_complete",
            improvement_pct=result.improvement_pct,
            improvements=result.improvements,
            regressions=result.regressions,
        )

        return result
