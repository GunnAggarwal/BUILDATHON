"""
JEDAI Convergence Service

Orchestrates convergence checking with configuration thresholds.
"""

from __future__ import annotations

from src.agents.convergence_agent import ConvergenceAgent
from src.core.schemas import IterationRecord, TargetConfig, ThresholdConfig
from src.utils.logger import get_logger

log = get_logger(__name__)


class ConvergenceService:
    """
    Service for convergence decision-making.

    Usage:
        svc = ConvergenceService(thresholds=thresholds, targets=targets)
        converged, reason = svc.check(current_record, history)
    """

    def __init__(
        self,
        thresholds: ThresholdConfig | None = None,
        targets: TargetConfig | None = None,
    ) -> None:
        self.agent = ConvergenceAgent(thresholds=thresholds, targets=targets)

    def check(
        self,
        current: IterationRecord,
        history: list[IterationRecord],
    ) -> tuple[bool, str | None]:
        """
        Check if the optimization has converged.

        Args:
            current: The current iteration record.
            history: All previous iteration records.

        Returns:
            Tuple of (converged: bool, stop_reason: str | None).
        """
        converged, reason = self.agent.check(current, history)

        if converged:
            log.info("convergence_reached", reason=reason)
        else:
            log.debug(
                "convergence_not_reached",
                iteration=current.iteration_number,
            )

        return converged, reason
