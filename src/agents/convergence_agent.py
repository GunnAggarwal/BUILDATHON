"""
JEDAI Convergence Agent

Determines if the optimization loop should stop based on targets or stagnation.
"""

from __future__ import annotations

from src.core.schemas import IterationRecord, TargetConfig, ThresholdConfig, WaveformMetrics, SimulationMetrics
from src.utils.logger import get_logger

log = get_logger(__name__)


class ConvergenceAgent:
    """
    Decides whether to halt the optimization loop.
    """

    def __init__(
        self,
        thresholds: ThresholdConfig | None = None,
        targets: TargetConfig | None = None,
    ) -> None:
        self.thresholds = thresholds or ThresholdConfig()
        self.targets = targets or TargetConfig()

    def check(
        self,
        current: IterationRecord,
        history: list[IterationRecord],
    ) -> tuple[bool, str | None]:
        """
        Check convergence conditions.
        Returns (is_converged, stop_reason).
        """
        if not current.waveform or not current.simulation:
            return False, None

        # Condition 1: Check if all targets are met
        if self._check_targets_met(current.waveform, current.simulation):
            return True, "all_targets_met"

        # Condition 2: Max iterations reached
        if current.iteration_number >= self.thresholds.max_iterations:
            return True, "max_iterations_reached"

        # Condition 3: Check for stagnation (stalled improvement)
        if len(history) >= self.thresholds.patience:
            # Look at the last N iterations including current
            # Since current is not in history yet during the orchestrator loop check,
            # we consider current's comparison + the last (patience - 1) comparisons from history
            recent_comparisons = []
            if current.comparison:
                recent_comparisons.append(current.comparison)
            
            # Add from history backwards
            for record in reversed(history):
                if record.comparison:
                    recent_comparisons.append(record.comparison)
                if len(recent_comparisons) >= self.thresholds.patience:
                    break

            if len(recent_comparisons) >= self.thresholds.patience:
                stalled = True
                for comp in recent_comparisons[:self.thresholds.patience]:
                    if comp.improvement_pct >= self.thresholds.min_improvement_pct:
                        stalled = False
                        break
                
                if stalled:
                    return True, "improvement_stalled"

        return False, None

    def _check_targets_met(
        self,
        waveform: WaveformMetrics,
        simulation: SimulationMetrics,
    ) -> bool:
        """Return True if all critical metrics meet their targets (within some tolerance)."""
        # Define acceptable tolerances
        delay_tol = 10.0
        power_tol = 0.05
        duty_tol = 0.02
        jitter_tol = 2.0

        if simulation.delay_ps > self.targets.delay_ps + delay_tol:
            return False
            
        if simulation.total_power_mw > (self.targets.dynamic_power_mw + self.targets.static_power_mw + self.targets.leakage_power_mw) + power_tol:
            return False
            
        if abs(waveform.duty_cycle - self.targets.duty_cycle) > duty_tol:
            return False
            
        if waveform.jitter_ps > self.targets.jitter_ps + jitter_tol:
            return False

        return True
