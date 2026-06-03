"""
JEDAI Pipeline State

Mutable state object that tracks the current optimization run,
holding iteration history, configuration, and convergence status.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.core.schemas import (
    DesignParameters,
    IterationRecord,
    LLMConfig,
    TargetConfig,
    ThresholdConfig,
)


@dataclass
class PipelineState:
    """
    Holds all mutable state for one optimization run.

    The orchestrator creates one PipelineState at startup and passes it
    through the agent chain.  Each agent reads what it needs and writes
    its results back into the state.
    """

    # ---- Configuration ----
    targets: TargetConfig = field(default_factory=TargetConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    llm_config: LLMConfig = field(default_factory=LLMConfig)

    # ---- Current iteration ----
    current_iteration: int = 0
    current_params: Optional[DesignParameters] = None
    current_record: Optional[IterationRecord] = None

    # ---- History ----
    history: list[IterationRecord] = field(default_factory=list)

    # ---- Convergence tracking ----
    converged: bool = False
    stop_reason: Optional[str] = None
    stall_counter: int = 0  # How many iterations with <threshold improvement

    # ---- Paths ----
    scenario_name: str = "default"
    input_dir: Optional[Path] = None
    output_dir: Optional[Path] = None
    db_path: Optional[Path] = None

    # ---- Runtime flags ----
    use_llm: bool = True
    dry_run: bool = False
    verbose: bool = False

    @property
    def iteration_count(self) -> int:
        """Number of completed iterations."""
        return len(self.history)

    @property
    def best_iteration(self) -> Optional[IterationRecord]:
        """
        Return the iteration with the best overall metrics.
        Uses the comparison improvement_pct as the ranking criterion.
        """
        if not self.history:
            return None

        best = self.history[0]
        for record in self.history[1:]:
            if (
                record.comparison
                and best.comparison
                and record.comparison.improvement_pct > best.comparison.improvement_pct
            ):
                best = record
        return best

    @property
    def last_record(self) -> Optional[IterationRecord]:
        """Return the most recent iteration record."""
        return self.history[-1] if self.history else None

    def add_record(self, record: IterationRecord) -> None:
        """Append a completed iteration record to history."""
        self.history.append(record)
        self.current_iteration = record.iteration_number + 1

    def should_stop(self) -> bool:
        """Check if the optimization loop should stop."""
        if self.converged:
            return True
        if self.current_iteration >= self.thresholds.max_iterations:
            self.stop_reason = "max_iterations_reached"
            return True
        if self.stall_counter >= self.thresholds.patience:
            self.stop_reason = "improvement_stalled"
            return True
        return False
