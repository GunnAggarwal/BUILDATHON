"""
JEDAI Memory Agent

High-level wrapper around the database repositories that gives the
rest of the system a clean, session-aware API for storing and querying
iteration history.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.core.constants import DEFAULT_DB_PATH
from src.core.schemas import IterationRecord, SimulationMetrics
from src.db.models import Base
from src.db.repositories import IterationRepository, MetricRepository
from src.db.session import get_engine, get_session, init_db
from src.utils.logger import get_logger

log = get_logger(__name__)


class MemoryAgent:
    """Persistent memory for the JEDAI optimisation loop.

    Wraps :class:`IterationRepository` and :class:`MetricRepository` so
    every other agent can store / query history without touching SQLAlchemy
    directly.

    Args:
        db_path: Optional path to the SQLite database file.  Defaults to
            :data:`src.core.constants.DEFAULT_DB_PATH`.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        resolved_path = db_path or DEFAULT_DB_PATH
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        db_url = f"sqlite:///{resolved_path}"

        self._engine = get_engine(db_url)
        init_db(self._engine)

        self._iter_repo = IterationRepository()
        self._metric_repo = MetricRepository()

        log.info("memory_agent_init", db_path=str(resolved_path))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def store(self, record: IterationRecord) -> None:
        """Persist an iteration record and its metric snapshots.

        Args:
            record: The :class:`IterationRecord` to store.
        """
        with get_session(self._engine) as session:
            db_id = self._iter_repo.save_iteration(session, record)

            # Save per-metric snapshots when simulation data is present
            if record.simulation is not None:
                targets_dict: dict[str, float] = {}
                # Populate targets from waveform + simulation if available
                if record.simulation:
                    for field in record.simulation.model_fields:
                        val = getattr(record.simulation, field, None)
                        if isinstance(val, (int, float)):
                            # We don't have target values here; leave empty
                            pass
                self._metric_repo.save_snapshot(
                    session, db_id, record.simulation, targets_dict or None
                )

        log.info(
            "memory_store_complete",
            iteration_id=record.iteration_id,
            iteration_number=record.iteration_number,
        )

    def get_history(self, limit: int = 50) -> list[IterationRecord]:
        """Return the most recent iteration records.

        Args:
            limit: Maximum number of records to return.

        Returns:
            List of :class:`IterationRecord` in chronological order.
        """
        with get_session(self._engine) as session:
            return self._iter_repo.get_all(session, limit=limit)

    def get_best(self, metric: str = "delay_ps") -> IterationRecord | None:
        """Return the iteration with the best (lowest) value for *metric*.

        Args:
            metric: Simulation-metric name (e.g. ``"delay_ps"``).

        Returns:
            The best :class:`IterationRecord`, or ``None`` if no data.
        """
        with get_session(self._engine) as session:
            return self._iter_repo.get_best_by_metric(session, metric)

    def get_latest(self) -> IterationRecord | None:
        """Return the most recent iteration record.

        Returns:
            The latest :class:`IterationRecord`, or ``None``.
        """
        with get_session(self._engine) as session:
            return self._iter_repo.get_latest(session)

    def get_summary_stats(self) -> dict[str, Any]:
        """Compute summary statistics across all stored iterations.

        Returns:
            Dict containing ``count`` and per-metric ``min``, ``max``,
            ``avg`` values for key simulation and waveform metrics.
        """
        with get_session(self._engine) as session:
            records = self._iter_repo.get_all(session, limit=10_000)

        if not records:
            return {"count": 0}

        # Metrics to summarise
        sim_fields = ["delay_ps", "dynamic_power_mw", "static_power_mw", "leakage_power_mw"]
        wave_fields = ["frequency_mhz", "duty_cycle", "rise_time_ps", "fall_time_ps",
                        "jitter_ps", "overshoot_pct", "undershoot_pct", "quality_score"]

        stats: dict[str, Any] = {"count": len(records)}

        def _collect(field: str, source_attr: str) -> None:
            """Collect min/max/avg for *field* from *source_attr* sub-model."""
            values: list[float] = []
            for rec in records:
                sub = getattr(rec, source_attr, None)
                if sub is not None:
                    val = getattr(sub, field, None)
                    if val is not None and isinstance(val, (int, float)):
                        values.append(float(val))
            if values:
                stats[field] = {
                    "min": round(min(values), 6),
                    "max": round(max(values), 6),
                    "avg": round(sum(values) / len(values), 6),
                    "samples": len(values),
                }

        for f in sim_fields:
            _collect(f, "simulation")
        for f in wave_fields:
            _collect(f, "waveform")

        log.info("memory_summary_stats", count=stats["count"])
        return stats

    def clear(self) -> None:
        """Delete all stored iterations and snapshots."""
        with get_session(self._engine) as session:
            count = self._iter_repo.delete_all(session)
        log.info("memory_cleared", deleted=count)
