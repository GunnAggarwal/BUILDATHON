"""
JEDAI Database Repositories

Data-access layer that converts between Pydantic domain models and
SQLAlchemy ORM models.  Every public method takes an explicit
:class:`sqlalchemy.orm.Session` so callers control transaction scope.
"""

from __future__ import annotations

from typing import Any, Optional

from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from src.core.schemas import (
    ComparisonResult,
    DesignParameters,
    IterationRecord,
    Recommendation,
    RootCauseReport,
    SimulationMetrics,
    WaveformMetrics,
)
from src.db.models import IterationModel, MetricSnapshotModel
from src.utils.logger import get_logger

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def _record_to_orm(record: IterationRecord) -> IterationModel:
    """Convert a Pydantic :class:`IterationRecord` to an ORM model instance."""
    return IterationModel(
        iteration_id=record.iteration_id,
        iteration_number=record.iteration_number,
        timestamp=record.timestamp,
        design_name=record.design_name,
        input_source=record.input_source,
        design_params=record.design_params.model_dump() if record.design_params else None,
        waveform_metrics=record.waveform.model_dump() if record.waveform else None,
        simulation_metrics=record.simulation.model_dump() if record.simulation else None,
        root_cause=record.root_cause.model_dump() if record.root_cause else None,
        recommendations=[r.model_dump() for r in record.recommendations] if record.recommendations else None,
        comparison=record.comparison.model_dump() if record.comparison else None,
        status=record.status,
        converged=record.converged,
        stop_reason=record.stop_reason,
        notes=record.notes,
    )


def _orm_to_record(model: IterationModel) -> IterationRecord:
    """Convert an ORM :class:`IterationModel` back to a Pydantic model."""
    return IterationRecord(
        iteration_id=model.iteration_id,
        iteration_number=model.iteration_number,
        timestamp=model.timestamp,
        design_name=model.design_name,
        input_source=model.input_source,
        design_params=DesignParameters(**model.design_params) if model.design_params else None,
        waveform=WaveformMetrics(**model.waveform_metrics) if model.waveform_metrics else None,
        simulation=SimulationMetrics(**model.simulation_metrics) if model.simulation_metrics else None,
        root_cause=RootCauseReport(**model.root_cause) if model.root_cause else None,
        recommendations=[Recommendation(**r) for r in model.recommendations] if model.recommendations else [],
        comparison=ComparisonResult(**model.comparison) if model.comparison else None,
        status=model.status,
        converged=model.converged,
        stop_reason=model.stop_reason,
        notes=model.notes,
    )


# ---------------------------------------------------------------------------
# IterationRepository
# ---------------------------------------------------------------------------

class IterationRepository:
    """CRUD operations for :class:`IterationModel` rows.

    All methods accept an explicit ``session`` parameter so the caller
    controls the transaction boundary.
    """

    def save_iteration(self, session: Session, record: IterationRecord) -> int:
        """Persist an :class:`IterationRecord`.

        Args:
            session: Active SQLAlchemy session.
            record: The iteration to save.

        Returns:
            The auto-generated primary-key ``id`` of the new row.
        """
        orm_obj = _record_to_orm(record)
        session.add(orm_obj)
        session.flush()  # populate orm_obj.id
        log.info(
            "iteration_saved",
            db_id=orm_obj.id,
            iteration_id=record.iteration_id,
            iteration_number=record.iteration_number,
        )
        return orm_obj.id

    def get_all(self, session: Session, limit: int = 100) -> list[IterationRecord]:
        """Return all iterations ordered by iteration_number (ascending).

        Args:
            session: Active SQLAlchemy session.
            limit: Maximum rows to return.

        Returns:
            List of :class:`IterationRecord` instances.
        """
        rows = (
            session.query(IterationModel)
            .order_by(IterationModel.iteration_number.asc())
            .limit(limit)
            .all()
        )
        return [_orm_to_record(r) for r in rows]

    def get_by_id(self, session: Session, iteration_id: str) -> IterationRecord | None:
        """Look up an iteration by its short ``iteration_id``.

        Args:
            session: Active SQLAlchemy session.
            iteration_id: The 8-char UUID prefix.

        Returns:
            The matching :class:`IterationRecord`, or ``None``.
        """
        row = (
            session.query(IterationModel)
            .filter(IterationModel.iteration_id == iteration_id)
            .first()
        )
        return _orm_to_record(row) if row else None

    def get_best_by_metric(
        self, session: Session, metric_name: str
    ) -> IterationRecord | None:
        """Return the iteration with the lowest value for *metric_name*.

        The metric is looked up inside the ``simulation_metrics`` JSON
        column using SQLite JSON functions.

        Args:
            session: Active SQLAlchemy session.
            metric_name: A key inside the ``simulation_metrics`` JSON
                (e.g. ``"delay_ps"``).

        Returns:
            The best :class:`IterationRecord`, or ``None``.
        """
        # Use SQLite JSON extraction via json_extract
        json_path = f"$.{metric_name}"
        rows = (
            session.query(IterationModel)
            .filter(IterationModel.simulation_metrics.isnot(None))
            .order_by(func.json_extract(IterationModel.simulation_metrics, json_path).asc())
            .limit(1)
            .all()
        )
        return _orm_to_record(rows[0]) if rows else None

    def get_latest(self, session: Session) -> IterationRecord | None:
        """Return the most recent iteration (highest iteration_number).

        Args:
            session: Active SQLAlchemy session.

        Returns:
            The latest :class:`IterationRecord`, or ``None``.
        """
        row = (
            session.query(IterationModel)
            .order_by(desc(IterationModel.iteration_number))
            .first()
        )
        return _orm_to_record(row) if row else None

    def delete_all(self, session: Session) -> int:
        """Delete every iteration (and cascaded snapshots).

        Args:
            session: Active SQLAlchemy session.

        Returns:
            Number of rows deleted.
        """
        count = session.query(IterationModel).delete()
        log.info("iterations_deleted", count=count)
        return count


# ---------------------------------------------------------------------------
# MetricRepository
# ---------------------------------------------------------------------------

class MetricRepository:
    """CRUD operations for per-metric snapshot rows."""

    def save_snapshot(
        self,
        session: Session,
        iteration_db_id: int,
        metrics: SimulationMetrics,
        targets: dict[str, float] | None = None,
    ) -> int:
        """Save individual metric snapshots for an iteration.

        Creates one :class:`MetricSnapshotModel` row per non-``None``
        metric field on *metrics*.

        Args:
            session: Active SQLAlchemy session.
            iteration_db_id: The ``id`` (PK) of the parent
                :class:`IterationModel`.
            metrics: Simulation metrics to snapshot.
            targets: Optional dict mapping metric names to target values.

        Returns:
            Number of snapshot rows created.
        """
        targets = targets or {}
        count = 0

        for field_name in metrics.model_fields:
            value = getattr(metrics, field_name)
            if value is None:
                continue
            if not isinstance(value, (int, float)):
                continue  # skip non-numeric (e.g. property)

            target_val = targets.get(field_name)
            delta = None
            if target_val is not None and target_val != 0:
                delta = round(((value - target_val) / abs(target_val)) * 100.0, 4)

            snap = MetricSnapshotModel(
                iteration_id=iteration_db_id,
                metric_name=field_name,
                value=float(value),
                target_value=float(target_val) if target_val is not None else None,
                delta_from_target=delta,
            )
            session.add(snap)
            count += 1

        session.flush()
        log.info("metric_snapshots_saved", count=count, iteration_db_id=iteration_db_id)
        return count

    def get_metric_history(
        self, session: Session, metric_name: str
    ) -> list[dict[str, Any]]:
        """Return chronological history for a single metric.

        Args:
            session: Active SQLAlchemy session.
            metric_name: The metric to query.

        Returns:
            List of dicts with ``iteration_number``, ``value``,
            ``target_value``, and ``delta_from_target`` keys.
        """
        rows = (
            session.query(MetricSnapshotModel)
            .join(IterationModel, MetricSnapshotModel.iteration_id == IterationModel.id)
            .filter(MetricSnapshotModel.metric_name == metric_name)
            .order_by(IterationModel.iteration_number.asc())
            .all()
        )

        results: list[dict[str, Any]] = []
        for snap in rows:
            results.append({
                "iteration_number": snap.iteration.iteration_number,
                "value": snap.value,
                "target_value": snap.target_value,
                "delta_from_target": snap.delta_from_target,
            })

        return results
