"""
JEDAI SQLAlchemy ORM Models

Defines the database schema for iteration records and metric snapshots
using SQLAlchemy 2.0's ``DeclarativeBase`` and ``Mapped`` typed columns.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Boolean
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """SQLAlchemy declarative base for all JEDAI ORM models."""
    pass


class IterationModel(Base):
    """Stores one complete optimization iteration.

    Core iteration data (design parameters, waveform metrics, simulation
    metrics, root-cause report, recommendations, comparison) are persisted
    as JSON blobs so the schema stays flexible while the Pydantic models
    evolve.
    """

    __tablename__ = "iterations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    iteration_id: Mapped[str] = mapped_column(String(16), unique=True, nullable=False)
    iteration_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    timestamp: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        default=lambda: datetime.now(timezone.utc).isoformat(),
    )
    design_name: Mapped[str] = mapped_column(String(128), nullable=False, default="6T_inverter_chain")
    input_source: Mapped[str] = mapped_column(String(64), nullable=False, default="synthetic")

    # JSON-serialised Pydantic model data
    design_params: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    waveform_metrics: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    simulation_metrics: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    root_cause: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    recommendations: Mapped[Optional[list[dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    comparison: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    # Status fields
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    converged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    stop_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)

    # Relationship to metric snapshots
    metric_snapshots: Mapped[list["MetricSnapshotModel"]] = relationship(
        "MetricSnapshotModel",
        back_populates="iteration",
        cascade="all, delete-orphan",
    )

    def __repr__(self) -> str:
        return (
            f"<IterationModel(id={self.id}, iter_num={self.iteration_number}, "
            f"status={self.status!r})>"
        )


class MetricSnapshotModel(Base):
    """Individual metric value captured during an iteration.

    Provides a normalised view for efficient per-metric queries and
    historical trend analysis.
    """

    __tablename__ = "metric_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    iteration_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("iterations.id", ondelete="CASCADE"), nullable=False, index=True
    )
    metric_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    target_value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    delta_from_target: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Back-reference
    iteration: Mapped["IterationModel"] = relationship(
        "IterationModel", back_populates="metric_snapshots"
    )

    def __repr__(self) -> str:
        return (
            f"<MetricSnapshotModel(metric={self.metric_name!r}, value={self.value})>"
        )
