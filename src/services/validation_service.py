"""
JEDAI Validation Service

Orchestrates waveform parsing and validation: takes a file path,
selects the right parser, runs the clock validation agent, and
returns validated metrics or raises on invalid waveforms.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.agents.clock_validation_agent import ClockValidationAgent
from src.core.schemas import WaveformMetrics
from src.parsers.waveform_parser import get_waveform_parser
from src.utils.logger import get_logger

log = get_logger(__name__)


class ValidationService:
    """
    High-level service for waveform validation.

    Usage:
        svc = ValidationService()
        metrics = svc.validate_file(Path("data/synthetic/perfect_clock/waveform.json"))
    """

    def __init__(self, thresholds: dict | None = None) -> None:
        self.agent = ClockValidationAgent(thresholds=thresholds)

    def validate_file(self, waveform_path: Path) -> WaveformMetrics:
        """
        Parse and validate a waveform file.

        Args:
            waveform_path: Path to a waveform JSON or CSV file.

        Returns:
            WaveformMetrics with quality score and pass/fail status.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the waveform is invalid and cannot be analyzed.
        """
        log.info("validation_started", path=str(waveform_path))

        # Parse the file into numpy arrays
        parser = get_waveform_parser(waveform_path)
        time, voltage = parser.parse(waveform_path)

        log.info(
            "waveform_parsed",
            samples=len(time),
            duration_s=float(time[-1] - time[0]) if len(time) > 1 else 0,
        )

        # Run validation
        metrics = self.agent.validate(time, voltage)

        log.info(
            "validation_complete",
            quality_score=metrics.quality_score,
            is_valid=metrics.is_valid,
            frequency_mhz=metrics.frequency_mhz,
            duty_cycle=metrics.duty_cycle,
        )

        return metrics

    def validate_arrays(
        self,
        time: np.ndarray,
        voltage: np.ndarray,
    ) -> WaveformMetrics:
        """
        Validate raw numpy arrays directly.

        Args:
            time: Time points in seconds.
            voltage: Voltage points in volts.

        Returns:
            WaveformMetrics with quality score and pass/fail status.
        """
        return self.agent.validate(time, voltage)
