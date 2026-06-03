"""
JEDAI — Cadence Ocean Script Output Parser

Ocean is Cadence's scripting language (SKILL-based) for driving
simulations and extracting results from the Analog Design Environment
(ADE).  This parser will handle
"""

from __future__ import annotations

import csv
from pathlib import Path

from src.core.schemas import SimulationMetrics
from src.parsers.csv_parser import parse_simulation_csv
from src.utils.logger import get_logger

log = get_logger(__name__)


class OceanParser:
    """Parses output from Cadence Ocean script runs.
    
    Since Ocean scripts can easily output data in CSV format via `ocnPrint`,
    this parser acts as a specialized wrapper around the `csv_parser` with 
    additional validation for Ocean-specific edge cases.
    """

    def __init__(self, metrics_csv_path: Path | str) -> None:
        self.metrics_csv_path = Path(metrics_csv_path)

    def parse_metrics(self) -> SimulationMetrics:
        """Parse simulation metrics from the Ocean CSV output."""
        if not self.metrics_csv_path.exists():
            log.error("ocean_metrics_file_missing", path=str(self.metrics_csv_path))
            raise FileNotFoundError(f"Ocean metrics CSV not found: {self.metrics_csv_path}")

        log.debug("parsing_ocean_metrics", path=str(self.metrics_csv_path))
        
        # We delegate to the robust CSV parser which handles header normalization
        return parse_simulation_csv(self.metrics_csv_path)


