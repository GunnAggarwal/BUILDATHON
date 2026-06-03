"""
JEDAI — Cadence Ocean Script Output Parser

**Stub implementation** — the full Ocean parser will be implemented in
Phase 10 when Cadence tool integration is added.

Ocean is Cadence's scripting language (SKILL-based) for driving
simulations and extracting results from the Analog Design Environment
(ADE).  This parser will handle Ocean script output files and
calculator expressions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.schemas import SimulationMetrics


class OceanParser:
    """Parser for Cadence Ocean script output and result files.

    .. warning::
        This is a **stub**.  All methods raise :class:`NotImplementedError`
        and will be implemented in Phase 10.

    Planned capabilities:
    * Parse Ocean script ``.ocn`` output logs
    * Extract measurement results from ``getData`` / ``value`` calls
    * Parse ADE-XL result summaries
    * Read corner/Monte-Carlo sweep tables
    """

    def parse_output(self, path: Path | str) -> SimulationMetrics:
        """Parse an Ocean script output file into SimulationMetrics.

        Args:
            path: Path to the Ocean output file.

        Raises:
            NotImplementedError: Always — stub for Phase 10.
        """
        raise NotImplementedError("Ocean parser will be implemented in Phase 10")

    def parse_measurements(self, path: Path | str) -> dict[str, float]:
        """Extract named measurements from Ocean output.

        Args:
            path: Path to the Ocean output file.

        Raises:
            NotImplementedError: Always — stub for Phase 10.
        """
        raise NotImplementedError("Ocean parser will be implemented in Phase 10")

    def parse_sweep_table(self, path: Path | str) -> list[dict[str, Any]]:
        """Parse a parametric sweep or corner table from Ocean output.

        Args:
            path: Path to the Ocean sweep output file.

        Raises:
            NotImplementedError: Always — stub for Phase 10.
        """
        raise NotImplementedError("Ocean parser will be implemented in Phase 10")

    def extract_expressions(self, path: Path | str) -> dict[str, str]:
        """Extract Ocean calculator expressions from an ``.ocn`` script.

        Args:
            path: Path to the Ocean script file.

        Raises:
            NotImplementedError: Always — stub for Phase 10.
        """
        raise NotImplementedError("Ocean parser will be implemented in Phase 10")
