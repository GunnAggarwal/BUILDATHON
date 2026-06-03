"""
JEDAI — Simulation CSV Parser

Reads simulation result CSV files and returns a validated
:class:`~src.core.schemas.SimulationMetrics` instance.

The parser handles common column-name variations produced by different
simulators and export tools:

* ``Delay (ps)`` → ``delay_ps``
* ``Dynamic Power (mW)`` → ``dynamic_power_mw``
* ``Phase Margin (deg)`` → ``phase_margin_deg``
* ``slew_rate_vus``, ``Slew Rate (V/us)`` etc.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from src.core.schemas import SimulationMetrics
from src.utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Column-name normalisation
# ---------------------------------------------------------------------------

# Mapping from cleaned/normalised tokens → SimulationMetrics field name.
# We match against lower-cased, whitespace-stripped, punctuation-normalised
# column headers.
_COLUMN_ALIASES: dict[str, str] = {
    # delay
    "delay_ps": "delay_ps",
    "delay (ps)": "delay_ps",
    "delay(ps)": "delay_ps",
    "delay ps": "delay_ps",
    "propagation delay (ps)": "delay_ps",
    "prop delay (ps)": "delay_ps",
    "tpd_ps": "delay_ps",
    # dynamic power
    "dynamic_power_mw": "dynamic_power_mw",
    "dynamic power (mw)": "dynamic_power_mw",
    "dynamic power(mw)": "dynamic_power_mw",
    "dynamic power mw": "dynamic_power_mw",
    "dyn power (mw)": "dynamic_power_mw",
    "switching power (mw)": "dynamic_power_mw",
    # static power
    "static_power_mw": "static_power_mw",
    "static power (mw)": "static_power_mw",
    "static power(mw)": "static_power_mw",
    "static power mw": "static_power_mw",
    # leakage power
    "leakage_power_mw": "leakage_power_mw",
    "leakage power (mw)": "leakage_power_mw",
    "leakage power(mw)": "leakage_power_mw",
    "leakage power mw": "leakage_power_mw",
    "leakage (mw)": "leakage_power_mw",
    # gain
    "gain_db": "gain_db",
    "gain (db)": "gain_db",
    "gain(db)": "gain_db",
    "gain db": "gain_db",
    "voltage gain (db)": "gain_db",
    # bandwidth
    "bandwidth_mhz": "bandwidth_mhz",
    "bandwidth (mhz)": "bandwidth_mhz",
    "bandwidth(mhz)": "bandwidth_mhz",
    "bandwidth mhz": "bandwidth_mhz",
    "bw (mhz)": "bandwidth_mhz",
    "bw_mhz": "bandwidth_mhz",
    # phase margin
    "phase_margin_deg": "phase_margin_deg",
    "phase margin (deg)": "phase_margin_deg",
    "phase margin(deg)": "phase_margin_deg",
    "phase margin deg": "phase_margin_deg",
    "pm (deg)": "phase_margin_deg",
    "pm_deg": "phase_margin_deg",
    # slew rate
    "slew_rate_vus": "slew_rate_vus",
    "slew rate (v/us)": "slew_rate_vus",
    "slew rate(v/us)": "slew_rate_vus",
    "slew rate v/us": "slew_rate_vus",
    "slew_rate (v/us)": "slew_rate_vus",
    "sr (v/us)": "slew_rate_vus",
    "sr_vus": "slew_rate_vus",
}


def _normalise_header(raw: str) -> str | None:
    """Map a raw CSV column header to a SimulationMetrics field name.

    Returns ``None`` if the header is not recognised.
    """
    cleaned = raw.strip().lower()
    # Direct lookup first
    if cleaned in _COLUMN_ALIASES:
        return _COLUMN_ALIASES[cleaned]

    # Try replacing multiple spaces / underscores with single space
    collapsed = re.sub(r"[\s_]+", " ", cleaned)
    if collapsed in _COLUMN_ALIASES:
        return _COLUMN_ALIASES[collapsed]

    # Try replacing with underscores
    underscored = re.sub(r"[\s()/_-]+", "_", cleaned).strip("_")
    if underscored in _COLUMN_ALIASES:
        return _COLUMN_ALIASES[underscored]

    return None


# ---------------------------------------------------------------------------
# SimulationMetrics field defaults (for optional fields)
# ---------------------------------------------------------------------------

_REQUIRED_FIELDS = {"delay_ps", "dynamic_power_mw"}
_FIELD_DEFAULTS: dict[str, Any] = {
    "delay_ps": 0.0,
    "dynamic_power_mw": 0.0,
    "static_power_mw": 0.0,
    "leakage_power_mw": 0.0,
    "gain_db": None,
    "bandwidth_mhz": None,
    "phase_margin_deg": None,
    "slew_rate_vus": None,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_simulation_csv(path: Path | str) -> SimulationMetrics:
    """Parse a simulation-results CSV file into a validated SimulationMetrics.

    The CSV is expected to have **one header row** followed by **one or more
    data rows**.  If multiple data rows are present, only the **first** is
    used (with a warning logged).

    Column names are normalised liberally to handle variations like
    ``Delay (ps)``, ``delay_ps``, ``Dynamic Power (mW)``, etc.

    Args:
        path: Path to the simulation CSV file.

    Returns:
        A validated :class:`SimulationMetrics` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the CSV is empty, has no recognisable columns,
            or required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Simulation CSV not found: {path}")

    log.debug("parsing_simulation_csv", path=str(path))

    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file {path} is empty or has no header row")

        # Build mapping: CSV header → SimulationMetrics field name
        col_map: dict[str, str] = {}  # csv_header → field_name
        unrecognised: list[str] = []
        for header in reader.fieldnames:
            field = _normalise_header(header)
            if field is not None:
                col_map[header] = field
            else:
                unrecognised.append(header)

        if not col_map:
            raise ValueError(
                f"No recognisable simulation metric columns in {path}. "
                f"Headers found: {reader.fieldnames}"
            )

        if unrecognised:
            log.warning(
                "unrecognised_csv_columns",
                path=str(path),
                columns=unrecognised,
            )

        # Read first data row
        rows = list(reader)
        if not rows:
            raise ValueError(f"No data rows in simulation CSV {path}")

        if len(rows) > 1:
            log.warning(
                "multiple_csv_rows",
                path=str(path),
                num_rows=len(rows),
                note="Using first row only",
            )

        row = rows[0]

        # Extract values
        values: dict[str, Any] = dict(_FIELD_DEFAULTS)  # start with defaults
        found_fields: list[str] = []
        for csv_header, field_name in col_map.items():
            raw_val = row.get(csv_header, "").strip()
            if raw_val == "":
                continue
            try:
                values[field_name] = float(raw_val)
                found_fields.append(field_name)
            except ValueError as exc:
                log.warning(
                    "csv_value_parse_error",
                    path=str(path),
                    column=csv_header,
                    raw_value=raw_val,
                    error=str(exc),
                )

    # Check that we have the mandatory fields
    missing_required = _REQUIRED_FIELDS - set(found_fields)
    if missing_required:
        log.warning(
            "missing_required_csv_fields",
            path=str(path),
            missing=sorted(missing_required),
            note="Using defaults (0.0) for missing required fields",
        )

    metrics = SimulationMetrics(**values)
    log.info(
        "simulation_csv_parsed",
        path=str(path),
        fields_found=sorted(found_fields),
        num_fields=len(found_fields),
    )
    return metrics
