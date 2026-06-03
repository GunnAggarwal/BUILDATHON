"""
JEDAI — Simulation Log Text Parser

Regex-based extraction of simulation metrics from Spectre-like plain-text
log files.  Handles lines such as::

    delay = 150.0 ps
    power = 0.5 mW
    gain = 20.0 dB
    phase_margin = 65.0 deg
    bandwidth = 500 MHz
    slew_rate = 800 V/us

Returns a :class:`~src.core.schemas.SimulationMetrics` instance populated
with whatever fields were found; all others keep their schema defaults.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.core.schemas import SimulationMetrics
from src.utils.logger import get_logger

log = get_logger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Each entry: (compiled regex, SimulationMetrics field name)
# The regex should have a named group ``value`` capturing the numeric part.
# We support optional whitespace around ``=`` or ``:`` delimiters.

_METRIC_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # ----- delay -----
    (re.compile(
        r"(?:propagation\s+)?delay\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*ps",
        re.IGNORECASE,
    ), "delay_ps"),
    (re.compile(
        r"tpd\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*ps",
        re.IGNORECASE,
    ), "delay_ps"),

    # ----- dynamic power -----
    (re.compile(
        r"(?:dynamic[\s_]*)?power\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*mW",
        re.IGNORECASE,
    ), "dynamic_power_mw"),
    (re.compile(
        r"switching[\s_]*power\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*mW",
        re.IGNORECASE,
    ), "dynamic_power_mw"),
    (re.compile(
        r"dynamic[\s_]*power\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*mW",
        re.IGNORECASE,
    ), "dynamic_power_mw"),

    # ----- static power -----
    (re.compile(
        r"static[\s_]*power\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*mW",
        re.IGNORECASE,
    ), "static_power_mw"),

    # ----- leakage power -----
    (re.compile(
        r"leakage[\s_]*(?:power)?\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*mW",
        re.IGNORECASE,
    ), "leakage_power_mw"),

    # ----- gain -----
    (re.compile(
        r"(?:voltage\s+)?gain\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*dB",
        re.IGNORECASE,
    ), "gain_db"),

    # ----- bandwidth -----
    (re.compile(
        r"(?:3[\s-]*dB\s+)?bandwidth\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*MHz",
        re.IGNORECASE,
    ), "bandwidth_mhz"),
    (re.compile(
        r"bw\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*MHz",
        re.IGNORECASE,
    ), "bandwidth_mhz"),

    # ----- phase margin -----
    (re.compile(
        r"phase[\s_]*margin\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*(?:deg|degrees?|°)",
        re.IGNORECASE,
    ), "phase_margin_deg"),
    (re.compile(
        r"pm\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*(?:deg|degrees?|°)",
        re.IGNORECASE,
    ), "phase_margin_deg"),

    # ----- slew rate -----
    (re.compile(
        r"slew[\s_]*rate\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*V/[uµ]s",
        re.IGNORECASE,
    ), "slew_rate_vus"),
    (re.compile(
        r"sr\s*[=:]\s*(?P<value>[\d.eE+\-]+)\s*V/[uµ]s",
        re.IGNORECASE,
    ), "slew_rate_vus"),
]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def parse_simulation_log(path: Path | str) -> SimulationMetrics:
    """Extract simulation metrics from a Spectre-like text log.

    Scans every line of the file against a library of regex patterns.
    Each pattern maps to a :class:`SimulationMetrics` field.  The
    **first** match for a given field wins; later matches for the same
    field are ignored (with a debug log).

    Args:
        path: Path to the simulation log file (``.txt``, ``.log``, etc.).

    Returns:
        A validated :class:`SimulationMetrics` instance.  Fields not
        found in the log receive their Pydantic defaults (``0.0`` for
        required numeric fields, ``None`` for optional ones).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If absolutely no metrics could be extracted.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Simulation log file not found: {path}")

    log.debug("parsing_simulation_log", path=str(path))

    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()

    extracted: dict[str, float] = {}
    matched_lines: dict[str, str] = {}  # field → matched line text

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue

        for pattern, field_name in _METRIC_PATTERNS:
            if field_name in extracted:
                # Already matched — skip (first match wins)
                continue
            match = pattern.search(stripped)
            if match:
                try:
                    value = float(match.group("value"))
                    extracted[field_name] = value
                    matched_lines[field_name] = stripped
                    log.debug(
                        "metric_extracted",
                        field=field_name,
                        value=value,
                        line=stripped,
                    )
                except (ValueError, IndexError) as exc:
                    log.warning(
                        "metric_parse_error",
                        field=field_name,
                        line=stripped,
                        error=str(exc),
                    )

    if not extracted:
        raise ValueError(
            f"No simulation metrics could be extracted from {path}. "
            "Check that the log contains lines like 'delay = 150.0 ps'."
        )

    # Build kwargs with defaults for missing fields
    kwargs: dict[str, Any] = {
        "delay_ps": extracted.get("delay_ps", 0.0),
        "dynamic_power_mw": extracted.get("dynamic_power_mw", 0.0),
        "static_power_mw": extracted.get("static_power_mw", 0.0),
        "leakage_power_mw": extracted.get("leakage_power_mw", 0.0),
        "gain_db": extracted.get("gain_db"),
        "bandwidth_mhz": extracted.get("bandwidth_mhz"),
        "phase_margin_deg": extracted.get("phase_margin_deg"),
        "slew_rate_vus": extracted.get("slew_rate_vus"),
    }

    metrics = SimulationMetrics(**kwargs)
    log.info(
        "simulation_log_parsed",
        path=str(path),
        fields_found=sorted(extracted.keys()),
        num_fields=len(extracted),
    )
    return metrics
