"""
JEDAI — Waveform Parsers

Provides an abstract base class ``WaveformParser`` and two concrete
implementations for loading raw time-voltage data:

* ``JsonWaveformParser``  — reads WaveformData JSON files
* ``CsvWaveformParser``   — reads CSV files with ``time`` and ``voltage``
                            columns

A factory function ``get_waveform_parser`` automatically selects the
correct parser based on the file extension.
"""

from __future__ import annotations

import abc
import csv
import json
from pathlib import Path

import numpy as np

from src.utils.logger import get_logger

log = get_logger(__name__)


class WaveformParser(abc.ABC):
    """Abstract base class for waveform file parsers.

    Every concrete parser must implement :meth:`parse`, which reads a
    file from disk and returns the raw time and voltage arrays.
    """

    @abc.abstractmethod
    def parse(self, path: Path | str) -> tuple[np.ndarray, np.ndarray]:
        """Parse a waveform file and return ``(time_s, voltage_v)`` arrays.

        Args:
            path: Path to the waveform file.

        Returns:
            A tuple of two 1-D numpy float64 arrays:
            ``(time_s, voltage_v)`` with matching lengths.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file content is invalid or incomplete.
        """
        ...


class JsonWaveformParser(WaveformParser):
    """Parser for WaveformData JSON files.

    Expected JSON schema (matches ``WaveformData.model_dump()``):

    .. code-block:: json

        {
            "time_s": [0.0, 1e-11, ...],
            "voltage_v": [0.0, 0.1, ...],
            "sample_rate_hz": 1e10,
            "label": "clock_out"
        }
    """

    def parse(self, path: Path | str) -> tuple[np.ndarray, np.ndarray]:
        """Read a WaveformData JSON file and return numpy arrays.

        Args:
            path: Path to the ``.json`` waveform file.

        Returns:
            ``(time_s, voltage_v)`` as 1-D float64 numpy arrays.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required keys are missing or array lengths
                differ.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Waveform JSON file not found: {path}")

        log.debug("parsing_json_waveform", path=str(path))

        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        if not isinstance(data, dict):
            raise ValueError(
                f"Expected a JSON object (dict) in {path}, got {type(data).__name__}"
            )

        for key in ("time_s", "voltage_v"):
            if key not in data:
                raise ValueError(f"Missing required key '{key}' in {path}")

        time_s = np.asarray(data["time_s"], dtype=np.float64)
        voltage_v = np.asarray(data["voltage_v"], dtype=np.float64)

        if time_s.ndim != 1 or voltage_v.ndim != 1:
            raise ValueError(
                f"time_s and voltage_v must be 1-D arrays (got ndim "
                f"{time_s.ndim} and {voltage_v.ndim}) in {path}"
            )

        if len(time_s) != len(voltage_v):
            raise ValueError(
                f"Array length mismatch in {path}: time_s has {len(time_s)} "
                f"points, voltage_v has {len(voltage_v)}"
            )

        if len(time_s) == 0:
            raise ValueError(f"Empty waveform arrays in {path}")

        log.info(
            "json_waveform_parsed",
            path=str(path),
            num_points=len(time_s),
            label=data.get("label", "unknown"),
        )
        return time_s, voltage_v


class CsvWaveformParser(WaveformParser):
    """Parser for CSV waveform files.

    The CSV must contain at least two columns whose headers (case-insensitive,
    stripped) include ``time`` and ``voltage``.  Common acceptable headers:

    * ``time``, ``time_s``, ``Time (s)``
    * ``voltage``, ``voltage_v``, ``Voltage (V)``
    """

    # Canonical name → set of acceptable column header variants (lower-cased)
    _TIME_ALIASES: set[str] = {
        "time", "time_s", "time (s)", "time(s)", "t", "t_s",
    }
    _VOLTAGE_ALIASES: set[str] = {
        "voltage", "voltage_v", "voltage (v)", "voltage(v)", "v", "v_v",
    }

    def parse(self, path: Path | str) -> tuple[np.ndarray, np.ndarray]:
        """Read a CSV waveform file and return numpy arrays.

        Args:
            path: Path to the ``.csv`` waveform file.

        Returns:
            ``(time_s, voltage_v)`` as 1-D float64 numpy arrays.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If required columns are missing or data is invalid.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Waveform CSV file not found: {path}")

        log.debug("parsing_csv_waveform", path=str(path))

        with open(path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file {path} appears to be empty or has no header row")

            # Map headers to canonical names
            header_map: dict[str, str] = {}  # canonical → actual header name
            for header in reader.fieldnames:
                clean = header.strip().lower()
                if clean in self._TIME_ALIASES:
                    header_map["time"] = header
                elif clean in self._VOLTAGE_ALIASES:
                    header_map["voltage"] = header

            if "time" not in header_map:
                raise ValueError(
                    f"No time column found in {path}. "
                    f"Headers: {reader.fieldnames}. "
                    f"Accepted: {sorted(self._TIME_ALIASES)}"
                )
            if "voltage" not in header_map:
                raise ValueError(
                    f"No voltage column found in {path}. "
                    f"Headers: {reader.fieldnames}. "
                    f"Accepted: {sorted(self._VOLTAGE_ALIASES)}"
                )

            time_col = header_map["time"]
            volt_col = header_map["voltage"]

            time_vals: list[float] = []
            volt_vals: list[float] = []

            for row_num, row in enumerate(reader, start=2):  # row 1 is header
                try:
                    time_vals.append(float(row[time_col]))
                    volt_vals.append(float(row[volt_col]))
                except (ValueError, TypeError) as exc:
                    raise ValueError(
                        f"Invalid numeric value at row {row_num} in {path}: {exc}"
                    ) from exc

        if not time_vals:
            raise ValueError(f"No data rows found in CSV {path}")

        time_s = np.asarray(time_vals, dtype=np.float64)
        voltage_v = np.asarray(volt_vals, dtype=np.float64)

        log.info(
            "csv_waveform_parsed",
            path=str(path),
            num_points=len(time_s),
        )
        return time_s, voltage_v


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_PARSER_MAP: dict[str, type[WaveformParser]] = {
    ".json": JsonWaveformParser,
    ".csv": CsvWaveformParser,
}


def get_waveform_parser(path: Path | str) -> WaveformParser:
    """Return the appropriate ``WaveformParser`` for the given file path.

    Selection is based on file extension:

    * ``.json`` → :class:`JsonWaveformParser`
    * ``.csv``  → :class:`CsvWaveformParser`

    Args:
        path: Path to the waveform file (must have a recognised extension).

    Returns:
        An instantiated parser.

    Raises:
        ValueError: If the extension is not supported.
    """
    ext = Path(path).suffix.lower()
    parser_cls = _PARSER_MAP.get(ext)
    if parser_cls is None:
        supported = ", ".join(sorted(_PARSER_MAP.keys()))
        raise ValueError(
            f"Unsupported waveform file extension '{ext}'. "
            f"Supported: {supported}"
        )
    return parser_cls()
