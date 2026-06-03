"""
Tests for data parsers (waveform, CSV, TXT).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.parsers.waveform_parser import JsonWaveformParser, CsvWaveformParser, get_waveform_parser
from src.parsers.csv_parser import parse_simulation_csv
from src.parsers.txt_parser import parse_simulation_log


class TestJsonWaveformParser:
    def test_parse_valid_file(self, sample_waveform_json):
        parser = JsonWaveformParser()
        time, voltage = parser.parse(sample_waveform_json)

        assert isinstance(time, np.ndarray)
        assert isinstance(voltage, np.ndarray)
        assert len(time) == len(voltage)
        assert len(time) > 0

    def test_missing_file_raises(self, tmp_path):
        parser = JsonWaveformParser()
        with pytest.raises(FileNotFoundError):
            parser.parse(tmp_path / "nonexistent.json")


class TestCsvWaveformParser:
    def test_parse_valid_csv(self, tmp_path):
        csv_path = tmp_path / "waveform.csv"
        with open(csv_path, "w") as f:
            f.write("time,voltage\n")
            for i in range(100):
                t = i * 1e-10
                v = 0.5 + 0.5 * np.sin(2 * np.pi * 1e8 * t)
                f.write(f"{t},{v}\n")

        parser = CsvWaveformParser()
        time, voltage = parser.parse(csv_path)

        assert len(time) == 100
        assert len(voltage) == 100


class TestGetWaveformParser:
    def test_json_extension(self, tmp_path):
        path = tmp_path / "test.json"
        path.touch()
        parser = get_waveform_parser(path)
        assert isinstance(parser, JsonWaveformParser)

    def test_csv_extension(self, tmp_path):
        path = tmp_path / "test.csv"
        path.touch()
        parser = get_waveform_parser(path)
        assert isinstance(parser, CsvWaveformParser)

    def test_unsupported_extension(self, tmp_path):
        path = tmp_path / "test.xyz"
        path.touch()
        with pytest.raises(ValueError):
            get_waveform_parser(path)


class TestCsvParser:
    def test_parse_simulation_csv(self, sample_simulation_csv):
        metrics = parse_simulation_csv(sample_simulation_csv)

        assert metrics.delay_ps == 150.0
        assert metrics.dynamic_power_mw == 0.5
        assert metrics.gain_db == 20.0

    def test_column_format_csv(self, tmp_path):
        """Test CSV with columnar metric format."""
        csv_path = tmp_path / "sim.csv"
        with open(csv_path, "w") as f:
            f.write("delay_ps,dynamic_power_mw,static_power_mw\n")
            f.write("120.0,0.4,0.01\n")

        metrics = parse_simulation_csv(csv_path)
        assert metrics.delay_ps == 120.0
        assert metrics.dynamic_power_mw == 0.4


class TestTxtParser:
    def test_parse_simulation_log(self, tmp_path):
        log_path = tmp_path / "sim.log"
        with open(log_path, "w") as f:
            f.write("""
Spectre Simulation Results
==========================
delay = 180.5 ps
dynamic_power = 0.35 mW
static_power = 0.008 mW
leakage_power = 0.003 mW
gain = 18.5 dB
bandwidth = 450.0 MHz
phase_margin = 55.0 deg
slew_rate = 800.0 V/us
""")

        metrics = parse_simulation_log(log_path)
        assert abs(metrics.delay_ps - 180.5) < 0.01
        assert abs(metrics.dynamic_power_mw - 0.35) < 0.01
