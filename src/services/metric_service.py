"""
JEDAI Metric Service

Orchestrates simulation file parsing and metric analysis.
Accepts any supported file format and returns normalized SimulationMetrics.
"""

from __future__ import annotations

from pathlib import Path

from src.agents.simulation_analysis_agent import SimulationAnalysisAgent
from src.core.schemas import SimulationMetrics, TargetConfig
from src.parsers.csv_parser import parse_simulation_csv
from src.parsers.txt_parser import parse_simulation_log
from src.utils.logger import get_logger

log = get_logger(__name__)


class MetricService:
    """
    High-level service for simulation metric extraction and analysis.

    Usage:
        svc = MetricService(targets=TargetConfig())
        metrics = svc.extract_from_file(Path("simulation_results.csv"))
        analysis = svc.analyze(metrics)
    """

    def __init__(self, targets: TargetConfig | None = None) -> None:
        self.agent = SimulationAnalysisAgent(targets=targets)
        self.targets = targets or TargetConfig()

    def extract_from_file(self, file_path: Path) -> SimulationMetrics:
        """
        Parse simulation results from a file (CSV or TXT).

        Args:
            file_path: Path to simulation results file.

        Returns:
            Normalized SimulationMetrics.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file format is not supported.
        """
        log.info("metric_extraction_started", path=str(file_path))

        suffix = file_path.suffix.lower()
        if suffix == ".csv":
            metrics = parse_simulation_csv(file_path)
        elif suffix in (".txt", ".log"):
            metrics = parse_simulation_log(file_path)
        else:
            raise ValueError(f"Unsupported simulation file format: {suffix}")

        log.info(
            "metrics_extracted",
            delay_ps=metrics.delay_ps,
            power_mw=metrics.total_power_mw,
        )

        return metrics

    def analyze(self, metrics: SimulationMetrics) -> dict:
        """
        Run analysis on extracted metrics.

        Returns:
            Analysis dict with per-metric pass/fail, distance from target,
            and anomaly flags.
        """
        analysis = self.agent.analyze(metrics)
        anomalies = self.agent.flag_anomalies(metrics)

        if anomalies:
            log.warning("anomalies_detected", count=len(anomalies), details=anomalies)

        return {
            "analysis": analysis,
            "anomalies": anomalies,
        }
