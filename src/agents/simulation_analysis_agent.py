"""
JEDAI Simulation Analysis Agent

Normalises, validates, and analyses parsed simulation data against
configurable target metrics.  Produces per-metric pass/fail results,
distance-from-target percentages, and anomaly flags.
"""

from __future__ import annotations

from typing import Any

from src.core.schemas import SimulationMetrics, TargetConfig
from src.utils.logger import get_logger

log = get_logger(__name__)

# Metrics that exist on both SimulationMetrics and TargetConfig
_COMPARABLE_METRICS: list[tuple[str, str]] = [
    ("delay_ps", "delay_ps"),
    ("dynamic_power_mw", "dynamic_power_mw"),
    ("static_power_mw", "static_power_mw"),
    ("leakage_power_mw", "leakage_power_mw"),
]

# Optional metrics (may be None on SimulationMetrics)
_OPTIONAL_METRICS: list[tuple[str, str]] = [
    ("gain_db", "gain_db"),
    ("bandwidth_mhz", "bandwidth_mhz"),
    ("phase_margin_deg", "phase_margin_deg"),
    ("slew_rate_vus", "slew_rate_vus"),
]

# For "lower is better" metrics, a value *above* target is a fail.
# For "higher is better" metrics, a value *below* target is a fail.
_LOWER_IS_BETTER: set[str] = {
    "delay_ps",
    "dynamic_power_mw",
    "static_power_mw",
    "leakage_power_mw",
}

_HIGHER_IS_BETTER: set[str] = {
    "gain_db",
    "bandwidth_mhz",
    "phase_margin_deg",
    "slew_rate_vus",
}


class SimulationAnalysisAgent:
    """Validates simulation metrics against targets and flags anomalies.

    For every comparable metric the agent computes:

    * **pass / fail** — whether the metric satisfies the target (accounting
      for direction: lower-is-better vs higher-is-better).
    * **distance_pct** — percentage distance from the target.  Negative
      means the metric is *better* than target; positive means *worse*.
    * **anomaly** — ``True`` when the metric exceeds 2× the target value.

    Args:
        targets: A :class:`TargetConfig` instance.  Falls back to defaults
            when ``None``.
    """

    def __init__(self, targets: TargetConfig | None = None) -> None:
        self._targets = targets or TargetConfig()
        log.info("simulation_analysis_agent_init")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, metrics: SimulationMetrics) -> dict[str, Any]:
        """Analyse simulation metrics against targets.

        Args:
            metrics: The simulation metrics to evaluate.

        Returns:
            A dict keyed by metric name, each containing::

                {
                    "value": <actual>,
                    "target": <target>,
                    "distance_pct": <float>,
                    "passed": <bool>,
                    "anomaly": <bool>,
                    "direction": "lower_is_better" | "higher_is_better",
                }

            Plus a top-level ``"overall_passed"`` key (``True`` only when
            every mandatory metric passes).
        """
        log.info("simulation_analysis_start")
        results: dict[str, Any] = {}
        all_passed = True

        for metric_attr, target_attr in _COMPARABLE_METRICS:
            value = getattr(metrics, metric_attr)
            target = getattr(self._targets, target_attr)
            entry = self._evaluate_metric(metric_attr, value, target)
            results[metric_attr] = entry
            if not entry["passed"]:
                all_passed = False

        # Optional metrics — only evaluate when present
        for metric_attr, target_attr in _OPTIONAL_METRICS:
            value = getattr(metrics, metric_attr, None)
            target = getattr(self._targets, target_attr, None)
            if value is None or target is None:
                continue
            entry = self._evaluate_metric(metric_attr, value, target)
            results[metric_attr] = entry
            if not entry["passed"]:
                all_passed = False

        results["overall_passed"] = all_passed

        passed_count = sum(
            1 for k, v in results.items() if isinstance(v, dict) and v.get("passed")
        )
        total_count = sum(1 for v in results.values() if isinstance(v, dict))

        log.info(
            "simulation_analysis_complete",
            passed=passed_count,
            total=total_count,
            overall_passed=all_passed,
        )
        return results

    def flag_anomalies(self, metrics: SimulationMetrics) -> list[str]:
        """Return a list of human-readable warning strings for anomalous metrics.

        A metric is anomalous if its value exceeds 2× the target value.

        Args:
            metrics: The simulation metrics to inspect.

        Returns:
            A (possibly empty) list of warning strings.
        """
        warnings: list[str] = []

        all_pairs: list[tuple[str, str]] = _COMPARABLE_METRICS + _OPTIONAL_METRICS
        for metric_attr, target_attr in all_pairs:
            value = getattr(metrics, metric_attr, None)
            target = getattr(self._targets, target_attr, None)
            if value is None or target is None:
                continue
            if target == 0:
                continue

            ratio = value / target

            if metric_attr in _LOWER_IS_BETTER and ratio > 2.0:
                warnings.append(
                    f"ANOMALY: {metric_attr} = {value:.4g} is {ratio:.1f}× the "
                    f"target ({target:.4g}). Exceeds 2× threshold."
                )
            elif metric_attr in _HIGHER_IS_BETTER and ratio < 0.5:
                warnings.append(
                    f"ANOMALY: {metric_attr} = {value:.4g} is only {ratio:.1f}× the "
                    f"target ({target:.4g}). Below 0.5× threshold."
                )

        if warnings:
            log.warning("simulation_anomalies_detected", count=len(warnings))
        else:
            log.info("simulation_no_anomalies")

        return warnings

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _evaluate_metric(
        self, name: str, value: float, target: float
    ) -> dict[str, Any]:
        """Evaluate a single metric against its target.

        Returns a dict with value, target, distance_pct, passed, anomaly,
        and direction keys.
        """
        if target == 0:
            distance_pct = 0.0 if value == 0 else float("inf")
        else:
            distance_pct = round(((value - target) / abs(target)) * 100.0, 4)

        if name in _LOWER_IS_BETTER:
            passed = value <= target
            anomaly = (value / target > 2.0) if target > 0 else False
            direction = "lower_is_better"
        elif name in _HIGHER_IS_BETTER:
            passed = value >= target
            anomaly = (value / target < 0.5) if target > 0 else False
            direction = "higher_is_better"
        else:
            # Unknown direction — default to "close to target"
            passed = abs(distance_pct) <= 10.0
            anomaly = abs(distance_pct) > 100.0
            direction = "unknown"

        return {
            "value": value,
            "target": target,
            "distance_pct": distance_pct,
            "passed": passed,
            "anomaly": anomaly,
            "direction": direction,
        }
