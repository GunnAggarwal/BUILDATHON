"""
JEDAI Comparison Agent

Compares metrics between two consecutive iterations.
"""

from __future__ import annotations

from src.core.schemas import ComparisonResult, IterationRecord, TargetConfig
from src.utils.logger import get_logger

log = get_logger(__name__)


class ComparisonAgent:
    """
    Compares two iterations and computes improvement metrics.
    """

    def __init__(self, targets: TargetConfig | None = None) -> None:
        self.targets = targets or TargetConfig()

    def compare(self, current: IterationRecord, previous: IterationRecord) -> ComparisonResult:
        """
        Compare current metrics against previous metrics.
        Returns a ComparisonResult containing deltas and overall improvement %.
        """
        result = ComparisonResult()

        if not current.simulation or not previous.simulation:
            log.warning("missing_simulation_data_for_comparison")
            return result

        if not current.waveform or not previous.waveform:
            log.warning("missing_waveform_data_for_comparison")
            return result

        cur_sim = current.simulation
        prev_sim = previous.simulation
        cur_wf = current.waveform
        prev_wf = previous.waveform

        # Calculate absolute deltas
        result.delta_delay_ps = cur_sim.delay_ps - prev_sim.delay_ps
        result.delta_power_mw = cur_sim.total_power_mw - prev_sim.total_power_mw

        # Calculate per-metric deltas and log improvements/regressions
        # Note: for delay and power, lower is better. 
        # For duty cycle, closer to target (0.5) is better.
        metrics_to_check = [
            ("delay_ps", cur_sim.delay_ps, prev_sim.delay_ps, "lower"),
            ("power_mw", cur_sim.total_power_mw, prev_sim.total_power_mw, "lower"),
            ("rise_time_ps", cur_wf.rise_time_ps, prev_wf.rise_time_ps, "lower"),
            ("fall_time_ps", cur_wf.fall_time_ps, prev_wf.fall_time_ps, "lower"),
            ("jitter_ps", cur_wf.jitter_ps, prev_wf.jitter_ps, "lower"),
        ]

        # Handle duty cycle specifically: check distance from target
        cur_dc_dist = abs(cur_wf.duty_cycle - self.targets.duty_cycle)
        prev_dc_dist = abs(prev_wf.duty_cycle - self.targets.duty_cycle)
        metrics_to_check.append(("duty_cycle_error", cur_dc_dist, prev_dc_dist, "lower"))

        overall_pct_sum = 0.0
        weight_sum = 0.0

        # Weights for composite improvement score
        weights = {
            "delay_ps": 0.4,
            "power_mw": 0.3,
            "duty_cycle_error": 0.1,
            "rise_time_ps": 0.05,
            "fall_time_ps": 0.05,
            "jitter_ps": 0.1,
        }

        for name, cur_val, prev_val, direction in metrics_to_check:
            delta = cur_val - prev_val
            result.metric_deltas[name] = delta

            # Calculate % change relative to previous value (or target if previous is 0)
            denominator = prev_val if prev_val != 0 else getattr(self.targets, name, 1.0)
            pct_change = (delta / denominator) * 100.0

            if direction == "lower":
                # For 'lower is better', a negative delta is an improvement
                if delta < -1e-6:
                    result.improvements.append(name)
                elif delta > 1e-6:
                    result.regressions.append(name)
                
                # Invert % change so positive means improvement
                improvement_pct = -pct_change
            else:
                if delta > 1e-6:
                    result.improvements.append(name)
                elif delta < -1e-6:
                    result.regressions.append(name)
                
                improvement_pct = pct_change

            weight = weights.get(name, 0.0)
            overall_pct_sum += improvement_pct * weight
            weight_sum += weight

        if weight_sum > 0:
            result.improvement_pct = overall_pct_sum / weight_sum

        return result
