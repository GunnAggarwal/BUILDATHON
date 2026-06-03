"""
JEDAI Orchestrator

The central controller that runs the full optimization loop.
Each iteration: parse → validate → analyze → store → diagnose → recommend
→ execute → simulate → compare → converge check → repeat or stop.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.agents.execution_agent import ExecutionAgent
from src.agents.memory_agent import MemoryAgent
from src.core.constants import DEFAULT_DB_PATH, SYNTHETIC_DIR
from src.core.schemas import (
    DesignParameters,
    IterationRecord,
    LLMConfig,
    SimulationMetrics,
    TargetConfig,
    ThresholdConfig,
    WaveformMetrics,
)
from src.core.state import PipelineState
from src.services.comparison_service import ComparisonService
from src.services.convergence_service import ConvergenceService
from src.services.metric_service import MetricService
from src.services.recommendation_service import RecommendationService
from src.services.run_service import RunService
from src.services.validation_service import ValidationService
from src.utils.file_io import load_json, save_json, ensure_dir
from src.utils.logger import get_logger, bind_iteration, unbind_iteration

log = get_logger(__name__)


class Orchestrator:
    """
    Main optimization loop controller.

    Reads input data, runs the full agent chain, tracks history,
    and repeats until convergence or stop condition.

    Usage:
        orch = Orchestrator(scenario="weak_driver")
        orch.run()
    """

    def __init__(
        self,
        scenario: str = "default",
        max_iterations: int | None = None,
        use_llm: bool = True,
        simulation_mode: str = "synthetic",
        db_path: Path | None = None,
        targets: TargetConfig | None = None,
        thresholds: ThresholdConfig | None = None,
        llm_config: LLMConfig | None = None,
        verbose: bool = False,
    ) -> None:
        self.state = PipelineState(
            scenario_name=scenario,
            targets=targets or TargetConfig(),
            thresholds=thresholds or ThresholdConfig(),
            llm_config=llm_config or LLMConfig(),
            use_llm=use_llm,
            verbose=verbose,
            db_path=db_path or DEFAULT_DB_PATH,
            input_dir=SYNTHETIC_DIR / scenario,
            output_dir=SYNTHETIC_DIR / scenario / "output",
        )
        self.state.simulation_mode = simulation_mode

        if max_iterations is not None:
            self.state.thresholds.max_iterations = max_iterations

        # Initialize services
        self.validation_svc = ValidationService()
        self.metric_svc = MetricService(targets=self.state.targets)
        self.recommendation_svc = RecommendationService(
            targets=self.state.targets,
            llm_config=self.state.llm_config,
            api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        )
        self.comparison_svc = ComparisonService(targets=self.state.targets)
        self.convergence_svc = ConvergenceService(
            thresholds=self.state.thresholds,
            targets=self.state.targets,
        )
        self.execution_agent = ExecutionAgent()
        self.run_svc = RunService(mode=simulation_mode)
        self.memory = MemoryAgent(db_path=self.state.db_path)

    def run(self) -> PipelineState:
        """
        Execute the full optimization loop.

        Returns:
            Final PipelineState with complete history and convergence status.
        """
        log.info(
            "orchestrator_started",
            scenario=self.state.scenario_name,
            max_iterations=self.state.thresholds.max_iterations,
            use_llm=self.state.use_llm,
        )

        ensure_dir(self.state.output_dir)

        # ---- Load initial data ----
        initial_params, initial_waveform_metrics, initial_sim = self._load_initial_data()
        self.state.current_params = initial_params

        current_waveform = initial_waveform_metrics
        current_sim = initial_sim
        current_params = initial_params

        # ---- Main loop ----
        while not self.state.should_stop():
            iteration_num = self.state.current_iteration
            record = IterationRecord(
                iteration_number=iteration_num,
                design_name=self.state.targets.__class__.__name__,
                input_source=self.state.scenario_name,
            )

            bind_iteration(record.iteration_id, iteration_num)
            log.info("iteration_started", iteration=iteration_num)

            try:
                # 1. Store current state
                record.design_params = current_params
                record.waveform = current_waveform
                record.simulation = current_sim

                # 2. Root-cause analysis + recommendations
                root_cause, recommendations = self.recommendation_svc.get_recommendations(
                    waveform=current_waveform,
                    simulation=current_sim,
                    params=current_params,
                    history=self.state.history,
                )
                record.root_cause = root_cause
                record.recommendations = recommendations

                # 3. Apply recommendations
                new_params = self.execution_agent.apply(current_params, recommendations)
                log.info("parameters_updated", changes=len(recommendations))

                # 4. Simulate with new parameters
                new_sim, new_waveform = self.run_svc.run(
                    old_params=current_params,
                    new_params=new_params,
                    old_sim=current_sim,
                    old_waveform=current_waveform,
                )

                # 5. Compare with previous iteration
                if self.state.history:
                    comparison = self.comparison_svc.compare(
                        current=IterationRecord(
                            iteration_number=iteration_num,
                            waveform=new_waveform,
                            simulation=new_sim,
                        ),
                        previous=self.state.last_record,  # type: ignore
                    )
                    record.comparison = comparison
                    log.info(
                        "comparison_complete",
                        improvement_pct=comparison.improvement_pct,
                        regressions=comparison.regressions,
                    )

                # 6. Check convergence
                converged, stop_reason = self.convergence_svc.check(
                    current=IterationRecord(
                        iteration_number=iteration_num,
                        waveform=new_waveform,
                        simulation=new_sim,
                        comparison=record.comparison,
                    ),
                    history=self.state.history,
                )

                record.status = "converged" if converged else "passed"
                record.converged = converged
                record.stop_reason = stop_reason

                # 7. Store in memory
                self.memory.store(record)
                self.state.add_record(record)

                # 8. Update current state for next iteration
                current_params = new_params
                current_sim = new_sim
                current_waveform = new_waveform

                if converged:
                    self.state.converged = True
                    self.state.stop_reason = stop_reason
                    log.info("optimization_converged", reason=stop_reason)
                    break

                # Track stall counter
                if record.comparison and record.comparison.improvement_pct < self.state.thresholds.min_improvement_pct:
                    self.state.stall_counter += 1
                else:
                    self.state.stall_counter = 0

            except Exception as e:
                log.error("iteration_failed", error=str(e), exc_info=True)
                record.status = "failed"
                record.notes = str(e)
                self.state.add_record(record)
                break

            finally:
                unbind_iteration()

            log.info("iteration_complete", iteration=iteration_num)

        # ---- Final summary ----
        self._log_summary()
        self._save_results()

        return self.state

    def _load_initial_data(
        self,
    ) -> tuple[DesignParameters, WaveformMetrics, SimulationMetrics]:
        """Load initial design parameters, waveform metrics, and simulation metrics."""
        input_dir = self.state.input_dir
        log.info("loading_initial_data", input_dir=str(input_dir))

        # Load design parameters
        params_path = input_dir / "design_params.json"
        if params_path.exists():
            params_data = load_json(params_path)
            params = DesignParameters.model_validate(params_data)
        else:
            log.warning("no_design_params_file, using defaults")
            params = DesignParameters(
                pmos_width_nm=180,
                nmos_width_nm=120,
            )

        # Load and validate waveform
        waveform_path = input_dir / "waveform.json"
        if waveform_path.exists():
            waveform_metrics = self.validation_svc.validate_file(waveform_path)
        else:
            log.warning("no_waveform_file, using defaults")
            waveform_metrics = WaveformMetrics(
                frequency_mhz=100.0,
                duty_cycle=0.50,
                rise_time_ps=50.0,
                fall_time_ps=50.0,
                jitter_ps=5.0,
                overshoot_pct=2.0,
                undershoot_pct=1.0,
            )

        # Load simulation metrics
        sim_path = input_dir / "simulation_results.csv"
        if sim_path.exists():
            sim_metrics = self.metric_svc.extract_from_file(sim_path)
        else:
            log.warning("no_simulation_file, using defaults")
            sim_metrics = SimulationMetrics(
                delay_ps=200.0,
                dynamic_power_mw=0.5,
            )

        return params, waveform_metrics, sim_metrics

    def _log_summary(self) -> None:
        """Log a summary of the optimization run."""
        log.info(
            "optimization_summary",
            total_iterations=self.state.iteration_count,
            converged=self.state.converged,
            stop_reason=self.state.stop_reason,
        )

        if self.state.history:
            first = self.state.history[0]
            last = self.state.history[-1]

            if first.simulation and last.simulation:
                log.info(
                    "metric_progression",
                    initial_delay=first.simulation.delay_ps,
                    final_delay=last.simulation.delay_ps,
                    initial_power=first.simulation.total_power_mw,
                    final_power=last.simulation.total_power_mw,
                )

    def _save_results(self) -> None:
        """Save final results to output directory."""
        output_dir = self.state.output_dir
        ensure_dir(output_dir)

        # Save final state summary
        summary = {
            "scenario": self.state.scenario_name,
            "total_iterations": self.state.iteration_count,
            "converged": self.state.converged,
            "stop_reason": self.state.stop_reason,
            "iterations": [
                record.model_dump(mode="json") for record in self.state.history
            ],
        }
        save_json(summary, output_dir / "optimization_results.json")

        # Save final parameters
        if self.state.current_params:
            save_json(
                self.state.current_params.model_dump(),
                output_dir / "final_params.json",
            )

        log.info("results_saved", output_dir=str(output_dir))
