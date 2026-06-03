"""
JEDAI Run Service

Stub for simulation run orchestration (Phase 11).
Currently delegates to SimulationAutomationAgent's synthetic simulator.
"""

from __future__ import annotations

from src.agents.simulation_automation_agent import SimulationAutomationAgent
from src.core.schemas import (
    DesignParameters,
    SimulationMetrics,
    WaveformMetrics,
)
from src.utils.logger import get_logger

log = get_logger(__name__)


class RunService:
    """
    Service for launching and managing simulation runs.

    Currently uses the synthetic simulator. Will be replaced with
    real Cadence/Spectre/Ocean automation in Phase 11.

    Usage:
        svc = RunService()
        new_sim, new_waveform = svc.run(old_params, new_params, old_sim, old_waveform)
    """

    def __init__(self, mode: str = "synthetic", noise_level: float = 0.02) -> None:
        self.sim_agent = SimulationAutomationAgent(mode=mode, noise_level=noise_level)

    def run(
        self,
        old_params: DesignParameters,
        new_params: DesignParameters,
        old_sim: SimulationMetrics,
        old_waveform: WaveformMetrics,
    ) -> tuple[SimulationMetrics, WaveformMetrics]:
        """
        Run a simulation with new parameters.

        Args:
            old_params: Previous design parameters.
            new_params: Updated design parameters.
            old_sim: Previous simulation metrics.
            old_waveform: Previous waveform metrics.

        Returns:
            Tuple of (new SimulationMetrics, new WaveformMetrics).
        """
        log.info("simulation_run_started")

        new_sim, new_waveform = self.sim_agent.simulate(
            old_params=old_params,
            new_params=new_params,
            old_sim=old_sim,
            old_waveform_metrics=old_waveform,
        )

        log.info(
            "simulation_run_complete",
            delay_ps=new_sim.delay_ps,
            power_mw=new_sim.total_power_mw,
        )

        return new_sim, new_waveform
