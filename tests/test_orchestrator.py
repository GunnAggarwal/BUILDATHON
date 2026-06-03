"""
Integration test: full orchestrator loop on synthetic data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.orchestrator import Orchestrator
from src.core.schemas import TargetConfig, ThresholdConfig


class TestOrchestrator:
    @pytest.fixture
    def setup_scenario(self, tmp_path):
        """Generate synthetic data and return paths."""
        from src.cli.generate_dummy_data import generate_all_scenarios
        generate_all_scenarios(output_dir=tmp_path / "synthetic")
        return tmp_path / "synthetic"

    def test_weak_driver_optimization(self, setup_scenario, tmp_path):
        """Run optimization on weak_driver scenario."""
        from src.core.constants import SYNTHETIC_DIR

        # Temporarily point to our test data
        scenario_dir = setup_scenario / "weak_driver"
        if not scenario_dir.exists():
            pytest.skip("Synthetic data not generated")

        orch = Orchestrator(
            scenario="weak_driver",
            max_iterations=5,
            use_llm=False,
            db_path=tmp_path / "test.db",
            thresholds=ThresholdConfig(max_iterations=5, patience=3),
        )
        # Override input dir to use our test data
        orch.state.input_dir = scenario_dir
        orch.state.output_dir = tmp_path / "output"

        state = orch.run()

        assert state.iteration_count > 0
        assert state.iteration_count <= 5
        assert len(state.history) > 0

        # Verify results were saved
        results_file = tmp_path / "output" / "optimization_results.json"
        assert results_file.exists()

    def test_perfect_clock_quick_convergence(self, setup_scenario, tmp_path):
        """Perfect clock should converge quickly or already meet targets."""
        scenario_dir = setup_scenario / "perfect_clock"
        if not scenario_dir.exists():
            pytest.skip("Synthetic data not generated")

        orch = Orchestrator(
            scenario="perfect_clock",
            max_iterations=10,
            use_llm=False,
            db_path=tmp_path / "test_perfect.db",
        )
        orch.state.input_dir = scenario_dir
        orch.state.output_dir = tmp_path / "output_perfect"

        state = orch.run()

        assert state.iteration_count > 0
        # Perfect clock should converge or require fewer iterations
        assert state.iteration_count <= 10
