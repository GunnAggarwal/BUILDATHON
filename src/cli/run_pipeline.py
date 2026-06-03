"""
JEDAI CLI — Command Line Interface

Click-based CLI for running the JEDAI optimization pipeline.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import click

from src.core.constants import DEFAULT_DB_PATH, SYNTHETIC_DIR
from src.utils.logger import setup_logging, get_logger


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging")
@click.option(
    "--config-dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Path to configs directory",
)
@click.pass_context
def cli(ctx: click.Context, verbose: bool, config_dir: str | None) -> None:
    """JEDAI — Autonomous Analog/Mixed-Signal IC Optimization System."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    ctx.obj["config_dir"] = config_dir

    log_level = "DEBUG" if verbose else os.getenv("LOG_LEVEL", "INFO")
    setup_logging(log_level=log_level)


@cli.command()
@click.option(
    "--output-dir",
    type=click.Path(),
    default=None,
    help="Output directory for synthetic data (default: data/synthetic/)",
)
@click.pass_context
def generate_data(ctx: click.Context, output_dir: str | None) -> None:
    """Generate synthetic IC test scenarios."""
    from src.cli.generate_dummy_data import generate_all_scenarios

    log = get_logger("cli")
    target_dir = Path(output_dir) if output_dir else SYNTHETIC_DIR

    click.echo(f"Generating synthetic data in {target_dir}...")
    generate_all_scenarios(output_dir=target_dir)
    click.echo("All 6 scenarios generated successfully!")


@cli.command()
@click.argument("waveform_file", type=click.Path(exists=True))
@click.option("--plot", "-p", is_flag=True, help="Generate waveform plot")
@click.option(
    "--output-dir",
    type=click.Path(),
    default=None,
    help="Directory to save plot and report",
)
@click.pass_context
def validate(
    ctx: click.Context,
    waveform_file: str,
    plot: bool,
    output_dir: str | None,
) -> None:
    """Validate a single waveform file."""
    from src.services.validation_service import ValidationService
    from src.utils.file_io import ensure_dir

    log = get_logger("cli")
    path = Path(waveform_file)

    click.echo(f"Validating waveform: {path.name}")
    svc = ValidationService()
    metrics = svc.validate_file(path)

    # Display results
    click.echo(f"\n{'─' * 50}")
    click.echo(f"  Frequency:     {metrics.frequency_mhz:.2f} MHz")
    click.echo(f"  Duty Cycle:    {metrics.duty_cycle:.4f}")
    click.echo(f"  Rise Time:     {metrics.rise_time_ps:.2f} ps")
    click.echo(f"  Fall Time:     {metrics.fall_time_ps:.2f} ps")
    click.echo(f"  Jitter (RMS):  {metrics.jitter_ps:.2f} ps")
    click.echo(f"  Overshoot:     {metrics.overshoot_pct:.2f}%")
    click.echo(f"  Undershoot:    {metrics.undershoot_pct:.2f}%")
    click.echo(f"  Quality Score: {metrics.quality_score:.1f}/100")
    click.echo(f"  Status:        {'PASS' if metrics.is_valid else 'FAIL'}")
    click.echo(f"{'-' * 50}")

    if plot:
        from src.parsers.waveform_parser import get_waveform_parser
        from src.utils.plotting import plot_waveform

        parser = get_waveform_parser(path)
        time, voltage = parser.parse(path)
        out = Path(output_dir) if output_dir else path.parent
        ensure_dir(out)
        plot_path = plot_waveform(time, voltage, metrics=metrics, save_path=out / "waveform_plot.png")
        click.echo(f"Plot saved to: {plot_path}")


@cli.command()
@click.argument("simulation_file", type=click.Path(exists=True))
@click.pass_context
def analyze(ctx: click.Context, simulation_file: str) -> None:
    """Analyze simulation results from a file."""
    from src.services.metric_service import MetricService

    path = Path(simulation_file)
    click.echo(f"Analyzing: {path.name}")

    svc = MetricService()
    metrics = svc.extract_from_file(path)
    analysis_result = svc.analyze(metrics)

    click.echo(f"\n{'─' * 50}")
    click.echo(f"  Delay:          {metrics.delay_ps:.2f} ps")
    click.echo(f"  Dynamic Power:  {metrics.dynamic_power_mw:.4f} mW")
    click.echo(f"  Static Power:   {metrics.static_power_mw:.4f} mW")
    click.echo(f"  Leakage Power:  {metrics.leakage_power_mw:.4f} mW")
    click.echo(f"  Total Power:    {metrics.total_power_mw:.4f} mW")
    if metrics.gain_db is not None:
        click.echo(f"  Gain:           {metrics.gain_db:.2f} dB")
    if metrics.bandwidth_mhz is not None:
        click.echo(f"  Bandwidth:      {metrics.bandwidth_mhz:.2f} MHz")
    if metrics.phase_margin_deg is not None:
        click.echo(f"  Phase Margin:   {metrics.phase_margin_deg:.2f}°")
    if metrics.slew_rate_vus is not None:
        click.echo(f"  Slew Rate:      {metrics.slew_rate_vus:.2f} V/µs")
    click.echo(f"{'─' * 50}")

    anomalies = analysis_result.get("anomalies", [])
    if anomalies:
        click.echo("\nAnomalies detected:")
        for a in anomalies:
            click.echo(f"   • {a}")


@cli.command(name="run")
@click.option(
    "--scenario",
    "-s",
    type=click.Choice([
        "perfect_clock", "jittery_clock", "weak_driver",
        "power_heavy", "tradeoff_case", "near_convergence",
    ]),
    default="weak_driver",
    help="Synthetic scenario to run",
)
@click.option("--max-iterations", "-n", type=int, default=None, help="Max iterations")
@click.option("--no-llm", is_flag=True, help="Disable LLM, use rule-based only")
@click.option(
    "--mode",
    type=click.Choice(["synthetic", "cadence"]),
    default="synthetic",
    help="Simulation mode: synthetic math or real Cadence Ocean script",
)
@click.option("--db-path", type=click.Path(), default=None, help="Database path")
@click.pass_context
def run_pipeline(
    ctx: click.Context,
    scenario: str,
    max_iterations: int | None,
    no_llm: bool,
    mode: str,
    db_path: str | None,
) -> None:
    """Run the full optimization loop on a scenario."""
    from src.core.orchestrator import Orchestrator
    from src.utils.file_io import load_yaml
    from src.core.constants import DEFAULT_TARGETS_PATH, DEFAULT_THRESHOLDS_PATH, DEFAULT_LLM_CONFIG_PATH
    from src.core.schemas import TargetConfig, ThresholdConfig, LLMConfig

    click.echo(f"Starting JEDAI optimization loop")
    click.echo(f"   Scenario:    {scenario}")
    click.echo(f"   Mode:        {mode}")
    click.echo(f"   Max Iter:    {max_iterations or 'default (20)'}")
    click.echo(f"   LLM:         {'disabled' if no_llm else 'enabled'}")
    click.echo()

    # Load configs
    targets = TargetConfig()
    thresholds = ThresholdConfig()
    llm_config = LLMConfig()

    if DEFAULT_TARGETS_PATH.exists():
        raw = load_yaml(DEFAULT_TARGETS_PATH)
        wf = raw.get("clock_waveform", {})
        sim = raw.get("simulation", {})
        targets = TargetConfig(**{**wf, **sim})

    if DEFAULT_THRESHOLDS_PATH.exists():
        raw = load_yaml(DEFAULT_THRESHOLDS_PATH)
        conv = raw.get("convergence", {})
        thresholds = ThresholdConfig(**conv)

    if DEFAULT_LLM_CONFIG_PATH.exists():
        raw = load_yaml(DEFAULT_LLM_CONFIG_PATH)
        llm_config = LLMConfig(**{k: v for k, v in raw.items() if k in LLMConfig.model_fields})

    orch = Orchestrator(
        scenario=scenario,
        max_iterations=max_iterations,
        use_llm=not no_llm,
        simulation_mode=mode,
        db_path=Path(db_path) if db_path else None,
        targets=targets,
        thresholds=thresholds,
        llm_config=llm_config,
        verbose=ctx.obj.get("verbose", False),
    )

    state = orch.run()

    # Print summary
    click.echo(f"\n{'=' * 50}")
    click.echo(f"  OPTIMIZATION COMPLETE")
    click.echo(f"{'=' * 50}")
    click.echo(f"  Iterations:  {state.iteration_count}")
    click.echo(f"  Converged:   {'Yes' if state.converged else 'No'}")
    click.echo(f"  Reason:      {state.stop_reason or 'N/A'}")

    if state.history:
        first = state.history[0]
        last = state.history[-1]
        if first.simulation and last.simulation:
            delay_change = last.simulation.delay_ps - first.simulation.delay_ps
            power_change = last.simulation.total_power_mw - first.simulation.total_power_mw
            click.echo(f"  Delay:       {first.simulation.delay_ps:.1f} -> {last.simulation.delay_ps:.1f} ps ({delay_change:+.1f})")
            click.echo(f"  Power:       {first.simulation.total_power_mw:.3f} -> {last.simulation.total_power_mw:.3f} mW ({power_change:+.3f})")

    click.echo(f"{'=' * 50}")


@cli.command()
@click.option("--limit", "-n", type=int, default=10, help="Number of recent iterations")
@click.option("--db-path", type=click.Path(), default=None, help="Database path")
@click.pass_context
def history(ctx: click.Context, limit: int, db_path: str | None) -> None:
    """Show iteration history from the database."""
    from src.agents.memory_agent import MemoryAgent

    db = Path(db_path) if db_path else DEFAULT_DB_PATH
    memory = MemoryAgent(db_path=db)

    records = memory.get_history(limit=limit)
    if not records:
        click.echo("No iteration history found.")
        return

    click.echo(f"\n{'─' * 80}")
    click.echo(f"  {'#':<4} {'ID':<10} {'Status':<12} {'Delay (ps)':<12} {'Power (mW)':<12} {'Improvement':<12}")
    click.echo(f"{'─' * 80}")

    for r in records:
        delay = f"{r.simulation.delay_ps:.1f}" if r.simulation else "N/A"
        power = f"{r.simulation.total_power_mw:.3f}" if r.simulation else "N/A"
        improvement = f"{r.comparison.improvement_pct:.1f}%" if r.comparison else "—"
        click.echo(
            f"  {r.iteration_number:<4} {r.iteration_id:<10} {r.status:<12} "
            f"{delay:<12} {power:<12} {improvement:<12}"
        )

    click.echo(f"{'─' * 80}")

    # Summary stats
    stats = memory.get_summary_stats()
    if stats:
        click.echo(f"\n  Summary: {stats}")


if __name__ == "__main__":
    cli()
