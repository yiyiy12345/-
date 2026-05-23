"""Main CLI entry point for building form multi-objective optimization.

Usage:
    python src/main.py --config config.json
    python src/main.py --config config.json --resume
    python src/main.py --config config.json --checkpoint checkpoint_gen_10.pkl
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from src.optimization.runner import OptimizationRunner, ParetoResults
from src.simulation.evaluator import RealEvaluator, make_mock_evaluator
from src.utils.config import load_config, Config
from src.utils.log import setup_logger

logger = logging.getLogger("building-opt.cli")


def create_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Building Form Multi-Objective Optimization CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/main.py --config config.json
  python src/main.py --config config.json --resume
  python src/main.py --config config.json --checkpoint checkpoint_gen_10.pkl
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to JSON configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Resume from a specific checkpoint file",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Auto-resume from the latest checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory from config",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to persistent log file",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Use mock evaluator (no 3DM/EPW required)",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print version and exit",
    )
    return parser


def main(config_path: str, args: argparse.Namespace) -> int:
    """Main optimization workflow.

    Args:
        config_path: Path to the JSON config file.
        args: Parsed command-line arguments.

    Returns:
        Exit code (0 = success).
    """
    # Set up logging
    log_file = args.log_file or "optimization.log"
    setup_logger("building-opt", log_file=log_file)

    # Load configuration
    logger.info("Loading configuration from: %s", config_path)
    config = load_config(config_path)

    # Override output directory if provided
    if args.output_dir:
        config.output.output_dir = args.output_dir

    # Override checkpoint
    if args.checkpoint:
        config.optimization.checkpoint_file = args.checkpoint
    if args.resume:
        config.optimization.resume = True

    logger.info(
        "Configuration loaded: pop=%d, gen=%d, span=[%.1f-%.1f], catenary=[%.1f-%.1f]",
        config.optimization.population_size,
        config.optimization.n_gen,
        config.variables.span_min, config.variables.span_max,
        config.variables.catenary_min, config.variables.catenary_max,
    )

    # Create evaluator
    if args.mock:
        logger.info("Using MockEvaluator (no simulation)")
        evaluator = make_mock_evaluator()
    else:
        logger.info("Using RealEvaluator (ladybug + wind simulation)")
        evaluator = RealEvaluator(config)

    # Create runner
    runner = OptimizationRunner(
        config=config,
        evaluator=evaluator,
        log_file=log_file,
    )

    # Setup (creates problem + algorithm)
    runner.setup()

    # Run optimization
    logger.info("Starting optimization (resume=%s)...", config.optimization.resume)
    start_time = time.time()

    try:
        runner.run()
    except KeyboardInterrupt:
        logger.warning("Optimization interrupted by user — saving checkpoint...")
        runner.save_checkpoint()
        logger.info("Checkpoint saved. You can resume with --resume.")
        return 130
    except Exception as e:
        logger.error("Optimization failed: %s", e)
        runner.save_checkpoint()
        return 1

    elapsed = time.time() - start_time
    logger.info("Optimization completed in %.1f seconds", elapsed)

    # Get results
    results = runner.get_results()
    n_solutions = len(results.F)
    logger.info("Pareto solutions found: %d", n_solutions)

    if n_solutions == 0:
        logger.warning("No feasible solutions found!")
        return 1

    # Export results
    output_dir = Path(config.output.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # CSV export
    csv_path = str(output_dir / "optimization_results.csv")
    from src.output.report import export_csv
    export_csv(results, config, csv_path)
    logger.info("Results exported: %s", csv_path)

    # Text summary
    summary_path = str(output_dir / "optimization_summary.txt")
    from src.output.report import export_summary
    export_summary(results, config, summary_path, n_evaluations=config.optimization.population_size * config.optimization.n_gen, elapsed_time=elapsed)
    logger.info("Summary exported: %s", summary_path)

    # 3DM export
    from src.output.export import export_top_solutions_3dm
    top_k = min(config.output.pareto_front_size, max(n_solutions, 1))
    _3dm_dir = str(output_dir / "solutions_3dm")
    exported_3dm = export_top_solutions_3dm(results, config, _3dm_dir, top_k=top_k)
    logger.info("3DM files exported: %d", len(exported_3dm))

    # Try to generate plots (may fail on headless systems)
    try:
        from src.output.visualization import plot_pareto_front, plot_variable_space
        plot_pareto_front(results.F, str(output_dir / "pareto_front.png"), X_real=results.X_real)
        plot_variable_space(results.X_real, results.F, str(output_dir / "variable_space.png"))
        logger.info("Plots generated successfully")
    except Exception as e:
        logger.warning("Plot generation skipped (system limitation): %s", e)

    # Print summary
    _print_run_summary(results, config, elapsed)

    return 0


def _print_run_summary(results: ParetoResults, config: Config, elapsed: float) -> None:
    """Print a human-readable run summary to stdout."""
    F = results.F
    X_real = results.X_real

    print()
    print("=" * 60)
    print("  OPTIMIZATION COMPLETE")
    print("=" * 60)
    print(f"  Generations:      {config.optimization.n_gen}")
    print(f"  Population:       {config.optimization.population_size}")
    print(f"  Pareto solutions: {len(F)}")
    print(f"  Elapsed time:     {elapsed:.1f}s")
    print()

    if len(F) > 0:
        print(f"  {'Rank':>4}  {'Span':>7}  {'Length':>7}  {'Uniformity':>10}  {'Wind Load':>10}  {'Daylight':>10}")
        print(f"  {'-'*4}  {'-'*7}  {'-'*7}  {'-'*10}  {'-'*10}  {'-'*10}")
        for i in range(min(len(F), 10)):
            if F.shape[1] >= 3:
                print(f"  {i+1:>4}  {X_real[i,0]:>7.2f}  {X_real[i,1]:>7.2f}  "
                      f"{F[i,0]:>10.6f}  {F[i,1]:>10.2f}  {-F[i,2]:>10.2f}")
            else:
                print(f"  {i+1:>4}  {X_real[i,0]:>7.2f}  {X_real[i,1]:>7.2f}  "
                      f"{F[i,0]:>10.6f}  {F[i,1]:>10.2f}")

    print()
    print(f"  Output directory: {config.output.output_dir}/")
    print("=" * 60)
    print()


def cli_entry() -> None:
    """CLI entry point for run_optimization.py."""
    parser = create_arg_parser()
    args = parser.parse_args()

    if args.version:
        print("building-opt v0.1.0")
        sys.exit(0)

    exit_code = main(args.config, args)
    sys.exit(exit_code)


if __name__ == "__main__":
    cli_entry()
