"""NSGA-II optimization runner with checkpoint/resume support.

Manages the full optimization lifecycle:
  1. Setup NSGA-II with config parameters
  2. Run optimization with optional checkpointing
  3. Save/load checkpoints for resume
  4. Extract Pareto front results
"""

from __future__ import annotations

import logging
import os
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.population import Population
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.termination.max_gen import MaximumGenerationTermination
from tqdm import tqdm

from src.utils.config import Config
from src.utils.log import setup_logger
from src.optimization.problem import ArchOptimizationProblem, MockEvaluator

logger = logging.getLogger(__name__)


@dataclass
class ParetoResults:
    """Container for Pareto front optimization results.

    Attributes:
        X: (n_solutions, n_var) array of variable values (indices).
        X_real: (n_solutions, n_var) array of variable values (real units).
        F: (n_solutions, n_obj) array of objective values.
        population: The full final population from pymoo.
        history: List of population states at each generation.
    """
    X: np.ndarray = field(default_factory=lambda: np.array([]))
    X_real: np.ndarray = field(default_factory=lambda: np.array([]))
    F: np.ndarray = field(default_factory=lambda: np.array([]))
    population: Population | None = None
    history: list[Population] = field(default_factory=list)


class OptimizationRunner:
    """Manages the NSGA-II optimization process for arch building form.

    Usage:
        runner = OptimizationRunner(config)
        runner.setup()
        runner.run()
        results = runner.get_results()
    """

    def __init__(
        self,
        config: Config,
        evaluator: Callable[[float, float], tuple[float, float, float]] | None = None,
        log_file: str | None = None,
    ):
        """Initialize the runner.

        Args:
            config: Full configuration object.
            evaluator: Optional custom evaluator. If None, uses mock evaluator.
            log_file: Optional path for persistent log output.
        """
        self.config = config
        self.problem: ArchOptimizationProblem | None = None
        self.algorithm: NSGA2 | None = None
        self.res = None
        self._checkpoint_dir = Path(config.optimization.checkpoint_file).parent
        self._checkpoint_base = Path(config.optimization.checkpoint_file).stem
        self._progress_bar: tqdm | None = None

        # Set up logging
        setup_logger("building-opt", log_file=str(log_file) if log_file else None)

        # Create evaluator
        if evaluator is not None:
            self._evaluator = evaluator
        else:
            logger.info("No evaluator provided — using mock evaluator")
            self._evaluator = MockEvaluator()

    def setup(self) -> None:
        """Initialize the problem, NSGA-II algorithm, and termination criteria."""
        # Create the problem
        self.problem = ArchOptimizationProblem(
            variable_cfg=self.config.variables,
            evaluator=self._evaluator,
        )

        # Calculate number of discrete variable values
        n_span = len(self.problem.span_values)
        n_cat = len(self.problem.catenary_values)

        # NSGA-II configuration
        pop_size = min(self.config.optimization.population_size, n_span * n_cat)

        self.algorithm = NSGA2(
            pop_size=pop_size,
            sampling=IntegerRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PM(prob=0.1, eta=20),
            eliminate_duplicates=True,
        )

        # Termination: max generations
        self.termination = MaximumGenerationTermination(
            n_max_gen=self.config.optimization.n_gen,
        )

        logger.info(
            "NSGA-II setup: pop=%d, gen=%d, seed=%d, variables=%d×%d=%d",
            pop_size,
            self.config.optimization.n_gen,
            self.config.optimization.seed,
            n_span, n_cat, n_span * n_cat,
        )

    def _save_checkpoint_callback(self, algorithm) -> None:
        """Per-generation callback to save checkpoint and update progress bar."""
        gen = algorithm.n_gen
        if gen % 5 == 0 or gen == 1:  # Save every 5 generations
            checkpoint_path = self._get_checkpoint_path(gen)
            self._save_algorithm_state(algorithm, checkpoint_path)
            logger.info("Checkpoint saved: %s", checkpoint_path)

        # Update progress bar
        if self._progress_bar is not None:
            best_F = [float('nan'), float('nan'), float('nan')]
            if algorithm.pop is not None:
                F = algorithm.pop.get("F")
                if F is not None and len(F) > 0:
                    feasible = F[~np.isnan(F[:, 0])]
                    if len(feasible) > 0:
                        best_F = [np.min(F[:, 0]), np.min(F[:, 1]), np.min(F[:, 2])]

            self._progress_bar.set_postfix({
                'CV': f'{best_F[0]:.4f}',
                'Wind': f'{best_F[1]:.0f}N',
                'Day': f'{-best_F[2]:.1f}',
            })
            self._progress_bar.update(1)

        # Log generation stats
        if algorithm.pop is not None:
            F = algorithm.pop.get("F")
            if F is not None and len(F) > 0:
                feasible = F[~np.isnan(F[:, 0])]
                if len(feasible) > 0:
                    logger.info(
                        "Gen %3d | pop=%d | best F: [%.4f, %.1f, %.1f] | avg F: [%.4f, %.1f, %.1f]",
                        gen,
                        len(algorithm.pop),
                        np.min(F[:, 0]), np.min(F[:, 1]), np.min(F[:, 2]),
                        np.mean(F[:, 0]), np.mean(F[:, 1]), np.mean(F[:, 2]),
                    )

    def _get_checkpoint_path(self, gen: int) -> str:
        """Get the checkpoint file path for a given generation."""
        return str(self._checkpoint_base) + f"_gen_{gen}.pkl"

    def _save_algorithm_state(self, algorithm, path: str) -> None:
        """Serialize the algorithm state to a pickle file.

        Removes unpicklable references (callback, display) before saving.
        """
        # Save and temporarily remove unpicklable references
        saved_callback = getattr(algorithm, 'callback', None)
        saved_display = getattr(algorithm, 'display', None)
        if saved_callback is not None:
            algorithm.callback = None
        if saved_display is not None:
            algorithm.display = None

        try:
            os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(algorithm, f)
        finally:
            # Restore references
            if saved_callback is not None:
                algorithm.callback = saved_callback
            if saved_display is not None:
                algorithm.display = saved_display

    def save_checkpoint(self, path: str | None = None) -> str:
        """Save the current algorithm state as a checkpoint.

        Args:
            path: Optional file path. If None, uses default from config.

        Returns:
            The path where the checkpoint was saved.
        """
        if self.algorithm is None:
            raise RuntimeError("No algorithm to save — call setup() first")

        if path is None:
            path = self.config.optimization.checkpoint_file

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.algorithm, f)

        logger.info("Checkpoint saved: %s", path)
        return path

    def load_checkpoint(self, path: str) -> bool:
        """Load algorithm state from a checkpoint file.

        Args:
            path: Path to the checkpoint pickle file.

        Returns:
            True if loaded successfully, False if file not found.
        """
        if not os.path.exists(path):
            logger.warning("Checkpoint not found: %s", path)
            return False

        with open(path, "rb") as f:
            self.algorithm = pickle.load(f)

        logger.info(
            "Checkpoint loaded: %s (gen=%d)",
            path, self.algorithm.n_gen if hasattr(self.algorithm, "n_gen") else "?",
        )
        return True

    def run(self) -> None:
        """Execute the optimization.

        Supports resume: if config.optimization.resume is True, tries to load
        the most recent checkpoint and continue from there.
        """
        if self.problem is None or self.algorithm is None:
            raise RuntimeError("Call setup() before run()")

        # Handle resume
        start_gen = 0
        if self.config.optimization.resume:
            # Try to find the latest checkpoint
            checkpoint_dir = Path(self.config.optimization.checkpoint_file).parent
            checkpoint_stem = Path(self.config.optimization.checkpoint_file).stem
            pattern = f"{checkpoint_stem}_gen_*.pkl"

            checkpoint_files = sorted(
                Path(checkpoint_dir).glob(pattern)
            ) if checkpoint_dir.exists() else []

            if checkpoint_files:
                latest = str(checkpoint_files[-1])
                if self.load_checkpoint(latest):
                    start_gen = self.algorithm.n_gen if hasattr(self.algorithm, "n_gen") else 0
                    logger.info("Resuming from generation %d", start_gen)

        logger.info(
            "Starting optimization: %d generations remaining",
            max(0, self.config.optimization.n_gen - start_gen),
        )

        # Run optimization with progress bar
        self._progress_bar = tqdm(
            total=self.config.optimization.n_gen - start_gen,
            desc='Optimizing',
            unit='gen',
            ncols=100,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}',
            file=sys.stdout,
        )

        self.res = minimize(
            self.problem,
            self.algorithm,
            self.termination,
            seed=self.config.optimization.seed,
            verbose=False,
            callback=self._save_checkpoint_callback,
        )

        self._progress_bar.close()
        self._progress_bar = None

        # Save final checkpoint (restore pop from Result if pymoo cleared it)
        final_path = self._get_checkpoint_path(self.config.optimization.n_gen)
        if self.algorithm.pop is None and self.res is not None and self.res.pop is not None:
            self.algorithm.pop = self.res.pop
            self.algorithm.n_gen = self.config.optimization.n_gen
        self._save_algorithm_state(self.algorithm, final_path)

        logger.info("Optimization complete: %d generations evaluated", self.res.algorithm.n_gen)

    def get_results(self) -> ParetoResults:
        """Extract Pareto front results from the completed optimization.

        Returns:
            ParetoResults with variable values, objectives, and population.
        """
        if self.res is None:
            raise RuntimeError("No results — call run() first")

        pop = self.res.pop
        if pop is None or len(pop) == 0:
            return ParetoResults()

        # Get all non-dominated solutions
        F = pop.get("F")
        X = pop.get("X")

        if F is None or X is None:
            return ParetoResults()

        # Filter feasible solutions (constraint satisfaction)
        feasible_mask = ~np.any(np.isnan(F), axis=1)
        F_feas = F[feasible_mask]
        X_feas = X[feasible_mask]

        if len(F_feas) == 0:
            return ParetoResults(X=X, F=F, population=pop)

        # Map indices to real values
        span_vals = self.problem.span_values
        cat_vals = self.problem.catenary_values

        X_real = np.zeros_like(X_feas, dtype=float)
        for i in range(len(X_feas)):
            s_idx = int(round(X_feas[i, 0]))
            c_idx = int(round(X_feas[i, 1]))
            s_idx = max(0, min(s_idx, len(span_vals) - 1))
            c_idx = max(0, min(c_idx, len(cat_vals) - 1))
            X_real[i, 0] = span_vals[s_idx]
            X_real[i, 1] = cat_vals[c_idx]

        # Get history if available
        history = getattr(self.res, "history", [])

        return ParetoResults(
            X=X_feas,
            X_real=X_real,
            F=F_feas,
            population=pop,
            history=history,
        )

    def get_pareto_front(self) -> np.ndarray | None:
        """Get just the Pareto front objective values.

        Returns:
            (n_solutions, n_obj) array or None if no results.
        """
        results = self.get_results()
        if len(results.F) == 0:
            return None
        # Filter to non-dominated solutions on the feasible set
        return results.F
