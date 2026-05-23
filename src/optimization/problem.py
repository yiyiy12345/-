"""pymoo problem definition for arch building optimization.

Defines the 2-variable, 2-objective optimization problem:
  Variables:    span index, catenary length index
  Objectives:   solar uniformity (minimize), wind load (minimize)
  Constraint:   catenary_length >= span
"""

from __future__ import annotations

import logging
from typing import Any, Callable

import numpy as np
from pymoo.core.problem import ElementwiseProblem

from src.utils.config import VariableConfig

logger = logging.getLogger(__name__)


def build_variable_values(cfg: VariableConfig) -> tuple[np.ndarray, np.ndarray]:
    """Build discrete arrays of variable values from config.

    Returns:
        (span_values, catenary_values) as 1D numpy arrays.
    """
    span_values = np.arange(cfg.span_min, cfg.span_max + cfg.span_step / 2, cfg.span_step)
    catenary_values = np.arange(
        cfg.catenary_min, cfg.catenary_max + cfg.catenary_step / 2, cfg.catenary_step
    )
    return span_values, catenary_values


class ArchOptimizationProblem(ElementwiseProblem):
    """2-variable, 3-objective building form optimization using NSGA-II.

    Variables (discrete indices):
        x[0] = index into span_values array
        x[1] = index into catenary_length_values array

    Objectives (all minimized):
        F[0] = solar radiation non-uniformity (CV, lower = more uniform)
        F[1] = wind load (N, lower = better)
        F[2] = -daylight_metric (lower = more indoor daylight)

    Constraint (g <= 0 means feasible):
        G[0] = catenary_length - span <= 0
    """

    def __init__(
        self,
        variable_cfg: VariableConfig,
        evaluator: Callable[[float, float], tuple[float, float, float, float]],
        **kwargs,
    ):
        """Initialize the problem.

        Args:
            variable_cfg: Variable configuration with min/max/step for span and catenary.
            evaluator: A callable(span, catenary_length) -> (uniformity, wind_load, neg_daylight, feasibility)
                       that runs the full simulation.
                       feasibility = 0 if valid, positive if constraint violated.
        """
        self.span_values, self.catenary_values = build_variable_values(variable_cfg)
        self.n_span = len(self.span_values)
        self.n_cat = len(self.catenary_values)
        self._evaluator = evaluator

        n_var = 2
        n_obj = 3
        n_ieq_constr = 1
        xl = np.array([0, 0], dtype=int)
        xu = np.array([self.n_span - 1, self.n_cat - 1], dtype=int)

        super().__init__(
            n_var=n_var,
            n_obj=n_obj,
            n_ieq_constr=n_ieq_constr,
            xl=xl,
            xu=xu,
            vtype=int,
            **kwargs,
        )

        logger.info(
            "Problem initialized: %d span values, %d catenary values = %d design points",
            self.n_span, self.n_cat, self.n_span * self.n_cat,
        )

    def _evaluate(self, x: np.ndarray, out: dict, *args, **kwargs) -> None:
        """Evaluate a single design point.

        Args:
            x: Variable vector [span_idx, catenary_idx].
            out: Output dict to fill with "F" (objectives) and "G" (constraints).
        """
        span_idx = int(round(x[0]))
        cat_idx = int(round(x[1]))

        # Clamp to valid range
        span_idx = max(0, min(span_idx, self.n_span - 1))
        cat_idx = max(0, min(cat_idx, self.n_cat - 1))

        span = float(self.span_values[span_idx])
        catenary_length = float(self.catenary_values[cat_idx])

        # Run the evaluator
        uniformity, wind_load, neg_daylight, feasibility = self._evaluator(span, catenary_length)

        out["F"] = np.array([uniformity, wind_load, neg_daylight], dtype=float)

        # Constraint: g <= 0 means feasible
        # catenary_length >= span + 0.5  =>  (span + 0.5) - cat_length <= 0
        # feasibility already includes the violation amount from the evaluator.
        out["G"] = np.array([feasibility], dtype=float)

        logger.debug(
            "Eval: span=%.1f, cat=%.1f → uniformity=%.4f, wind=%.1f N, "
            "neg_daylight=%.1f (G=%.2f)",
            span, catenary_length, uniformity, wind_load, neg_daylight, out["G"][0],
        )


class MockEvaluator:
    """Mock evaluator (pickle-safe) for testing without real simulation modules.

    Uses simple analytical models:
        - uniformity: higher for shorter catenary (sag), lower for longer (smoother)
        - wind load: proportional to span * height (simplified)
        - daylight: proportional to sag ratio (longer catenary = more daylight)
        - constraint: catenary_length >= span + 0.5
    """

    def __call__(self, span: float, catenary_length: float) -> tuple[float, float, float, float]:
        MIN_SAG = 0.5
        if catenary_length < span + MIN_SAG:
            return (1.0, 1e6, -1e6, span + MIN_SAG - catenary_length)

        sag_ratio = (catenary_length - span) / span
        uniformity = min(sag_ratio * 2.0, 1.0)

        height_factor = 1.0 + sag_ratio * 0.5
        wind_load = 0.5 * 1.225 * 1.0 * (span * 3.0 * height_factor) * 10.0 ** 2

        # Mock daylight: proportional to sag ratio
        daylight = sag_ratio * 1000.0

        return (uniformity, wind_load, -daylight, 0.0)


def make_mock_evaluator() -> MockEvaluator:
    """Create a mock evaluator for testing (returns a pickle-safe MockEvaluator)."""
    return MockEvaluator()
