"""Real simulation evaluator — replaces MockEvaluator with full simulation pipeline.

Evaluates a (span, catenary_length) design point by:
  1. Generating the building mesh via transform.create_building()
  2. Computing solar radiation uniformity (ladybug-radiance)
  3. Computing wind load (shape factor method)

Usage:
    evaluator = RealEvaluator(config)
    uniformity, wind_load, feasibility = evaluator(8.0, 11.0)
"""

from __future__ import annotations

import logging
import math
from typing import Any

from ladybug_geometry.geometry3d import Vector3D

from src.geometry.transform import create_building
from src.simulation.solar import build_sky_matrix, evaluate_solar_radiation
from src.simulation.wind import compute_wind_load
from src.simulation.daylight import compute_daylight_metric
from src.utils.config import Config

logger = logging.getLogger(__name__)


class RealEvaluator:
    """Real simulation evaluator using ladybug-radiance + shape-factor wind.

    Loads the EPW sky matrix once at init, then evaluates each (span, length)
    combination by generating geometry on the fly.

    Thread-safe for sequential pymoo evaluation (ElementwiseProblem).
    Pickle-safe: stores config, rebuilds SkyMatrix on deserialization.
    """

    def __init__(self, config: Config):
        """Initialize the evaluator.

        Args:
            config: Full configuration object with geometry/simulation params.
        """
        self._config = config
        self._sky_matrix = None  # Lazy-loaded on first call

        # Cache EPW path and north angle for pickle-safe rebuild
        self._epw_path = config.simulation.epw_file
        self._north_angle = config.simulation.north_angle

        logger.info(
            "RealEvaluator initialized: epw=%s, north=%.1f°, wind=%.1f m/s @ %.0f°, Cd=%.2f",
            self._epw_path, self._north_angle,
            config.simulation.wind_speed,
            config.simulation.wind_direction_degrees,
            config.simulation.wind_cd,
        )

    def _get_sky_matrix(self):
        """Lazy-load the SkyMatrix (saved on first call, for pickle resilience)."""
        if self._sky_matrix is None:
            logger.info("Building SkyMatrix from: %s", self._epw_path)
            self._sky_matrix = build_sky_matrix(
                self._epw_path,
                north=self._north_angle,
            )
        return self._sky_matrix

    def _wind_direction_vector(self) -> tuple[float, float, float]:
        """Convert wind_direction_degrees to a (dx, dy, dz) vector.

        wind_direction_degrees is the angle from the positive X axis,
        counterclockwise. The wind blows in that direction.
        """
        theta_rad = math.radians(self._config.simulation.wind_direction_degrees)
        return (math.cos(theta_rad), math.sin(theta_rad), 0.0)

    def __call__(self, span: float, cat_length: float) -> tuple[float, float, float, float]:
        """Evaluate a single (span, catenary_length) design point.

        Args:
            span: Arch span in meters.
            cat_length: Catenary arc length in meters.

        Returns:
            (uniformity_cv, wind_load_N, -daylight_metric, feasibility):
              - uniformity_cv: coefficient of variation (lower = more uniform)
              - wind_load_N: total wind load in Newtons
              - -daylight_metric: negative daylight (lower = more daylight, since we minimize)
              - feasibility: 0 if valid, (span + 0.5) - cat_length if violated
        """
        # Constraint: catenary must be at least 0.5m longer than span
        # (avoids degenerate flat-arch optimum where CV=wind=0)
        MIN_SAG = 0.5
        if cat_length < span + MIN_SAG:
            return (1.0, 1e6, -1e6, span + MIN_SAG - cat_length)

        # 1. Generate building mesh
        logger.debug("Generating building: span=%.1f, cat=%.1f", span, cat_length)
        config = self._config
        building_mesh = create_building(
            span=span,
            cat_length=cat_length,
            z_offsets=config.geometry.z_offsets,
            arch_width=config.geometry.arch_width,
        )

        # 2. Solar radiation evaluation
        sky = self._get_sky_matrix()
        solar_result = evaluate_solar_radiation(
            study_mesh=building_mesh,
            sky_matrix=sky,
        )
        uniformity_cv = solar_result.get("uniformity_cv", 0.0)

        # 3. Wind load evaluation
        wind_dir = self._wind_direction_vector()
        wind_load = compute_wind_load(
            meshes=[building_mesh],
            wind_speed=config.simulation.wind_speed,
            wind_direction=wind_dir,
            cd_value=config.simulation.wind_cd,
        )

        # 4. Daylight evaluation (simplified geometric model)
        daylight_metric = compute_daylight_metric(
            span=span,
            cat_length=cat_length,
            arch_width=config.geometry.arch_width,
            n_arches=len(config.geometry.z_offsets),
            reflectivity=config.daylight.reflectivity,
            form_factor_adjacent=config.daylight.form_factor_adjacent,
            inter_reflection_iterations=config.daylight.inter_reflection_iterations,
        )

        logger.debug(
            "Eval result: span=%.1f, cat=%.1f → uniformity=%.4f, wind=%.1f N, daylight=%.1f",
            span, cat_length, uniformity_cv, wind_load, daylight_metric,
        )
        return (uniformity_cv, wind_load, -daylight_metric, 0.0)


def make_mock_evaluator():
    """Create a simple mock evaluator for testing (no 3DM/EPW required).

    Uses the same MockEvaluator class from problem.py.
    """
    from src.optimization.problem import MockEvaluator
    return MockEvaluator()
