"""Result export module — CSV reports and summary text.

Exports optimization results to CSV and generates human-readable summaries.
"""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.optimization.runner import ParetoResults
from src.utils.config import Config

logger = logging.getLogger(__name__)


def export_csv(
    results: ParetoResults,
    config: Config,
    save_path: str,
) -> str:
    """Export Pareto front results to a CSV file.

    Columns:
        rank, span (m), catenary_length (m), uniformity_score, wind_load (N)

    Args:
        results: ParetoResults from the optimization runner.
        config: Configuration used for the optimization.
        save_path: Output CSV file path.

    Returns:
        The save_path string.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "rank", "span_m", "catenary_length_m",
            "uniformity_score_cv", "wind_load_N", "daylight_metric",
        ])

        X = results.X_real if len(results.X_real) > 0 else results.X
        F = results.F

        for i in range(len(F)):
            span = float(X[i, 0]) if X is not None and i < len(X) else 0.0
            cat_len = float(X[i, 1]) if X is not None and i < len(X) else 0.0
            uniformity = float(F[i, 0])
            wind_load = float(F[i, 1])
            daylight = -float(F[i, 2]) if F.shape[1] >= 3 else 0.0

            writer.writerow([i + 1, f"{span:.2f}", f"{cat_len:.2f}",
                             f"{uniformity:.6f}", f"{wind_load:.2f}", f"{daylight:.2f}"])

    logger.info("CSV exported: %s (%d rows)", save_path, len(F))
    return save_path


def find_knee_point(F: np.ndarray) -> int:
    """Find the knee point on a Pareto front using normalized distance to ideal point.

    The knee point is the solution closest to the utopia (ideal) point
    after normalizing each objective to [0, 1].

    Args:
        F: (n_solutions, 2) array of objective values (minimization).

    Returns:
        Index of the knee point solution in F.
    """
    if len(F) == 0:
        return -1
    if len(F) == 1:
        return 0

    # Normalize each objective to [0, 1]
    f_min = np.min(F, axis=0)
    f_max = np.max(F, axis=0)

    f_range = f_max - f_min
    f_range[f_range < 1e-12] = 1.0  # Avoid division by zero

    F_norm = (F - f_min) / f_range

    # Distance to ideal point (origin in normalized space)
    distances = np.sqrt(np.sum(F_norm ** 2, axis=1))
    return int(np.argmin(distances))


def export_summary(
    results: ParetoResults,
    config: Config,
    save_path: str,
    n_evaluations: int = 0,
    elapsed_time: float = 0.0,
) -> str:
    """Export a text summary of the optimization run.

    Args:
        results: ParetoResults from the optimization runner.
        config: Configuration used.
        save_path: Output file path (.txt or .md).
        n_evaluations: Total number of function evaluations.
        elapsed_time: Total elapsed time in seconds.

    Returns:
        The save_path string.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    F = results.F
    X_real = results.X_real

    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("OPTIMIZATION SUMMARY REPORT")
    lines.append("=" * 60)
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # Configuration snapshot
    lines.append("--- Configuration ---")
    o = config.optimization
    lines.append(f"  Population size:  {o.population_size}")
    lines.append(f"  Generations:      {o.n_gen}")
    lines.append(f"  Seed:             {o.seed}")
    v = config.variables
    lines.append(f"  Span range:       {v.span_min} – {v.span_max} (step {v.span_step})")
    lines.append(f"  Catenary range:   {v.catenary_min} – {v.catenary_max} (step {v.catenary_step})")
    lines.append(f"  EPW file:         {config.simulation.epw_file}")
    lines.append(f"  3DM file:         {config.geometry.model_3dm}")
    lines.append("")

    # Run stats
    lines.append("--- Run Statistics ---")
    lines.append(f"  Total evaluations: {n_evaluations}")
    lines.append(f"  Elapsed time:      {elapsed_time:.1f} s")
    lines.append(f"  Pareto solutions:  {len(F)}")
    lines.append("")

    # Objective ranges
    if len(F) > 0:
        lines.append("--- Objective Ranges ---")
        lines.append(f"  Non-uniformity (CV): {np.min(F[:,0]):.4f} – {np.max(F[:,0]):.4f}")
        lines.append(f"  Wind load (N):       {np.min(F[:,1]):.1f} – {np.max(F[:,1]):.1f}")
        if F.shape[1] >= 3:
            lines.append(f"  Daylight (a.u.):     {-np.max(F[:,2]):.1f} – {-np.min(F[:,2]):.1f}")
        lines.append("")

        # Knee point
        knee_idx = find_knee_point(F)
        if knee_idx >= 0:
            lines.append("--- Recommended (Knee) Solution ---")
            lines.append(f"  Solution index:   {knee_idx + 1}")
            k_x = X_real[knee_idx] if len(X_real) > knee_idx else None
            if k_x is not None:
                lines.append(f"  Span (m):         {k_x[0]:.2f}")
                lines.append(f"  Catenary length:  {k_x[1]:.2f}")
            lines.append(f"  Non-uniformity:   {F[knee_idx,0]:.6f}")
            lines.append(f"  Wind load (N):    {F[knee_idx,1]:.2f}")
            if F.shape[1] >= 3:
                lines.append(f"  Daylight (a.u.):    {-F[knee_idx,2]:.2f}")
            lines.append("")

    # All solutions
    lines.append("--- All Pareto Solutions ---")
    if F.shape[1] >= 3:
        lines.append(f"  {'Rank':>4}  {'Span':>7}  {'Length':>7}  {'Uniformity':>12}  {'Wind Load':>10}  {'Daylight':>10}")
        lines.append(f"  {'-'*4}  {'-'*7}  {'-'*7}  {'-'*12}  {'-'*10}  {'-'*10}")
    else:
        lines.append(f"  {'Rank':>4}  {'Span':>7}  {'Length':>7}  {'Uniformity':>12}  {'Wind Load':>10}")
        lines.append(f"  {'-'*4}  {'-'*7}  {'-'*7}  {'-'*12}  {'-'*10}")
    for i in range(min(len(F), 50)):  # Limit to 50 for readability
        if F.shape[1] >= 3:
            lines.append(
                f"  {i+1:>4}  {X_real[i,0]:>7.2f}  {X_real[i,1]:>7.2f}  "
                f"{F[i,0]:>12.6f}  {F[i,1]:>10.2f}  {-F[i,2]:>10.2f}"
            )
        else:
            lines.append(
                f"  {i+1:>4}  {X_real[i,0]:>7.2f}  {X_real[i,1]:>7.2f}  "
                f"{F[i,0]:>12.6f}  {F[i,1]:>10.2f}"
            )
    lines.append("")

    lines.append("=" * 60)

    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info("Summary exported: %s", save_path)
    return save_path
