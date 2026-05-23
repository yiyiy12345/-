"""Output visualization module — Pareto front, radiation map, wind pressure plots.

All plots are saved as high-resolution PNGs (300 DPI) with clear labelling.
Uses the Figure API directly (no pyplot) for headless compatibility.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import numpy as np
from matplotlib.colors import Normalize

logger = logging.getLogger(__name__)


def _make_figure(nrows: int = 1, ncols: int = 1, figsize: tuple[int, int] = (8, 6)) -> tuple[Figure, Any]:
    """Create a figure with the Agg backend for headless rendering.

    Args:
        nrows, ncols: Subplot grid dimensions.
        figsize: Figure size in inches (width, height).

    Returns:
        (Figure, array of Axes) — compatible with pyplot's subplots return.
    """
    fig = Figure(figsize=figsize, dpi=150)
    FigureCanvas(fig)
    axes = fig.subplots(nrows=nrows, ncols=ncols)
    return fig, axes


def plot_pareto_front(
    F: np.ndarray,
    save_path: str,
    labels: tuple[str, str] | None = None,
    X_real: np.ndarray | None = None,
    title: str = "Pareto Front",
) -> str:
    """Plot the Pareto front as a scatter plot.

    Args:
        F: (n_solutions, 2) array of objective values.
        save_path: Output PNG file path.
        labels: Optional (x_label, y_label) tuple. Defaults to
                ("Solar Non-uniformity (CV)", "Wind Load (N)").
        X_real: Optional (n_solutions, 2) array of real variable values for annotation.
        title: Plot title.

    Returns:
        The save_path string.
    """
    if labels is None:
        labels = ("Solar Non-uniformity (CV)", "Wind Load (N)")

    fig, ax = _make_figure(figsize=(8, 6))

    ax.scatter(F[:, 0], F[:, 1], c="steelblue", s=60, alpha=0.8, edgecolors="navy",
               linewidths=0.5, zorder=5)

    # Mark ideal point (origin in minimization)
    ax.scatter([0], [0], c="red", marker="*", s=200, label="Ideal Point", zorder=10)

    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Annotate with variable values if provided
    if X_real is not None and len(X_real) == len(F):
        for i in range(len(F)):
            ax.annotate(
                f"S={X_real[i,0]:.1f},L={X_real[i,1]:.1f}",
                (F[i, 0], F[i, 1]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=7,
                alpha=0.7,
            )

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    logger.info("Pareto front plot saved: %s", save_path)
    return save_path


def plot_radiation_map(
    radiation_values: list[float],
    mesh_vertices: list[tuple[float, float, float]] | None = None,
    mesh_faces: list[tuple[int, ...]] | None = None,
    save_path: str = "radiation_map.png",
    title: str = "Solar Radiation Distribution",
) -> str:
    """Plot a pseudo-color radiation map.

    Args:
        radiation_values: Per-face radiation values (kWh/m²).
        mesh_vertices: Optional vertex coordinates for a mesh overlay.
        mesh_faces: Optional face indices for a mesh overlay.
        save_path: Output PNG file path.
        title: Plot title.

    Returns:
        The save_path string.
    """
    fig, axes = _make_figure(1, 2, figsize=(12, 5))

    # Histogram
    ax1 = axes[0]
    ax1.hist(radiation_values, bins=20, color="orange", edgecolor="darkorange", alpha=0.7)
    ax1.set_xlabel("Radiation (kWh/m²)")
    ax1.set_ylabel("Face Count")
    ax1.set_title("Radiation Distribution")
    ax1.grid(True, alpha=0.3)

    # Bar/colormap
    ax2 = axes[1]
    vals = np.array(radiation_values)
    x_pos = np.arange(len(vals))
    colors = matplotlib.colormaps['hot'](vals / (np.max(vals) if np.max(vals) > 0 else 1))
    ax2.bar(x_pos, vals, color=colors, width=0.8)
    ax2.set_xlabel("Face Index")
    ax2.set_ylabel("Radiation (kWh/m²)")
    ax2.set_title("Per-Face Radiation")
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    logger.info("Radiation map saved: %s", save_path)
    return save_path


def plot_wind_pressure(
    pressure_data: dict[str, Any],
    save_path: str = "wind_pressure.png",
    title: str = "Wind Pressure Distribution",
) -> str:
    """Plot wind pressure distribution across faces.

    Args:
        pressure_data: Dict from build_wind_visualization_data() with keys:
                       "face_count", "cos_angles", "projected_areas", "pressures".
        save_path: Output PNG file path.
        title: Plot title.

    Returns:
        The save_path string.
    """
    fig, axes = _make_figure(2, 2, figsize=(10, 8))

    cos_angles = pressure_data.get("cos_angles", [])
    proj_areas = pressure_data.get("projected_areas", [])
    pressures = pressure_data.get("pressures", [])

    # Histogram of cos angles
    if cos_angles:
        axes[0, 0].hist(cos_angles, bins=20, color="skyblue", edgecolor="steelblue", alpha=0.7)
        axes[0, 0].set_xlabel("cos(θ) — Face Angle to Wind")
        axes[0, 0].set_ylabel("Face Count")
        axes[0, 0].set_title("Face Orientation Distribution")
        axes[0, 0].grid(True, alpha=0.3)

    # Histogram of projected areas
    if proj_areas:
        axes[0, 1].hist(proj_areas, bins=20, color="salmon", edgecolor="darkred", alpha=0.7)
        axes[0, 1].set_xlabel("Projected Area (m²)")
        axes[0, 1].set_ylabel("Face Count")
        axes[0, 1].set_title("Projected Area Distribution")
        axes[0, 1].grid(True, alpha=0.3)

    # Pressure bar chart
    if pressures:
        p_arr = np.array(pressures)
        x = np.arange(len(p_arr))
        colors = matplotlib.colormaps['RdYlBu_r'](Normalize(0, 1)(np.abs(p_arr) / (np.max(np.abs(p_arr)) + 1e-12)))
        axes[1, 0].bar(x, p_arr, color=colors, width=0.8)
        axes[1, 0].set_xlabel("Face Index")
        axes[1, 0].set_ylabel("Pressure Proxy")
        axes[1, 0].set_title("Pressure Distribution")
        axes[1, 0].grid(True, alpha=0.3)

    # Scatter: cos angle vs area
    if cos_angles and proj_areas:
        axes[1, 1].scatter(cos_angles, proj_areas, c="green", alpha=0.5, s=20)
        axes[1, 1].set_xlabel("cos(θ)")
        axes[1, 1].set_ylabel("Projected Area (m²)")
        axes[1, 1].set_title("Angle vs Area")
        axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    logger.info("Wind pressure plot saved: %s", save_path)
    return save_path


def plot_variable_space(
    X: np.ndarray,
    F: np.ndarray,
    save_path: str = "variable_space.png",
    title: str = "Variable Space — Pareto Solutions",
) -> str:
    """Plot Pareto solutions in the variable (design) space.

    Args:
        X: (n_solutions, 2) array of variable values.
        F: (n_solutions, 2) array of objective values.
        save_path: Output PNG file path.
        title: Plot title.

    Returns:
        The save_path string.
    """
    fig, ax = _make_figure(figsize=(8, 6))

    if len(X) > 0 and len(F) > 0:
        # Color by uniformity score
        sc = ax.scatter(
            X[:, 0], X[:, 1],
            c=F[:, 0], cmap="viridis", s=80, alpha=0.9,
            edgecolors="black", linewidths=0.5, zorder=5,
        )
        fig.colorbar(sc, ax=ax, label="Non-uniformity (CV)")
    else:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")

    ax.set_xlabel("Span (m)")
    ax.set_ylabel("Catenary Length (m)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    logger.info("Variable space plot saved: %s", save_path)
    return save_path


def plot_pareto_front_3d(
    F: np.ndarray,
    save_path: str,
    labels: tuple[str, str, str] | None = None,
    X_real: np.ndarray | None = None,
    title: str = "3D Pareto Front",
) -> str:
    """Plot the Pareto front as a 3D scatter plot.

    Args:
        F: (n_solutions, 3) array of objective values.
        save_path: Output PNG file path.
        labels: Optional (x_label, y_label, z_label) tuple.
        X_real: Optional (n_solutions, 2) array of variable values for annotation.
        title: Plot title.

    Returns:
        The save_path string.
    """
    if labels is None:
        labels = ("Non-uniformity (CV)", "Wind Load (N)", "-Daylight (a.u.)")

    fig = Figure(figsize=(10, 8), dpi=150)
    FigureCanvas(fig)
    ax = fig.add_subplot(111, projection='3d')

    sc = ax.scatter(
        F[:, 0], F[:, 1], F[:, 2],
        c=F[:, 0], cmap="viridis", s=60, alpha=0.8,
        edgecolors="navy", linewidths=0.5,
    )
    fig.colorbar(sc, ax=ax, label="Non-uniformity (CV)")

    # Mark ideal point (origin in minimization space)
    ax.scatter([0], [0], [0], c="red", marker="*", s=200, label="Ideal Point")

    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_zlabel(labels[2])
    ax.set_title(title)
    ax.view_init(elev=25, azim=45)
    ax.legend()

    fig.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")

    logger.info("3D Pareto front saved: %s", save_path)
    return save_path


def generate_all_plots(
    results: Any,
    output_dir: str,
    prefix: str = "",
) -> dict[str, str]:
    """Generate all standard plots for optimization results.

    Args:
        results: ParetoResults object.
        output_dir: Output directory for plots.
        prefix: Optional prefix for filenames.

    Returns:
        Dict mapping plot name to file path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths: dict[str, str] = {}

    if len(results.F) > 0:
        if results.F.shape[1] >= 3:
            p = str(out_dir / f"{prefix}pareto_front_3d.png")
            plot_pareto_front_3d(results.F, p, X_real=results.X_real)
            paths["pareto_front_3d"] = p
        else:
            p = str(out_dir / f"{prefix}pareto_front.png")
            plot_pareto_front(results.F, p, X_real=results.X_real)
            paths["pareto_front"] = p

        p = str(out_dir / f"{prefix}variable_space.png")
        plot_variable_space(results.X_real, results.F, p)
        paths["variable_space"] = p

    return paths
