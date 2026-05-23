"""Solar radiation evaluation module using ladybug-radiance.

Provides sky matrix construction from EPW files and radiation analysis
on building mesh geometry via Radiance's gendaymtx + RadiationStudy.

⚠ NOTE: np.dot() hangs on this machine (OpenBLAS bug with large >=200xN matrices).
All radiation computations use np.sum(A * B, axis=N) to bypass BLAS entirely.
"""

from __future__ import annotations

import logging
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from ladybug_geometry.geometry3d import Mesh3D
from ladybug_radiance.intersection import sky_intersection_matrix
from ladybug_radiance.skymatrix import SkyMatrix
from ladybug.viewsphere import view_sphere

logger = logging.getLogger(__name__)


def build_sky_matrix(
    epw_path: str,
    hoys: list[int] | None = None,
    north: float = 0.0,
    high_density: bool = False,
    ground_reflectance: float = 0.2,
) -> SkyMatrix:
    """Build a SkyMatrix from an EPW weather file.

    Args:
        epw_path: Full path to the EPW weather file.
        hoys: List of hours of the year to analyze (0-8759).
              If None, the full year (8760 hours) is used.
        north: Counterclockwise angle (degrees) between North and +Y.
        high_density: If True, use Reinhart sky (higher resolution, ~4x patches).
        ground_reflectance: Average ground reflectance (0-1), default 0.2.

    Returns:
        A SkyMatrix ready for use in radiation studies.

    Raises:
        FileNotFoundError: If the EPW file does not exist.
    """
    epw = Path(epw_path)
    if not epw.exists():
        raise FileNotFoundError(f"EPW file not found: {epw_path}")

    sky = SkyMatrix.from_epw(
        str(epw),
        hoys=hoys,
        north=north,
        high_density=high_density,
        ground_reflectance=ground_reflectance,
    )
    sky.compute_sky()
    if sky.data is not None:
        data_arr = sky.data
        n_patches = (data_arr.shape[1] - 1) if hasattr(data_arr, 'shape') else len(data_arr) - 1
    else:
        n_patches = 0
    logger.info(
        "SkyMatrix built from %s: %d sky patches, %s density",
        epw.name,
        n_patches,
        "high" if high_density else "standard",
    )
    return sky


def evaluate_solar_radiation(
    study_mesh: Mesh3D,
    sky_matrix: SkyMatrix,
    context_meshes: list[Mesh3D] | None = None,
    offset_distance: float = 0.1,
    by_vertex: bool = False,
    sim_folder: str | None = None,
) -> dict[str, Any]:
    """Evaluate solar radiation on a study mesh using ladybug-radiance.

    ⚠ This function bypasses RadiationStudy.compute() because np.dot() hangs on
    this machine for matrix-vector products (OpenBLAS AVX bug). We use
    sky_intersection_matrix() directly (its tensor-contraction np.dot works) and
    compute radiation via np.sum(A * B, axis=1).

    Args:
        study_mesh: Ladybug Mesh3D representing the building surfaces to analyze.
        sky_matrix: SkyMatrix built from an EPW file.
        context_meshes: List of Mesh3D and/or Face3D representing context
                        geometry (buildings, trees, etc.) that can block the sky.
        offset_distance: Offset distance for sensor points (meters).
        by_vertex: If True, evaluate per-vertex; if False, per-face.
        sim_folder: Path for intermediate Radiance files. If None, uses a
                    temporary directory that is NOT automatically cleaned up.

    Returns:
        A dict with:
            - "radiation_values": list[float] — radiation per face/vertex (kWh/m²)
            - "irradiance_values": list[float] — irradiance per face/vertex (W/m²)
            - "total_radiation": float — total radiation on the mesh (kWh)
            - "uniformity_cv": float — coefficient of variation (std/mean)
            - "uniformity_range": float — max - min
            - "uniformity_minmax": float — 1 - min/max (0=uniform, 1=non-uniform)
    """
    if context_meshes is None:
        context_meshes = []

    if sim_folder is None:
        sim_folder = tempfile.mkdtemp(prefix="radiance_")

    # Determine sensor points and normals
    if by_vertex:
        points = study_mesh.vertices
        normals = study_mesh.vertex_normals
    else:
        points = study_mesh.face_centroids
        normals = study_mesh.face_normals

    # Apply offset if needed
    if offset_distance != 0:
        points = tuple(
            pt.move(vec * offset_distance) for pt, vec in zip(points, normals)
        )

    # Build sky vectors (Tregenza dome + ground)
    lb_vecs = view_sphere.reinhart_dome_vectors if sky_matrix.high_density \
        else view_sphere.tregenza_dome_vectors
    if sky_matrix.north != 0:
        north_angle = math.radians(sky_matrix.north)
        lb_vecs = tuple(vec.rotate_xy(north_angle) for vec in lb_vecs)
    lb_grnd_vecs = tuple(vec.reverse() for vec in lb_vecs)
    vectors = lb_vecs + lb_grnd_vecs

    # Compute intersection matrix via Radiance
    # Include the study mesh itself as context so arches shade each other.
    # Sensors are offset 0.1m along the face normal, so a face does NOT
    # self-occlude — but the face opposite and adjacent faces DO occlude.
    all_context: list[Mesh3D] = list(context_meshes) + [study_mesh]
    int_mtx = sky_intersection_matrix(
        sky_matrix, points, normals, all_context,
        offset_distance=0.0, numericalize=True,
        sim_folder=sim_folder,
    )
    # int_mtx shape: (n_sensors, n_vectors) where n_vectors = n_patches * 2

    # Compute radiation values (bypass np.dot which hangs for matrix-vector)
    _metadata, direct_vals, diffuse_vals = sky_matrix.data
    direct_arr = np.array(direct_vals, dtype=np.float64)
    diffuse_arr = np.array(diffuse_vals, dtype=np.float64)
    sky_rad = direct_arr + diffuse_arr

    grd_val = float(sky_rad.sum() / len(sky_rad)) * sky_matrix.ground_reflectance
    ground_rad = np.full(len(sky_rad), grd_val, dtype=np.float64)
    all_rad = np.concatenate([sky_rad, ground_rad])

    # SAFE: np.sum(A * B, axis=1) avoids the BLAS machine-vector np.dot bug
    rad_values = np.sum(int_mtx * all_rad, axis=1).tolist()

    # Compute irradiance (W/m²) from radiation (kWh/m²)
    wea_duration_hours = sky_matrix.wea_duration if hasattr(sky_matrix, 'wea_duration') else None
    if wea_duration_hours is not None and wea_duration_hours > 0:
        irrad_values = [r * 1000.0 / wea_duration_hours for r in rad_values]
    else:
        irrad_values = [r * 1000.0 for r in rad_values]

    # Compute total radiation
    if by_vertex:
        full_area = study_mesh.area
        total_rad = sum(rad_values) / full_area if full_area > 0 else 0.0
    else:
        total_rad = sum(
            r * a for r, a in zip(rad_values, study_mesh.face_areas)
        )

    result: dict[str, Any] = {
        "radiation_values": rad_values,
        "irradiance_values": irrad_values,
        "total_radiation": total_rad,
    }

    # Compute uniformity metrics
    arr = np.array(rad_values, dtype=float)
    if len(arr) > 1 and np.mean(arr) > 0:
        result["uniformity_cv"] = float(np.std(arr, ddof=1) / np.mean(arr))
    else:
        result["uniformity_cv"] = 0.0

    result["uniformity_range"] = float(np.max(arr) - np.min(arr)) if len(arr) > 0 else 0.0

    if len(arr) > 0 and np.min(arr) > 0:
        result["uniformity_minmax"] = 1.0 - float(np.min(arr) / np.max(arr))
    elif len(arr) > 0:
        result["uniformity_minmax"] = 1.0
    else:
        result["uniformity_minmax"] = 0.0

    logger.info(
        "Radiation study complete: %d samples, total %.2f kWh, CV=%.4f",
        len(rad_values), total_rad, result["uniformity_cv"],
    )
    return result


def compute_uniformity(
    radiation_values: list[float],
    metric: str = "cv",
) -> float:
    """Compute solar radiation uniformity from a list of per-face radiation values.

    Args:
        radiation_values: List of radiation values in kWh/m².
        metric: One of "cv" (coefficient of variation), "range" (max - min),
                or "minmax" (1 - min/max).

    Returns:
        Uniformity score. Lower is more uniform for "cv" and "range".
    """
    arr = np.array(radiation_values, dtype=float)
    if len(arr) == 0:
        return 0.0

    if metric == "cv":
        mean = np.mean(arr)
        if mean <= 0 or len(arr) < 2:
            return 0.0
        return float(np.std(arr, ddof=1) / mean)
    elif metric == "range":
        return float(np.max(arr) - np.min(arr))
    elif metric == "minmax":
        mn, mx = np.min(arr), np.max(arr)
        if mx <= 0:
            return 1.0
        return float(1.0 - mn / mx)
    else:
        raise ValueError(f"Unknown uniformity metric: '{metric}'")
