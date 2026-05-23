"""Catenary curve generation and lofted arch mesh transformation.

Generates ruled-surface meshes matching the Grasshopper model structure:
- Each arch = loft between straight baseline (Z=0) and catenary curve
- 8 identical arches arranged along Y with Z-level steps
- Direct Mesh3D output for ladybug simulation (no compas dependency)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from ladybug_geometry.geometry3d import Mesh3D, Point3D
from scipy.optimize import fsolve

logger = logging.getLogger(__name__)

# Default configuration matching object.3dm
DEFAULT_Z_OFFSETS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
DEFAULT_ARCH_WIDTH = 3.0
DEFAULT_N_ARCHES = 8
DEFAULT_N_DIV_X = 20
DEFAULT_N_DIV_Y = 4


def _catenary_diff(a: float, span: float, target_length: float) -> float:
    """Residual function: L - 2*a*sinh(S/(2a)) = 0.

    The catenary arc length formula: L = 2a * sinh(S/(2a))
    where S = span width, a = catenary parameter.
    """
    if a <= 0:
        return float("inf")
    half_s = span / (2.0 * a)
    if half_s > 500:
        return float("inf")
    return target_length - 2.0 * a * np.sinh(half_s)


def catenary_curve(span: float, catenary_length: float) -> np.ndarray:
    """Compute the catenary curve for given span and length.

    Solves L = 2*a*sinh(S/(2a)) for parameter 'a' using numerical root-finding.

    Args:
        span: Horizontal span width in meters.
        catenary_length: Target arc length along the catenary in meters.

    Returns:
        A (N, 2) numpy array of (x, y) points along the catenary.
        x ranges [-span/2, span/2], y (height) ranges [0, max_height].
        N ~ 100 points, giving a smooth curve.

    Raises:
        ValueError: If catenary_length < span (physically impossible for a catenary).
    """
    if catenary_length < span:
        raise ValueError(
            f"catenary_length ({catenary_length}) must be >= span ({span}) "
            f"for a valid catenary curve"
        )

    if abs(catenary_length - span) < 1e-6:
        n_pts = 100
        xs = np.linspace(-span / 2.0, span / 2.0, n_pts)
        ys = np.zeros_like(xs)
        return np.column_stack([xs, ys])

    guess = max(span / 2.0, 0.1)
    a_solution = fsolve(_catenary_diff, guess, args=(span, catenary_length))[0]

    if a_solution <= 0:
        a_solution = span * 10

    n_pts = 100
    xs = np.linspace(-span / 2.0, span / 2.0, n_pts)
    raw_ys = a_solution * (np.cosh(xs / a_solution) - 1.0)

    # Flip the catenary so it forms an arch (peak at center, ground at edges).
    # The raw catenary is U-shaped (lowest at x=0), but an arch must be
    # ∩-shaped (highest at x=0). We reflect vertically about the max height.
    max_height = a_solution * (np.cosh(span / (2.0 * a_solution)) - 1.0)
    ys = max_height - raw_ys

    return np.column_stack([xs, ys])


def create_loft_mesh(
    span: float,
    cat_length: float,
    arch_width: float = DEFAULT_ARCH_WIDTH,
    n_div_x: int = DEFAULT_N_DIV_X,
    n_div_y: int = DEFAULT_N_DIV_Y,
    y_offset: float = 0.0,
    z_offset: float = 0.0,
) -> Mesh3D:
    """Create a single lofted arch as a triangular Mesh3D.

    Each arch is a ruled surface between TWO different catenary curves of the
    same span but different lengths:
      - Short catenary (front edge, Y=0):  length = span + 0.5m
      - Long catenary  (back edge,  Y=*arch_width*): length = cat_length
    The surface is lofted between these two curves along Y, matching the
    Grasshopper model in object.3dm.

    Args:
        span: Span width in meters.
        cat_length: Long catenary arc length (top/back edge) in meters.
        arch_width: Width of each arch in Y direction (meters).
        n_div_x: Number of X-direction (span) subdivisions.
        n_div_y: Number of Y-direction (depth) subdivisions.
        y_offset: Y translation applied to all vertices.
        z_offset: Z translation applied to all vertices.

    Returns:
        A triangulated Mesh3D representing one arch.

    Raises:
        ValueError: If cat_length < span + 0.5 (short cat exceeds long cat).
    """
    short_length = span + 0.5
    if cat_length < short_length:
        raise ValueError(
            f"cat_length ({cat_length}) must be >= span + 0.5 ({short_length})"
        )

    # Compute BOTH catenary curves
    short_curve = catenary_curve(span, short_length)  # (N, 2) — front edge
    long_curve = catenary_curve(span, cat_length)     # (N, 2) — back edge

    # Both curves span [-span/2, span/2] in X — translate to [0, span]
    xs = short_curve[:, 0] + span / 2.0
    zs_short = short_curve[:, 1]
    zs_long = long_curve[:, 1]

    nx = len(xs)  # number of X subdivisions
    vertices: list[Point3D] = []
    faces: list[tuple[int, int, int]] = []

    # Build vertices: (n_div_y + 1) rows × nx columns
    #   j = 0      → front edge  (short catenary, lower arch)
    #   j = n_div_y → back edge   (long catenary, higher arch)
    #   intermediate rows are linearly interpolated in Z
    for j in range(n_div_y + 1):
        frac = j / n_div_y
        y = y_offset + arch_width * frac
        zs = zs_short + frac * (zs_long - zs_short)  # loft interpolation
        for i in range(nx):
            z = z_offset + zs[i]
            vertices.append(Point3D(xs[i], y, z))

    # Build faces: each quad → 2 triangles
    cols = nx
    for j in range(n_div_y):
        for i in range(nx - 1):
            v0 = j * cols + i          # bottom-left
            v1 = j * cols + (i + 1)    # bottom-right
            v2 = (j + 1) * cols + (i + 1)  # top-right
            v3 = (j + 1) * cols + i    # top-left

            # Two triangles, CCW winding for outward normals
            faces.append((v0, v1, v2))
            faces.append((v0, v2, v3))

    return Mesh3D(vertices, faces)


def merge_meshes(meshes: list[Mesh3D]) -> Mesh3D:
    """Merge multiple Mesh3D objects into a single Mesh3D.

    Concatenates vertices and re-indexes face indices accordingly.

    Args:
        meshes: List of Mesh3D objects to merge.

    Returns:
        A single Mesh3D containing all faces from input meshes.
    """
    if not meshes:
        raise ValueError("Cannot merge empty list of meshes")
    if len(meshes) == 1:
        return meshes[0]

    all_vertices: list[Point3D] = []
    all_faces: list[tuple[int, int, int]] = []
    vertex_offset = 0

    for mesh in meshes:
        all_vertices.extend(mesh.vertices)
        for face in mesh.faces:
            all_faces.append(tuple(idx + vertex_offset for idx in face))
        vertex_offset += len(mesh.vertices)

    return Mesh3D(all_vertices, all_faces)


def create_building(
    span: float,
    cat_length: float,
    z_offsets: list[float] | None = None,
    arch_width: float = DEFAULT_ARCH_WIDTH,
    n_div_x: int = DEFAULT_N_DIV_X,
    n_div_y: int = DEFAULT_N_DIV_Y,
) -> Mesh3D:
    """Generate the complete building mesh of 8 identical lofted arches.

    Creates 8 identical lofted arches arranged contiguously along the Y axis.
    All arches are at the same Z height (no step offsets).

    Args:
        span: Span width in meters.
        cat_length: Catenary arc length in meters.
        z_offsets: Z offsets per arch. Default: all zeros (flat row).
        arch_width: Arch width in Y direction (meters).
        n_div_x: Number of X subdivisions per arch.
        n_div_y: Number of Y subdivisions per arch.

    Returns:
        A single merged Mesh3D representing the entire building.
    """
    if z_offsets is None:
        z_offsets = DEFAULT_Z_OFFSETS

    n_arches = len(z_offsets)

    arches: list[Mesh3D] = []
    for i in range(n_arches):
        y_off = i * arch_width
        z_off = z_offsets[i]
        arch_mesh = create_loft_mesh(
            span=span,
            cat_length=cat_length,
            arch_width=arch_width,
            n_div_x=n_div_x,
            n_div_y=n_div_y,
            y_offset=y_off,
            z_offset=z_off,
        )
        arches.append(arch_mesh)

    merged = merge_meshes(arches)

    logger.info(
        "Building mesh: span=%.1f, cat=%.1f, %d arches, "
        "%d vertices, %d faces",
        span, cat_length, n_arches,
        len(merged.vertices), len(merged.faces),
    )
    return merged
