"""3DM export module — saves top Pareto solutions as Rhino 3DM files.

Uses the new lofted-arch geometry from transform.py to export accurate
meshes (not approximations) into Rhino-readable .3dm files.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rhino3dm as r3d

from src.geometry.transform import create_building
from src.optimization.runner import ParetoResults
from src.utils.config import Config

logger = logging.getLogger(__name__)


def _make_building_model(
    span: float,
    cat_length: float,
    config: Config,
) -> r3d.Mesh | None:
    """Create a rhino3dm Mesh from the lofted-arch building geometry.

    Args:
        span: Arch span in meters.
        cat_length: Catenary arc length in meters.
        config: Configuration with geometry params (z_offsets, arch_width).

    Returns:
        A rhino3dm Mesh object, or None if failed.
    """
    try:
        # Generate the building mesh from our geometry module
        lb_mesh = create_building(
            span=span,
            cat_length=cat_length,
            z_offsets=config.geometry.z_offsets,
            arch_width=config.geometry.arch_width,
        )

        # Convert ladybug Mesh3D to rhino3dm Mesh
        r3d_mesh = r3d.Mesh()

        # Add vertices
        for pt in lb_mesh.vertices:
            r3d_mesh.Vertices.Add(pt.x, pt.y, pt.z)

        # Add faces (all triangles)
        for face in lb_mesh.faces:
            if len(face) == 3:
                r3d_mesh.Faces.AddFace(face[0], face[1], face[2])
            elif len(face) == 4:
                r3d_mesh.Faces.AddFace(face[0], face[1], face[2], face[3])

        r3d_mesh.Normals.ComputeNormals()
        r3d_mesh.Compact()

        return r3d_mesh

    except Exception as e:
        logger.warning("Failed to create building mesh: %s", e)
        return None


def export_top_solutions_3dm(
    results: ParetoResults,
    config: Config,
    output_dir: str,
    top_k: int = 5,
) -> list[str]:
    """Export top Pareto solutions as individual 3DM files.

    Each file contains a full mesh of the building at that design point.

    Args:
        results: ParetoResults from the optimization runner.
        config: Configuration used.
        output_dir: Directory for output 3DM files.
        top_k: Number of top solutions to export.

    Returns:
        List of paths to generated .3dm files.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_real = results.X_real if len(results.X_real) > 0 else results.X
    F = results.F
    n_sol = min(len(F), top_k)

    if n_sol == 0:
        logger.warning("No solutions to export")
        return []

    # Rank by knee point proximity
    f_min = np.min(F, axis=0)
    f_max = np.max(F, axis=0)
    f_range = f_max - f_min
    f_range[f_range < 1e-12] = 1.0
    F_norm = (F - f_min) / f_range
    distances = np.sqrt(np.sum(F_norm ** 2, axis=1))
    sorted_indices = np.argsort(distances)

    exported: list[str] = []
    for rank, idx in enumerate(sorted_indices[:n_sol]):
        span = float(X_real[idx, 0])
        cat_len = float(X_real[idx, 1])

        filename = f"solution_rank_{rank + 1}_span_{span:.1f}_length_{cat_len:.1f}.3dm"
        filepath = str(out_dir / filename)

        model = r3d.File3dm()
        building_mesh = _make_building_model(span, cat_len, config)
        if building_mesh is not None:
            attr = r3d.ObjectAttributes()
            attr.Name = f"Building_rank{rank+1}_span{span:.1f}_length{cat_len:.1f}"
            attr.LayerIndex = 0
            model.Objects.AddMesh(building_mesh, attr)

        model.Write(filepath, 7)
        exported.append(filepath)
        logger.info("3DM exported: %s (span=%.1f, cat=%.1f)", filepath, span, cat_len)

    return exported


def export_combined_3dm(
    results: ParetoResults,
    config: Config,
    save_path: str,
    top_k: int = 5,
) -> str:
    """Export all top solutions into a single 3DM file.

    Each solution is placed on a separate layer with an X-offset
    for visual comparison.

    Args:
        results: ParetoResults from the optimization runner.
        config: Configuration used.
        save_path: Output .3dm file path.
        top_k: Number of top solutions to include.

    Returns:
        The save_path string.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)

    X_real = results.X_real if len(results.X_real) > 0 else results.X
    F = results.F
    n_sol = min(len(F), top_k)

    if n_sol == 0:
        logger.warning("No solutions to export")
        return save_path

    # Rank by knee point proximity
    f_min = np.min(F, axis=0)
    f_max = np.max(F, axis=0)
    f_range = f_max - f_min
    f_range[f_range < 1e-12] = 1.0
    F_norm = (F - f_min) / f_range
    distances = np.sqrt(np.sum(F_norm ** 2, axis=1))
    sorted_indices = np.argsort(distances)

    model = r3d.File3dm()

    for rank, idx in enumerate(sorted_indices[:n_sol]):
        span = float(X_real[idx, 0])
        cat_len = float(X_real[idx, 1])

        # Create a modified config with a temporary arch_width for X-offset
        import copy
        local_config = copy.deepcopy(config)
        # Use the original config for generation, then offset the mesh
        building_mesh = _make_building_model(span, cat_len, config)
        if building_mesh is not None:
            # Translate the mesh by rank * (span + 2) in X
            offset_x = rank * (span + 2.0)
            for v in range(len(building_mesh.Vertices)):
                pt = building_mesh.Vertices[v]
                building_mesh.Vertices[v] = (pt.X + offset_x, pt.Y, pt.Z)

            attr = r3d.ObjectAttributes()
            attr.Name = f"Building_rank{rank+1}"
            attr.LayerIndex = rank
            model.Objects.AddMesh(building_mesh, attr)

    model.Write(save_path, 7)
    logger.info("Combined 3DM exported: %s (%d solutions)", save_path, n_sol)
    return save_path
