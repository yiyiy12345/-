"""Wind load evaluation module using shape factor (Cd) method.

Computes wind loading on building mesh geometry using a projected-area
approach with shape coefficients. NOT a CFD solver.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import numpy as np
from ladybug_geometry.geometry3d import Mesh3D, Vector3D, Point3D

logger = logging.getLogger(__name__)

# Standard air density (kg/m³) at 20°C, sea level
AIR_DENSITY = 1.225


def compute_projected_area(
    meshes: list[Mesh3D],
    direction: tuple[float, float, float],
) -> float:
    """Compute the total projected area of meshes onto a plane perpendicular to
    the given direction.

    For each face of each mesh, the face area is multiplied by
    |normal · direction_unit| (the absolute cosine of the angle between the
    face normal and the wind direction). This gives the effective projected area
    of that face in the wind direction.

    Args:
        meshes: List of ladybug Mesh3D objects.
        direction: A (dx, dy, dz) tuple representing the wind direction vector.
                   Does not need to be normalized.

    Returns:
        Total projected area (m²) in the specified direction.
    """
    dir_vec = Vector3D(direction[0], direction[1], direction[2])
    dir_len = dir_vec.magnitude
    if dir_len < 1e-12:
        return 0.0
    dir_unit = Vector3D(
        dir_vec.x / dir_len,
        dir_vec.y / dir_len,
        dir_vec.z / dir_len,
    )

    total_area = 0.0
    for mesh in meshes:
        for face in mesh.faces:
            if len(face) < 3:
                continue
            # Compute face area and normal
            v0 = Point3D(*mesh.vertices[face[0]])
            v1 = Point3D(*mesh.vertices[face[1]])
            v2 = Point3D(*mesh.vertices[face[2]])

            # Cross product for normal
            u = Vector3D(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z)
            w = Vector3D(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z)

            nx = u.y * w.z - u.z * w.y
            ny = u.z * w.x - u.x * w.z
            nz = u.x * w.y - u.y * w.x
            n_mag = np.sqrt(nx * nx + ny * ny + nz * nz)

            if n_mag < 1e-12:
                continue

            # Face area = half the cross product magnitude
            face_area = 0.5 * n_mag

            # Unit normal
            nu = Vector3D(nx / n_mag, ny / n_mag, nz / n_mag)

            # Projected area = face_area * max(0, normal · wind_direction)
            # Only windward faces (normal pointing against the wind) contribute
            cos_theta = -(nu.x * dir_unit.x + nu.y * dir_unit.y + nu.z * dir_unit.z)
            if cos_theta > 0:
                total_area += face_area * cos_theta

    return total_area


def compute_wind_load(
    meshes: list[Mesh3D],
    wind_speed: float,
    wind_direction: tuple[float, float, float],
    cd_value: float = 1.0,
) -> float:
    """Compute the wind load using the shape factor (Cd) method.

    F = 0.5 * ρ * Cd * A_proj * v²

    where:
        ρ = AIR_DENSITY (1.225 kg/m³)
        Cd = shape coefficient (drag coefficient)
        A_proj = projected area in the wind direction (m²)
        v = wind speed (m/s)

    Args:
        meshes: List of ladybug Mesh3D objects representing the building.
        wind_speed: Wind speed in m/s at reference height.
        wind_direction: (dx, dy, dz) tuple for wind direction.
        cd_value: Drag/shape coefficient (default: 1.0).

    Returns:
        Total wind load in Newtons (N).
    """
    if wind_speed <= 0:
        return 0.0

    # Convert wind_direction to horizontal if dz not specified
    if abs(wind_direction[2]) < 1e-12 and wind_direction[2] == 0.0:
        # Direction is in the horizontal plane; normalize to unit
        proj_area = compute_projected_area(meshes, wind_direction)
    else:
        proj_area = compute_projected_area(meshes, wind_direction)

    load = 0.5 * AIR_DENSITY * cd_value * proj_area * (wind_speed ** 2)
    logger.info(
        "Wind load: v=%.1f m/s, Cd=%.2f, A_proj=%.2f m² → F=%.1f N",
        wind_speed, cd_value, proj_area, load,
    )
    return load


def compute_wind_load_weighted(
    meshes: list[Mesh3D],
    wind_scenarios: list[dict],
) -> tuple[float, dict[str, Any]]:
    """Compute wind load with multi-direction weighting.

    Args:
        meshes: List of Mesh3D objects.
        wind_scenarios: List of dicts, each with keys:
            - "speed": wind speed (m/s)
            - "direction": (dx, dy, dz) tuple
            - "weight": float weight for this scenario (sum should be 1.0)
            - "cd_value": optional Cd override (default: 1.0)

    Returns:
        (total_weighted_load, details_dict)
    """
    total_load = 0.0
    details: dict[str, Any] = {"scenarios": []}

    for scenario in wind_scenarios:
        speed = scenario.get("speed", 0.0)
        direction = scenario.get("direction", (1.0, 0.0, 0.0))
        weight = scenario.get("weight", 1.0)
        cd = scenario.get("cd_value", 1.0)

        load = compute_wind_load(meshes, speed, direction, cd)
        weighted = load * weight
        total_load += weighted

        details["scenarios"].append({
            "speed": speed,
            "direction": direction,
            "weight": weight,
            "cd_value": cd,
            "load": load,
            "weighted_load": weighted,
        })

    details["total_weighted_load"] = total_load
    return total_load, details


@lru_cache(maxsize=32)
def _build_wind_visualization_data(
    meshes_tuple: tuple,
    direction: tuple[float, float, float],
) -> dict[str, Any]:
    """Prepare wind visualization data (pressure distribution).

    Args:
        meshes_tuple: Hashable representation of meshes (vertices, faces).
        direction: Wind direction as (dx, dy, dz).

    Returns:
        Dict with per-face projected areas, pressure values, and angles.
    """
    dir_vec = Vector3D(direction[0], direction[1], direction[2])
    dir_len = dir_vec.magnitude
    dir_unit = Vector3D(1, 0, 0)
    if dir_len > 1e-12:
        dir_unit = Vector3D(
            dir_vec.x / dir_len,
            dir_vec.y / dir_len,
            dir_vec.z / dir_len,
        )

    data: dict[str, Any] = {
        "face_normals": [],
        "face_areas": [],
        "projected_areas": [],
        "cos_angles": [],
        "pressure_values": [],
    }

    # Note: meshes_tuple format is ((v1x,v1y,v1z,...), (f1,f2,f3,...))
    raise NotImplementedError(
        "Wind visualization data builder uses LRU cache wrapper. "
        "Call with actual Mesh3D objects."
    )


def build_wind_visualization_data(
    meshes: list[Mesh3D],
    direction: tuple[float, float, float],
) -> dict[str, Any]:
    """Build per-face wind visualization data for plotting.

    Args:
        meshes: List of Mesh3D objects.
        direction: Wind direction as (dx, dy, dz).

    Returns:
        Dict with per-face data: areas, projected areas, normals, pressures.
    """
    dir_vec = Vector3D(direction[0], direction[1], direction[2])
    dir_len = dir_vec.magnitude
    if dir_len < 1e-12:
        return {"face_count": 0, "cos_angles": [], "projected_areas": []}

    dir_unit = Vector3D(
        dir_vec.x / dir_len, dir_vec.y / dir_len, dir_vec.z / dir_len,
    )

    cos_angles: list[float] = []
    proj_areas: list[float] = []
    pressures: list[float] = []
    normals_list: list[tuple] = []

    for mesh in meshes:
        for face in mesh.faces:
            if len(face) < 3:
                continue
            v0 = Point3D(*mesh.vertices[face[0]])
            v1 = Point3D(*mesh.vertices[face[1]])
            v2 = Point3D(*mesh.vertices[face[2]])

            u = Vector3D(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z)
            w = Vector3D(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z)

            nx = u.y * w.z - u.z * w.y
            ny = u.z * w.x - u.x * w.z
            nz = u.x * w.y - u.y * w.x
            n_mag = np.sqrt(nx * nx + ny * ny + nz * nz)
            if n_mag < 1e-12:
                continue

            face_area = 0.5 * n_mag
            nu = (nx / n_mag, ny / n_mag, nz / n_mag)

            cos_theta = abs(nu[0] * dir_unit.x + nu[1] * dir_unit.y + nu[2] * dir_unit.z)
            proj = face_area * cos_theta

            cos_angles.append(cos_theta)
            proj_areas.append(proj)
            normals_list.append(nu)
            # Pressure proxy: p = 0.5 * ρ * Cd * v² * cos(θ)
            # Here we just store the geometric factor; speed/Cd added later
            pressures.append(0.5 * AIR_DENSITY * proj)

    return {
        "face_count": len(cos_angles),
        "cos_angles": cos_angles,
        "projected_areas": proj_areas,
        "face_normals": normals_list,
        "pressures": pressures,
    }
