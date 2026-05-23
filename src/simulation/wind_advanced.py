"""Advanced wind pressure model using zone-based pressure coefficients (Cp).

Computes per-face wind pressure distribution on building meshes using
a quasi-steady approach with Cp values from building codes (ASCE 7 / Eurocode).

This is a significant improvement over the simple projected-area method:
  - Windward faces: positive pressure (Cp ≈ +0.8)
  - Leeward faces: suction (Cp ≈ -0.5)
  - Roof ridge: high suction from flow separation (Cp ≈ -1.2)
  - Side/gable faces: suction (Cp ≈ -0.7)
  - Roof windward slope: moderate pressure (Cp ≈ +0.4)
  - Roof leeward slope: moderate suction (Cp ≈ -0.6)

Used ONLY for final visualization — the optimizer continues using the fast
projected-area method in wind.py.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from ladybug_geometry.geometry3d import Mesh3D, Vector3D, Point3D

from src.simulation.wind import AIR_DENSITY

logger = logging.getLogger(__name__)

# Pressure coefficients per zone (ASCE 7-10 / Eurocode 1-1-4 inspired)
CP_VALUES = {
    "windward_wall":   0.80,   # face directly facing wind
    "leeward_wall":   -0.50,   # face sheltered from wind
    "side_wall":      -0.70,   # face parallel to wind direction
    "windward_roof":   0.40,   # roof slope facing wind
    "leeward_roof":   -0.60,   # roof slope sheltered from wind
    "roof_ridge":     -1.20,   # high suction at crown
    "gable_end":      -0.70,   # end wall parallel to wind
}

# Classification thresholds
ROOF_NZ_THRESHOLD = 0.20       # normal z-component above this = roof face
WINDWARD_COS_THRESHOLD = 0.15  # dot product above this = windward
LEEWARD_COS_THRESHOLD = -0.15  # dot product below this = leeward
RIDGE_ZONE_FRACTION = 0.18     # fraction of span near ridge classified as ridge


def classify_face_cp(
    normal: tuple[float, float, float],
    centroid_x: float,
    span: float,
    wind_dx: float,
    wind_dy: float,
) -> tuple[float, str]:
    """Determine the Cp value and zone name for a single face.

    Classification hierarchy:
      1. Roof vs wall (based on normal z-component)
      2. Windward / leeward / side (based on normal · wind_dir)
      3. Ridge zone overrides for roof faces near crown

    Args:
        normal: (nx, ny, nz) unit face normal.
        centroid_x: X-coordinate of face centroid (m).
        span: Arch span (m).
        wind_dx: Wind direction x-component (unit vector).
        wind_dy: Wind direction y-component (unit vector).

    Returns:
        (cp_value, zone_name)
    """
    nx, ny, nz = normal
    cos_theta_h = nx * wind_dx + ny * wind_dy  # horizontal alignment with wind
    is_roof = nz > ROOF_NZ_THRESHOLD

    if is_roof:
        # Roof face — check ridge proximity first
        dist_from_center = abs(centroid_x - span / 2.0) / (span / 2.0)
        if dist_from_center < RIDGE_ZONE_FRACTION:
            return CP_VALUES["roof_ridge"], "roof_ridge"

        if cos_theta_h > WINDWARD_COS_THRESHOLD:
            return CP_VALUES["windward_roof"], "windward_roof"
        else:
            return CP_VALUES["leeward_roof"], "leeward_roof"
    else:
        # Wall-like face
        if cos_theta_h > WINDWARD_COS_THRESHOLD:
            return CP_VALUES["windward_wall"], "windward_wall"
        elif cos_theta_h < LEEWARD_COS_THRESHOLD:
            return CP_VALUES["leeward_wall"], "leeward_wall"
        else:
            return CP_VALUES["side_wall"], "side_wall"


def compute_wind_pressure_map(
    mesh: Mesh3D,
    wind_speed: float,
    wind_direction: tuple[float, float, float],
) -> dict:
    """Compute per-face wind pressure using zone-based Cp method.

    For each face of the mesh:
      1. Compute face centroid, normal, area
      2. Classify face into Cp zone
      3. Pressure = Cp * 0.5 * ρ * v²

    Args:
        mesh: Ladybug Mesh3D representing the building.
        wind_speed: Wind speed at reference height (m/s).
        wind_direction: (dx, dy, dz) unit vector for wind direction.

    Returns:
        Dict with per-face arrays:
          - face_centroids: [(cx,cy,cz), ...]
          - face_normals: [(nx,ny,nz), ...]
          - face_areas: [area, ...]
          - zones: [zone_name, ...]
          - cp_values: [Cp, ...]
          - pressures_pa: [pressure, ...] in Pascals (N/m²)
          - forces: [force, ...] in Newtons (force = pressure * area)
          - total_force_N: float — sum of |force| over all faces
    """
    dir_len = math.sqrt(
        wind_direction[0]**2 + wind_direction[1]**2 + wind_direction[2]**2
    )
    if dir_len < 1e-12:
        return {"total_force_N": 0.0}
    wdx = wind_direction[0] / dir_len
    wdy = wind_direction[1] / dir_len

    # Determine effective span from mesh vertex X range
    xs = [v.x for v in mesh.vertices]
    span = max(xs) - min(xs)
    dynamic_pressure = 0.5 * AIR_DENSITY * wind_speed * wind_speed

    centroids: list[tuple[float, float, float]] = []
    normals_list: list[tuple[float, float, float]] = []
    areas: list[float] = []
    zones: list[str] = []
    cp_vals: list[float] = []
    pressures_pa: list[float] = []
    forces: list[float] = []

    for face in mesh.faces:
        if len(face) < 3:
            continue

        v0 = mesh.vertices[face[0]]
        v1 = mesh.vertices[face[1]]
        v2 = mesh.vertices[face[2]]

        # Vectors
        ux = v1.x - v0.x; uy = v1.y - v0.y; uz = v1.z - v0.z
        wx = v2.x - v0.x; wy = v2.y - v0.y; wz = v2.z - v0.z

        # Normal (cross product)
        nx = uy * wz - uz * wy
        ny = uz * wx - ux * wz
        nz = ux * wy - uy * wx
        n_mag = math.sqrt(nx*nx + ny*ny + nz*nz)
        if n_mag < 1e-12:
            continue

        face_area = 0.5 * n_mag
        nu = (nx / n_mag, ny / n_mag, nz / n_mag)

        # Centroid
        if len(face) == 3:
            cx = (v0.x + v1.x + v2.x) / 3.0
            cy = (v0.y + v1.y + v2.y) / 3.0
            cz = (v0.z + v1.z + v2.z) / 3.0
        else:
            v3 = mesh.vertices[face[3]]
            cx = (v0.x + v1.x + v2.x + v3.x) / 4.0
            cy = (v0.y + v1.y + v2.y + v3.y) / 4.0
            cz = (v0.z + v1.z + v2.z + v3.z) / 4.0

        # Classify and compute
        cp, zone = classify_face_cp(nu, cx, span, wdx, wdy)
        pressure = cp * dynamic_pressure  # Pa (N/m²)
        force = pressure * face_area      # N

        centroids.append((cx, cy, cz))
        normals_list.append(nu)
        areas.append(face_area)
        zones.append(zone)
        cp_vals.append(cp)
        pressures_pa.append(pressure)

        # Use absolute for total (suction still exerts load)
        forces.append(force)

    total_force = sum(abs(f) for f in forces)

    result = {
        "face_centroids": centroids,
        "face_normals": normals_list,
        "face_areas": areas,
        "zones": zones,
        "cp_values": cp_vals,
        "pressures_pa": pressures_pa,
        "forces": forces,
        "total_force_N": total_force,
        "n_faces": len(forces),
        "span_m": span,
        "wind_speed_m_s": wind_speed,
        "dynamic_pressure_Pa": dynamic_pressure,
    }

    # Count zone stats
    zone_counts: dict[str, int] = {}
    for z in zones:
        zone_counts[z] = zone_counts.get(z, 0) + 1
    result["zone_counts"] = zone_counts

    logger.info(
        "Advanced wind: v=%.1f m/s, total=%.0f N (%d faces, %d zones)",
        wind_speed, total_force, len(forces), len(zone_counts),
    )
    return result
