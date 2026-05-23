"""3DM model loader — reads Rhino 3DM files using rhino3dm (no Rhino process)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import rhino3dm as r3d


def load_3dm(path: str) -> dict[str, Any]:
    """Load a Rhino 3DM file and return its geometry data.

    Args:
        path: Path to the .3dm file.

    Returns:
        A dictionary with:
            - "objects": list of raw rhino3dm.Common objects
            - "arches": list of rhino3dm.ArcCurve extracted from the file
            - "unit": str describing the model unit (e.g. "mm", "cm", "m")

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be parsed as a 3DM file.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"3DM file not found: {path}")
    if not p.is_file():
        raise FileNotFoundError(f"Path is not a file: {path}")

    try:
        model = r3d.File3dm.Read(str(p))
    except Exception as e:
        raise ValueError(f"Failed to parse 3DM file '{path}': {e}")

    # Determine unit system
    unit_map = {
        0: "mm",
        1: "cm",
        2: "m",
        3: "km",
        4: "in",
        5: "ft",
        6: "yd",
        7: "mi",
    }
    unit_code = model.Settings.ModelUnitSystem
    unit = unit_map.get(unit_code, f"unknown(code={unit_code})")

    # Collect all geometry objects
    obj_list: list[r3d.Common] = []
    arch_list: list[r3d.ArcCurve] = []

    for obj in model.Objects:
        geo = obj.Geometry
        if geo is None:
            continue
        obj_list.append(obj)

        # Identify arch-like curves (ArcCurve is common for arch profiles)
        if isinstance(geo, r3d.ArcCurve):
            arch_list.append(geo)
        elif isinstance(geo, r3d.NurbsCurve):
            # Some 3DM exports may use NurbsCurve for arch profiles
            arch_list.append(geo)

    return {
        "objects": obj_list,
        "arches": arch_list,
        "unit": unit,
        "raw_model": model,
    }


def detect_arch_direction(arch_curves: list) -> tuple[str, float]:
    """Heuristically detect the span direction and approximate span width.

    Returns:
        (direction_hint, avg_span) where direction_hint is "x" or "y".
    """
    if not arch_curves:
        return ("x", 0.0)

    spans = []
    for c in arch_curves:
        bbox = c.GetBoundingBox()
        if bbox:
            dx = abs(bbox.Max.X - bbox.Min.X)
            dy = abs(bbox.Max.Y - bbox.Min.Y)
            spans.append((dx, dy))

    if not spans:
        return ("x", 0.0)

    avg_dx = sum(s[0] for s in spans) / len(spans)
    avg_dy = sum(s[1] for s in spans) / len(spans)

    if avg_dy > avg_dx:
        return ("y", avg_dy)
    return ("x", avg_dx)
