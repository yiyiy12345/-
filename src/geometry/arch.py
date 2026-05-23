"""Arch geometry data structures and extraction logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import rhino3dm as r3d


@dataclass
class ArchGeometry:
    """Represents a single arch profile from the 3DM model.

    Attributes:
        curve: The raw rhino3dm curve object.
        span_direction: "x" or "y" — the direction the arch spans across.
        baseline: Approximate width of the arch (span) in model units.
        index: Position index within the row of arches.
    """
    curve: r3d.Common
    span_direction: str = "x"
    baseline: float = 0.0
    index: int = 0


@dataclass
class ArchRow:
    """A row of repeated arches extracted from the 3DM model.

    Attributes:
        arches: List of ArchGeometry objects, one per arch.
        count: Number of arches in the row.
        spacing: Approximate center-to-center spacing between adjacent arches.
    """
    arches: list[ArchGeometry] = field(default_factory=list)
    count: int = 0
    spacing: float = 0.0


def extract_arch_profile(geometry: dict[str, Any]) -> ArchRow:
    """Extract arch profiles from loaded 3DM geometry.

    Args:
        geometry: The dict returned by ``loader.load_3dm()``.

    Returns:
        An ArchRow containing all identified arch geometries.
    """
    raw_arches = geometry.get("arches", [])
    if not raw_arches:
        # No ArcCurve objects found — try fallback: look for any curve-like object
        for obj in geometry.get("objects", []):
            geo = obj.Geometry
            if isinstance(geo, (r3d.ArcCurve, r3d.NurbsCurve, r3d.LineCurve)):
                raw_arches.append(geo)

    unit = geometry.get("unit", "m")

    arches: list[ArchGeometry] = []
    for i, c in enumerate(raw_arches):
        bbox = c.GetBoundingBox()
        if bbox is None:
            continue

        dx = abs(bbox.Max.X - bbox.Min.X)
        dy = abs(bbox.Max.Y - bbox.Min.Y)
        direction = "y" if dy > dx else "x"
        baseline = max(dx, dy)

        arches.append(ArchGeometry(
            curve=c,
            span_direction=direction,
            baseline=baseline,
            index=i,
        ))

    count = len(arches)

    # Estimate spacing from first two arches
    spacing = 0.0
    if count >= 2:
        bbox0 = arches[0].curve.GetBoundingBox()
        bbox1 = arches[1].curve.GetBoundingBox()
        if bbox0 and bbox1:
            center0 = (bbox0.Min + bbox0.Max) * 0.5
            center1 = (bbox1.Min + bbox1.Max) * 0.5
            if arches[0].span_direction == "x":
                spacing = abs(center1.X - center0.X)
            else:
                spacing = abs(center1.Y - center0.Y)

    return ArchRow(arches=arches, count=count, spacing=spacing)
