"""Daylight simulation module — indoor daylight optimization objective.

Models the indoor daylight entering each arch through the back-face glazing
(bounded by the long catenary curve and its chord).

The model accounts for:
  1. Glazing opening area (proportional to catenary height)
  2. Sky exposure variation (end arches see more sky than interior arches)
  3. Inter-reflection between adjacent arches (radiosity model)

This is a simplified geometric model suitable for optimization — not a full
Radiance simulation. The metric increases with catenary length, counteracting
the uniformity and wind-load objectives.

Usage:
    metric = compute_daylight_metric(span=8.0, cat_length=11.0, arch_width=3.0, n_arches=8)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.geometry.transform import catenary_curve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _opening_area(span: float, cat_length: float) -> float:
    """Compute the glazing opening cross-sectional area.

    The area between the catenary curve and its chord (the straight line
    connecting the two endpoints at z=0).

    For the long catenary at the back of an arch, this is the area of the
    'window opening' in the X-Z plane before extrusion in Y.

    Uses trapezoidal integration on the catenary curve points.

    Args:
        span: Arch span in meters.
        cat_length: Catenary arc length in meters.

    Returns:
        Opening cross-sectional area in m². Returns 0 if cat_length < span + 0.5.
    """
    # The constraint cat_length >= span + 0.5 is enforced upstream, but
    # we gracefully handle any degenerate inputs.
    if cat_length < span + 0.01:
        return 0.0

    curve = catenary_curve(span, cat_length)               # (N, 2)
    xs = curve[:, 0] + span / 2.0                          # [0, span]
    zs = curve[:, 1]                                       # height at each x

    # Trapezoidal integration of ∫z(x) dx from 0 to span
    area = 0.0
    for i in range(len(xs) - 1):
        area += (zs[i] + zs[i + 1]) * (xs[i + 1] - xs[i]) / 2.0
    return float(area)


def _compute_per_arch_daylight(
    span: float,
    cat_length: float,
    arch_width: float,
    n_arches: int,
    *,
    reflectivity: float = 0.5,
    form_factor_adjacent: float = 0.15,
) -> list[float]:
    """Compute the direct daylight contribution for each arch.

    The glazing for arch i is a ruled surface connecting:
      - Front (y = i × W): cross-section of short catenary (fixed)
      - Back  (y = (i+1) × W): cross-section of long catenary (variable)

    The "daylight aperture" per arch = arch_width × average opening area.
    End arches (0, N-1) have one side exposed to the exterior and receive
    more direct sky light.

    Args:
        span: Arch span in meters.
        cat_length: Long catenary length in meters.
        arch_width: Depth of each arch in meters.
        n_arches: Number of arches.
        reflectivity: Interior surface reflectivity (0-1).
        form_factor_adjacent: Form factor between adjacent arches.

    Returns:
        List of length n_arches with direct daylight per arch.
    """
    # Opening cross-sectional areas
    A_short = _opening_area(span, span + 0.5)   # short catenary (front)
    A_long  = _opening_area(span, cat_length)   # long catenary (back)

    if A_long <= 0:
        return [0.0] * n_arches

    # Per-arch direct light
    direct_per_arch: list[float] = []
    for i in range(n_arches):
        # Average opening area across the arch depth
        avg_opening = (A_short + A_long) / 2.0

        # The glazing "aperture volume" = opening_area × depth
        aperture_volume = avg_opening * arch_width

        # Sky exposure: end arches see more sky on one exposed side
        if i == 0 or i == n_arches - 1:
            sky_factor = 1.0      # one side fully exposed
        else:
            sky_factor = 0.65     # interior arches partially shaded

        direct_per_arch.append(aperture_volume * sky_factor)

    return direct_per_arch


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_daylight_metric(
    span: float,
    cat_length: float,
    arch_width: float,
    n_arches: int = 8,
    *,
    reflectivity: float = 0.5,
    form_factor_adjacent: float = 0.15,
    inter_reflection_iterations: int = 5,
) -> float:
    """Compute indoor daylight metric for optimization.

    The metric models:
      1. Glazing aperture volume per arch (directly tied to catenary length)
      2. Sky exposure variation between end and interior arches
      3. Inter-reflection between adjacent arches (simplified radiosity)

    Args:
        span: Arch span in meters.
        cat_length: Long catenary arc length in meters.
        arch_width: Depth of each arch in meters.
        n_arches: Number of arches.
        reflectivity: Interior surface diffuse reflectivity (0-1, default 0.5).
        form_factor_adjacent: Form factor between adjacent arches for
            light exchange (0-1, default 0.15).
        inter_reflection_iterations: Radiosity iterations (default 5).

    Returns:
        Daylight metric value. Higher = more indoor daylight.
        Units: m³ (volume-integrated aperture area).
        Returns 0 for infeasible designs (cat_length < span + 0.5).

    Note:
        This is a geometric proxy, not a full Radiance simulation.
        It is designed to be fast (O(n_arches)) for use in optimization.
        The metric is monotonic with catenary length: longer catenary →
        taller arch → larger glazing → more daylight. This directly
        counteracts the uniformity and wind-load objectives that push
        toward flatter arches.
    """
    if cat_length < span + 0.5:
        return 0.0

    # 1. Direct light per arch
    direct = _compute_per_arch_daylight(
        span, cat_length, arch_width, n_arches,
        reflectivity=reflectivity,
        form_factor_adjacent=form_factor_adjacent,
    )

    if not direct or all(v <= 0 for v in direct):
        return 0.0

    # 2. Radiosity: D = S + ρ·F·D  (solve iteratively)
    #    D_i[t+1] = S_i + ρ·F·(D_{i-1}[t] + D_{i+1}[t])
    D = list(direct)  # initial = direct light
    for _ in range(inter_reflection_iterations):
        D_new = list(direct)
        for i in range(n_arches):
            left  = D[i - 1] if i > 0 else 0.0
            right = D[i + 1] if i < n_arches - 1 else 0.0
            D_new[i] += reflectivity * form_factor_adjacent * (left + right)
        D = D_new

    total_daylight = sum(D)

    logger.debug(
        "Daylight metric: span=%.1f, cat=%.1f → A_short=%.1f m², "
        "A_long=%.1f m², direct=%.1f, total=%.1f",
        span, cat_length, _opening_area(span, span + 0.5),
        _opening_area(span, cat_length), sum(direct), total_daylight,
    )

    return float(total_daylight)


# ---------------------------------------------------------------------------
# Convenience function for standalone testing
# ---------------------------------------------------------------------------

def quick_test() -> None:
    """Run a quick sanity check on the daylight metric."""
    test_cases = [
        (6.0, 10.0),   # minimum span, short catenary
        (9.5, 10.0),   # current optimum
        (8.5, 12.0),   # user's test case
        (12.0, 13.0),  # maximum span, long catenary
    ]
    print("=== Daylight Metric Quick Test ===")
    print(f"{'Span':>6} {'Length':>8} {'Daylight':>10}")
    for span, cat_len in test_cases:
        metric = compute_daylight_metric(span, cat_len, arch_width=3.0, n_arches=8)
        print(f"{span:>6.1f} {cat_len:>8.1f} {metric:>10.1f}")


if __name__ == "__main__":
    quick_test()
