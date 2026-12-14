"""
Gaze-centered hyperbolic foveation.

A minimal, dependency-light implementation of the "hyperbolic foveated transform"
from Telescope (Ewen et al., 2026, https://arxiv.org/html/2604.06332v1), adapted so
the foveation is *centered at a 2D gaze coordinate* instead of a learned center.

The transform magnifies the region around the gaze point and gently compresses the
periphery, so the gazed-at region is effectively zoomed in. No learning / neural net
is involved: you just pick the gaze center `o` and two scalar shape parameters
`alpha` (zoom strength) and `p` (transition smoothness).

Math (normalized image coords x in [-1, 1]^2, gaze origin o):
    r        = ||x - o||
    h(x)     = o + (tanh(alpha * r) / r) * (x - o)        # Poincare-style contraction
    w(r)     = (1 - min(r / R, 1)) ** p                   # radial blend weight
    Phi(x)   = (1 - w(r)) * x + w(r) * h(x)               # forward transform

To render the warped image we need the inverse Phi^-1. The paper / web-demo recover it
with a fixed-point iteration, but since Phi is a *radial* map around o, the inverse is
really 1-D: invert the radial profile f(r) (see `_forward_radius`) with a small lookup
table. That is exact, much faster, and avoids the iteration's instability near the
zoom center.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

import cv2

EPS = 1e-8
DEFAULT_RADIUS = math.sqrt(2.0)  # reaches identity at the image corners (matches demo)
DEFAULT_LUT_SIZE = 4096


def _forward_radius(r: np.ndarray, alpha: float, p: float, radius: float) -> np.ndarray:
    """Radial profile of Phi: output radius as a function of input radius r.

    Because Phi is a radial map around the origin o, a point at distance r from o is
    sent to distance f(r) = (1 - w) * r + w * tanh(alpha * r) along the same ray,
    with w = (1 - min(r / R, 1)) ** p. This f is strictly increasing (Phi is a
    diffeomorphism), so it can be inverted by a 1-D lookup.
    """
    w = np.power(np.clip(1.0 - np.minimum(r / max(radius, EPS), 1.0), 0.0, 1.0), p)
    return (1.0 - w) * r + w * np.tanh(alpha * r)


def _build_inverse_map(
    W: int,
    H: int,
    ox: float,
    oy: float,
    alpha: float,
    p: float,
    radius: float,
    lut_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the (map_x, map_y) sampling grid for cv2.remap.

    Phi is radial around the gaze origin o, so inverting it reduces to inverting the
    1-D radial profile f(r) (see `_forward_radius`). For each output pixel at distance
    `rho` from o we find the source radius r = f^{-1}(rho) by interpolating a precomputed
    lookup table, then place the source point along the same ray. This is exact (to the
    LUT resolution), allocation-light, and far faster than iterating the full 2-D map.

    `ox`, `oy` are the gaze center in the normalized [-1, 1] frame. Coordinates are
    normalized per-axis (as in the reference implementation), so on non-square frames
    the foveated region is an axis-aligned ellipse rather than a perfect circle.
    """
    cx = np.float32((W - 1) / 2.0)
    cy = np.float32((H - 1) / 2.0)
    ox = np.float32(ox)
    oy = np.float32(oy)
    eps = np.float32(EPS)

    # Output pixel grid in normalized [-1, 1] coords, offset by the gaze origin.
    u = (np.arange(W, dtype=np.float32) - cx) / cx
    v = (np.arange(H, dtype=np.float32) - cy) / cy
    x_out, y_out = np.meshgrid(u, v)  # (H, W)
    dx = x_out - ox
    dy = y_out - oy
    rho = np.sqrt(dx * dx + dy * dy)  # output radius from o, per pixel

    # Build the 1-D forward profile f(r) over [0, r_max] and invert via interpolation.
    # f(r) == r for r >= radius, so r_max only needs to reach the farthest output radius.
    r_max = float(rho.max()) * 1.05 + 1e-3
    r_tab = np.linspace(0.0, r_max, int(lut_size), dtype=np.float64)
    f_tab = _forward_radius(r_tab, alpha, p, radius)  # strictly increasing
    r_src = np.interp(rho.astype(np.float64), f_tab, r_tab).astype(np.float32)

    scale = r_src / np.maximum(rho, eps)  # ratio of source radius to output radius
    x_src = ox + dx * scale
    y_src = oy + dy * scale

    # Back to pixel coordinates for cv2.remap.
    map_x = (x_src * cx + cx).astype(np.float32)
    map_y = (y_src * cy + cy).astype(np.float32)
    return map_x, map_y


def foveate(
    frame: np.ndarray,
    gaze_xy: Tuple[float, float],
    alpha: float = 2.0,
    p: float = 2.0,
    radius: float = DEFAULT_RADIUS,
    lut_size: int = DEFAULT_LUT_SIZE,
):
    """Warp an OpenCV frame around a gaze coordinate (x, y) in source pixels."""
    img = np.asarray(frame)
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D or 3D image, got shape {img.shape}")

    H, W = img.shape[:2]
    gx, gy = float(gaze_xy[0]), float(gaze_xy[1])

    # Normalize gaze to [-1, 1] per-axis (pixel-center convention).
    cx = (W - 1) / 2.0
    cy = (H - 1) / 2.0
    ox = (gx - cx) / cx
    oy = (gy - cy) / cy

    map_x, map_y = _build_inverse_map(W, H, ox, oy, alpha, p, radius, lut_size)
    warped = cv2.remap(
        img,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    return warped
