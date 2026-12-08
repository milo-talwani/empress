"""Optical and photometric measurements used to qualify a camera pose."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .registration import points_in_hull, project_points
from .session import EmpressError


def focus_texture(gray: np.ndarray, mapping: dict[str, Any], layout: dict[str, Any]) -> float | None:
    """Measure unwanted mid-frequency texture in several registered module interiors."""
    values = []
    h, w = gray.shape
    for module in layout["modules"]:
        x, y = module["x"], module["y"]
        dw, dh = module["width"], module["height"]
        # Take a camera-space crop around the center, away from module boundaries.
        points = [[x + dw / 2, y + dh / 2], [x + dw / 4, y + dh / 4],
                  [x + dw * 3 / 4, y + dh * 3 / 4]]
        if not points_in_hull(mapping, points):
            continue
        center, a, b = project_points(mapping, points)
        u, v = np.round(center).astype(int)
        radius = min(40, int(min(np.linalg.norm(center - a), np.linalg.norm(center - b)) / 3))
        if radius < 8 or not (radius <= u < w - radius and radius <= v < h - radius):
            continue
        roi = gray[v-radius:v+radius, u-radius:u+radius].astype(np.float32)
        if not 15 < float(roi.mean()) < 240:
            continue
        band = cv2.GaussianBlur(roi, (0, 0), 0.8) - cv2.GaussianBlur(roi, (0, 0), 8)
        values.append(float(band.std() / roi.mean()))
    return float(np.median(values)) if values else None


def fit_tone_curve(samples: list[tuple[float, float]], gamma: float) -> dict[str, list[float]]:
    """Fit a camera-code curve against an assumed display transfer function."""
    if len(samples) < 3 or not np.isfinite(gamma) or gamma <= 0:
        raise EmpressError("Tone calibration requires at least three gray levels and a positive gamma")
    levels, codes = np.asarray(sorted(samples), dtype=float).T
    if (not np.isfinite(codes).all() or not np.isfinite(levels).all()
            or np.any(np.diff(codes) <= 1) or codes[-1] >= 245 or levels[0] != 0 or levels[-1] > 255
            or np.any(np.diff(levels) <= 0)):
        raise EmpressError("Tone ramp is clipped, unstable, or has invalid gray levels")
    return {"camera": codes.tolist(), "linear": (255 * (levels / 255) ** gamma).tolist()}


def vertical_gap(
    green: np.ndarray, mapping: dict[str, Any], seam: dict[str, Any],
) -> float | None:
    """Estimate the difference between the emitter gap and local emitter pitch."""
    if seam["axis"] != "v" or seam["span"] < 32:
        return None
    center = seam["pos"] - 0.5
    y_mid = seam["start"] + seam["span"] / 2
    projected = project_points(mapping, [[center, y_mid], [center + 1, y_mid]])
    if np.linalg.norm(projected[1] - projected[0]) < 3:
        return None
    offsets = np.linspace(-2.9, 2.9, 117)
    rows = np.arange(seam["start"] + 12, seam["start"] + seam["span"] - 12, 2)
    x, y = np.meshgrid(center + offsets, rows)
    wall = np.stack((x, y), axis=-1)
    if not points_in_hull(mapping, wall[np.ix_([0, -1], [0, -1])].reshape(-1, 2)):
        return None
    uv = project_points(mapping, wall.reshape(-1, 2)).reshape(wall.shape).astype(np.float32)
    h, w = green.shape
    if np.any(uv[..., 0] < 1) or np.any(uv[..., 0] >= w-1) or np.any(uv[..., 1] < 1) or np.any(uv[..., 1] >= h-1):
        return None
    samples = cv2.remap(green, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR)
    peaks = []
    for expected in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
        indices = np.flatnonzero(np.abs(offsets - expected) <= 0.31)
        window = samples[:, indices]
        selected = np.argmax(window, axis=1)
        good = (
            (selected > 0) & (selected < len(indices) - 1)
            & (np.ptp(window, axis=1) > 5) & (window.max(axis=1) < 245)
        )
        peaks.append(np.where(good, offsets[indices[selected]], np.nan))
    positions = np.array(peaks)
    good = np.isfinite(positions).all(axis=0)
    if good.sum() < max(4, len(rows) / 2):
        return None
    spacing = np.diff(positions[:, good], axis=0)
    local = np.median(spacing[[0, 1, 3, 4]], axis=0)
    differences = (spacing[2] - local) / local
    if float(np.ptp(np.percentile(differences, [25, 75]))) > 0.12:
        return None
    return float(np.median(differences))
