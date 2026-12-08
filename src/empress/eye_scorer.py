"""Simulated-eye signed seam contrast scorer with measured black subtraction and occlusion guard."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .patches import channel_definitions
from .registration import points_in_hull, project_points
from .session import EmpressError

BAND_WEIGHTS = np.array([0.15, 0.15, 0.15, 0.15, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)


def to_luminance(image: np.ndarray) -> np.ndarray:
    """Convert RGB or grayscale capture to Rec.709 float32 luminance."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    raise EmpressError(f"Expected 2D or 3-channel image, got {arr.shape}")


class EyeScorer:
    """Extract signed local contrast minus displaced in-tile controls across all covered seams."""

    def __init__(
        self,
        mapping: dict[str, Any],
        layout: dict[str, Any],
        ctrl_offset_max: float = 24.0,
        blur_wall_px: float = 0.0,
        min_signal: float = 15.0,
        clip_level: float = 245.0,
        max_clip_fraction: float = 0.01,
        edge_margin_px: float = 3.0,
    ) -> None:
        if mapping.get("layout_hash") != layout["hash"]:
            raise EmpressError("Locator mapping layout_hash does not match layout.hash")
        self.mapping = mapping
        self.layout = layout
        self.blur_wall_px = float(blur_wall_px)
        self.min_signal = float(min_signal)
        self.clip_level = float(clip_level)
        self.max_clip_fraction = float(max_clip_fraction)

        self.off = np.arange(-12.0, 12.01, 0.5, dtype=np.float64)  # 49 cross-seam points
        self.along_off = np.arange(-2.0, 2.01, 1.0, dtype=np.float64)  # 5 along-seam rows
        self.core_mask = np.abs(self.off) <= 1.5
        self.flank_mask = (np.abs(self.off) >= 7.0) & (np.abs(self.off) <= 11.0)
        self.shoulder_mask = (np.abs(self.off) >= 2.0) & (np.abs(self.off) <= 6.0)

        h, w = int(mapping["image_shape"][0]), int(mapping["image_shape"][1])
        self.image_shape = (h, w)

        self.covered_seams: list[dict[str, Any]] = []
        self.uncovered_seams: list[str] = []
        uv_blocks: list[np.ndarray] = []
        pitches: list[float] = []

        for seam in layout["seams"]:
            span = int(seam["span"])
            if span < 32:
                self.uncovered_seams.append(seam["id"])
                continue
            ctrl_offset = min(float(ctrl_offset_max), 0.35 * min(float(seam["neg_width"]), float(seam["pos_width"])))
            band_centers = [
                span * 0.125,
                span * 0.375,
                span * 0.625,
                span * 0.875,
                3.0,
                11.0,
                span - 11.0,
                span - 3.0,
            ]
            seam_wall_pts: list[np.ndarray] = []
            for t in band_centers:
                along = self.along_off + float(seam["start"]) + float(t)
                for strip_offset in (0.0, -ctrl_offset, ctrl_offset):
                    xx, yy = np.meshgrid(self.off + float(seam["pos"]) - 0.5 + strip_offset, along)
                    if seam["axis"] == "h":
                        xx, yy = yy, xx
                    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1)
                    seam_wall_pts.append(pts)

            stacked_wall = np.concatenate(seam_wall_pts, axis=0)
            if not points_in_hull(mapping, stacked_wall, perimeter_margin=10.0, perimeter_band=20.0):
                self.uncovered_seams.append(seam["id"])
                continue

            proj = project_points(mapping, stacked_wall)
            if (
                np.any(proj[:, 0] < edge_margin_px)
                or np.any(proj[:, 0] > w - 1 - edge_margin_px)
                or np.any(proj[:, 1] < edge_margin_px)
                or np.any(proj[:, 1] > h - 1 - edge_margin_px)
            ):
                self.uncovered_seams.append(seam["id"])
                continue

            # Local camera pixels per wall pixel across the seam center
            mid = float(seam["start"]) + 0.5 * span
            step_pts = (
                [[seam["pos"] - 0.5, mid], [seam["pos"] + 0.5, mid]]
                if seam["axis"] == "v"
                else [[mid, seam["pos"] - 0.5], [mid, seam["pos"] + 0.5]]
            )
            step_uv = project_points(mapping, step_pts)
            pitches.append(float(np.linalg.norm(step_uv[1] - step_uv[0])))

            self.covered_seams.append(seam)
            uv_blocks.append(proj.reshape(8, 3, len(self.along_off), len(self.off), 2))

        self.covered_seam_ids = [s["id"] for s in self.covered_seams]
        self.uncovered_seam_ids = list(self.uncovered_seams)
        self.median_pitch = float(np.median(pitches)) if pitches else 0.0
        if uv_blocks:
            self.uv = np.concatenate(uv_blocks, axis=0).astype(np.float32)  # (N_covered*8, 3, 5, 49, 2)
        else:
            self.uv = np.zeros((0, 3, len(self.along_off), len(self.off), 2), dtype=np.float32)

    def score(self, rgb: np.ndarray, black_rgb: np.ndarray | None = None) -> dict[str, Any]:
        """Compute signed seam band contrasts and validity flags for every covered seam."""
        raw_lum = to_luminance(rgb)
        if tuple(raw_lum.shape) != self.image_shape or not np.isfinite(raw_lum).all():
            raise EmpressError(
                f"Image shape {tuple(raw_lum.shape)} != mapping shape {self.image_shape} or non-finite pixels"
            )

        if black_rgb is not None:
            black_lum = to_luminance(black_rgb)
            if tuple(black_lum.shape) != self.image_shape or not np.isfinite(black_lum).all():
                raise EmpressError("Black frame shape mismatch or non-finite pixels")
            lum = np.maximum(raw_lum - black_lum, 0.0)
        else:
            lum = raw_lum

        if self.blur_wall_px > 0.0 and self.median_pitch > 0.0:
            lum_work = cv2.GaussianBlur(lum, (0, 0), self.blur_wall_px * self.median_pitch)
        else:
            lum_work = lum

        seam_map: dict[str, dict[str, Any]] = {}
        for sid in self.uncovered_seam_ids:
            seam_map[sid] = {
                "covered": False,
                "valid": False,
                "reason": "outside_registered_hull_or_frame",
                "bands": None,
                "shoulder_abs": None,
            }

        if self.covered_seams:
            n_covered = len(self.covered_seams)
            u_grid = self.uv[..., 0].reshape(-1, len(self.along_off) * len(self.off))
            v_grid = self.uv[..., 1].reshape(-1, len(self.along_off) * len(self.off))

            sampled = cv2.remap(lum_work, u_grid, v_grid, cv2.INTER_LINEAR).reshape(
                n_covered, 8, 3, len(self.along_off), len(self.off)
            )
            raw_sampled = cv2.remap(raw_lum, u_grid, v_grid, cv2.INTER_LINEAR).reshape(
                n_covered, 8, 3, len(self.along_off), len(self.off)
            )

            ref = sampled[:, :, :, :, self.flank_mask].mean(axis=(3, 4))  # (N, 8, 3)
            core = sampled[:, :, :, :, self.core_mask].mean(axis=(3, 4))
            contrast = (core - ref) / np.maximum(ref, 1e-6)
            signed_bands = contrast[:, :, 0] - 0.5 * (contrast[:, :, 1] + contrast[:, :, 2])

            prof = (sampled.mean(axis=3) - ref[:, :, :, None]) / np.maximum(ref[:, :, :, None], 1e-6)
            ctrl_prof = prof[:, :, 0, :] - 0.5 * (prof[:, :, 1, :] + prof[:, :, 2, :])
            shoulder_abs = np.abs(ctrl_prof[:, :, self.shoulder_mask]).mean(axis=2)

            for i, seam in enumerate(self.covered_seams):
                clip_frac = float((raw_sampled[i] >= self.clip_level).mean())
                min_ref = float(ref[i].min())
                valid = True
                reason = None
                if clip_frac > self.max_clip_fraction:
                    valid = False
                    reason = f"clipped({clip_frac:.3f})"
                elif min_ref < self.min_signal:
                    valid = False
                    reason = f"low_signal({min_ref:.1f})"
                seam_map[seam["id"]] = {
                    "covered": True,
                    "valid": valid,
                    "reason": reason,
                    "bands": signed_bands[i].tolist() if valid else None,
                    "shoulder_abs": shoulder_abs[i].tolist() if valid else None,
                }

        valid_ids = [s["id"] for s in self.covered_seams if seam_map[s["id"]]["valid"]]
        valid_bands = np.array([seam_map[sid]["bands"] for sid in valid_ids], dtype=np.float64)
        return {
            "layout_hash": self.layout["hash"],
            "seams": seam_map,
            "covered_seam_ids": list(self.covered_seam_ids),
            "uncovered_seam_ids": list(self.uncovered_seam_ids),
            "valid_seam_ids": valid_ids,
            "body_rms": float(np.sqrt(np.mean(valid_bands[:, :4] ** 2))) if len(valid_bands) else None,
            "endpoint_rms": float(np.sqrt(np.mean(valid_bands[:, 4:] ** 2))) if len(valid_bands) else None,
            "all_rms": float(np.sqrt(np.mean(valid_bands**2))) if len(valid_bands) else None,
        }


def bands_to_signed_channels(
    score_result: dict[str, Any],
    layout: dict[str, Any],
    allow_horizontal_gradient: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Project per-seam 8-band signed contrasts onto actuator channels."""
    defs = channel_definitions(layout, allow_horizontal_gradient=allow_horizontal_gradient)
    errors = np.zeros(len(defs), dtype=np.float64)
    valid_mask = np.zeros(len(defs), dtype=bool)
    sqrt_w = np.sqrt(BAND_WEIGHTS)

    k = 0
    for seam in layout["seams"]:
        entry = score_result["seams"].get(seam["id"], {})
        is_valid = bool(entry.get("valid")) and entry.get("bands") is not None
        span = float(seam["span"])
        if seam["axis"] == "v" or allow_horizontal_gradient:
            if is_valid:
                row = np.asarray(entry["bands"], dtype=np.float64)
                ts = np.array(
                    [0.125, 0.375, 0.625, 0.875, 3.0 / span, 11.0 / span, 1.0 - 11.0 / span, 1.0 - 3.0 / span],
                    dtype=np.float64,
                )
                B = np.stack([1.0 - ts, ts], axis=1)
                ab = np.linalg.lstsq(B * sqrt_w[:, None], row * sqrt_w, rcond=None)[0]
                errors[k : k + 2] = ab
                valid_mask[k : k + 2] = True
            k += 2
        else:
            if is_valid:
                row = np.asarray(entry["bands"], dtype=np.float64)
                errors[k] = float(row @ BAND_WEIGHTS)
                valid_mask[k] = True
            k += 1

    return errors, valid_mask, defs


def merge_view_scores(
    view_results: list[dict[str, Any]],
    layout: dict[str, Any],
    max_view_spread: float = 0.08,
) -> dict[str, Any]:
    """Merge partial-view EyeScorer outputs across multiple camera poses."""
    if not view_results:
        raise EmpressError("Need at least one view score result to merge")

    merged_seams: dict[str, dict[str, Any]] = {}
    covered_ids: list[str] = []
    uncovered_ids: list[str] = []
    valid_ids: list[str] = []

    for seam in layout["seams"]:
        sid = seam["id"]
        entries = [vr["seams"][sid] for vr in view_results if sid in vr.get("seams", {})]
        any_covered = any(e.get("covered") for e in entries)
        valid_bands = [np.asarray(e["bands"], dtype=np.float64) for e in entries if e.get("valid") and e.get("bands") is not None]
        if not any_covered:
            uncovered_ids.append(sid)
            merged_seams[sid] = {
                "covered": False,
                "valid": False,
                "reason": "uncovered_in_all_views",
                "bands": None,
                "view_count": 0,
                "view_spread": None,
            }
        elif not valid_bands:
            covered_ids.append(sid)
            reasons = [e.get("reason") for e in entries if e.get("covered") and e.get("reason")]
            merged_seams[sid] = {
                "covered": True,
                "valid": False,
                "reason": "; ".join(reasons) or "invalid_in_all_views",
                "bands": None,
                "view_count": 0,
                "view_spread": None,
            }
        else:
            covered_ids.append(sid)
            stack = np.stack(valid_bands, axis=0)
            spread = float(np.ptp(stack, axis=0).max()) if len(valid_bands) > 1 else 0.0
            if spread > max_view_spread:
                merged_seams[sid] = {
                    "covered": True,
                    "valid": False,
                    "reason": f"cross_view_disagreement({spread:.4f})",
                    "bands": None,
                    "view_count": len(valid_bands),
                    "view_spread": spread,
                }
            else:
                valid_ids.append(sid)
                merged_seams[sid] = {
                    "covered": True,
                    "valid": True,
                    "reason": None,
                    "bands": stack.mean(axis=0).tolist(),
                    "view_count": len(valid_bands),
                    "view_spread": spread,
                }

    valid_arr = np.array([merged_seams[sid]["bands"] for sid in valid_ids], dtype=np.float64)
    return {
        "layout_hash": layout["hash"],
        "seams": merged_seams,
        "covered_seam_ids": covered_ids,
        "uncovered_seam_ids": uncovered_ids,
        "valid_seam_ids": valid_ids,
        "body_rms": float(np.sqrt(np.mean(valid_arr[:, :4] ** 2))) if len(valid_arr) else None,
        "endpoint_rms": float(np.sqrt(np.mean(valid_arr[:, 4:] ** 2))) if len(valid_arr) else None,
        "all_rms": float(np.sqrt(np.mean(valid_arr**2))) if len(valid_arr) else None,
    }


def detect_occlusion(
    rgb: np.ndarray,
    reference_rgb: np.ndarray,
    mapping: dict[str, Any],
    drop_threshold: float = 0.15,
    max_area_fraction: float = 0.05,
) -> dict[str, Any]:
    """Detect static or transient foreground occlusions inside the registered marker hull."""
    cur_lum = to_luminance(rgb)
    ref_lum = to_luminance(reference_rgb)
    if cur_lum.shape != ref_lum.shape:
        raise EmpressError("Occlusion check image shape mismatch")

    hull_cam = project_points(mapping, mapping["hull"])
    thumb_w, thumb_h = 320, 180
    sx = thumb_w / float(cur_lum.shape[1])
    sy = thumb_h / float(cur_lum.shape[0])

    cur_small = cv2.GaussianBlur(cv2.resize(cur_lum, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    ref_small = cv2.GaussianBlur(cv2.resize(ref_lum, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA), (0, 0), 1.0)

    mask = np.zeros((thumb_h, thumb_w), dtype=np.uint8)
    poly = np.round(hull_cam * np.array([[sx, sy]])).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1)
    active = (mask > 0) & (ref_small > 15.0)
    if active.sum() < 20:
        return {"occluded": False, "occluded_fraction": 0.0, "active_pixels": int(active.sum()), "brightness_ratio": None}

    scale = float(np.percentile(cur_small[active], 85) / max(np.percentile(ref_small[active], 85), 1.0))
    expected = ref_small[active] * max(scale, 0.25)
    dropped = cur_small[active] < expected * (1.0 - float(drop_threshold))
    frac = float(np.mean(dropped))
    return {
        "occluded": frac > float(max_area_fraction),
        "occluded_fraction": frac,
        "active_pixels": int(active.sum()),
        "brightness_ratio": scale,
    }


def render_eye_overlay(
    rgb: np.ndarray,
    mapping: dict[str, Any],
    layout: dict[str, Any],
    score_result: dict[str, Any],
) -> np.ndarray:
    """Render color-coded seam diagnostics (blue=dark, red=bright, gray=uncovered/invalid)."""
    vis = np.clip(rgb, 0, 255).astype(np.uint8).copy()
    if vis.ndim == 2:
        vis = np.stack([vis, vis, vis], axis=-1)

    for seam in layout["seams"]:
        entry = score_result["seams"].get(seam["id"], {})
        if seam["axis"] == "v":
            pts = [[seam["pos"], seam["start"]], [seam["pos"], seam["start"] + seam["span"]]]
        else:
            pts = [[seam["start"], seam["pos"]], [seam["start"] + seam["span"], seam["pos"]]]
        if not points_in_hull(mapping, pts):
            continue
        uv = np.round(project_points(mapping, pts)).astype(np.int32)
        if not entry.get("valid") or entry.get("bands") is None:
            color = (128, 128, 128)
        else:
            mean_c = float(np.mean(entry["bands"]))
            strength = int(min(255, abs(mean_c) * 4000.0))
            if mean_c >= 0:
                color = (255, max(0, 255 - strength), max(0, 255 - strength))  # RGB bright -> red
            else:
                color = (max(0, 255 - strength), max(0, 255 - strength), 255)  # RGB dark -> blue
        cv2.line(vis, tuple(uv[0]), tuple(uv[1]), color, 2)
    return vis

class DenseEyeScorer:
    """Measure a whole seam interior with a local brightness baseline on each side."""

    def __init__(
        self, mapping: dict[str, Any], layout: dict[str, Any], *,
        tone_curve: dict[str, list[float]] | None = None,
        width_deadband: float = 0.0025,
    ) -> None:
        if mapping.get("layout_hash") != layout["hash"]:
            raise EmpressError("Locator mapping layout_hash does not match layout.hash")
        self.image_shape = tuple(mapping["image_shape"][:2])
        self.offsets = np.arange(-7.0, 7.1, 0.5)
        self.tone_curve = tone_curve
        self.width_deadband = width_deadband
        self.grids: dict[str, np.ndarray] = {}
        h, w = self.image_shape
        for seam in layout["seams"]:
            span = seam["span"]
            if span < 20 or min(seam["neg_width"], seam["pos_width"]) < 8:
                continue
            margin = min(16, span // 4)
            along = np.arange(margin, span - margin, 2.0) + seam["start"]
            cross = self.offsets + seam["pos"] - 0.5
            x, y = np.meshgrid(cross, along)
            if seam["axis"] == "h":
                x, y = y, x
            wall = np.stack((x, y), axis=-1)
            corners = wall[np.ix_([0, -1], [0, -1])].reshape(-1, 2)
            if not points_in_hull(mapping, corners):
                continue
            uv = project_points(mapping, wall.reshape(-1, 2)).reshape(wall.shape)
            if ((uv[..., 0] >= 1) & (uv[..., 0] <= w - 2) &
                    (uv[..., 1] >= 1) & (uv[..., 1] <= h - 2)).all():
                self.grids[seam["id"]] = uv.astype(np.float32)

    def score(
        self, rgb: np.ndarray, black_rgb: np.ndarray, seam_id: str,
    ) -> dict[str, Any]:
        if seam_id not in self.grids:
            return {"valid": False, "reason": "seam_outside_registered_view"}
        if rgb.shape[:2] != self.image_shape or black_rgb.shape != rgb.shape:
            raise EmpressError("Capture shape differs from the registered view")
        u, v = (np.ascontiguousarray(axis) for axis in np.moveaxis(self.grids[seam_id], -1, 0))
        raw = cv2.remap(rgb, u, v, cv2.INTER_LINEAR)
        black = cv2.remap(black_rgb, u, v, cv2.INTER_LINEAR)
        if not np.isfinite(raw).all() or not np.isfinite(black).all():
            return {"valid": False, "reason": "nonfinite_capture"}
        if (raw >= 245.0).mean() > 0.01:
            return {"valid": False, "reason": "clipped"}
        lit, dark = to_luminance(raw), to_luminance(black)
        if self.tone_curve is not None:
            camera, linear = self.tone_curve["camera"], self.tone_curve["linear"]
            if np.any(lit > camera[-1]):
                return {"valid": False, "reason": "outside_calibrated_tone_range"}
            lit = np.interp(lit, camera, linear)
            dark = np.interp(dark, camera, linear)
        samples = np.maximum(lit - dark, 0.0)
        left = np.median(samples[:, self.offsets <= -4.5], axis=1)
        right = np.median(samples[:, self.offsets >= 4.5], axis=1)
        usable = (left >= 15.0) & (right >= 15.0)
        if usable.mean() < 0.9:
            return {"valid": False, "reason": "low_signal"}
        fraction = (self.offsets + 5.75) / 11.5
        baseline = left[:, None] * (1 - fraction) + right[:, None] * fraction
        standard = (samples[usable] - baseline[usable]) / np.maximum(baseline[usable], 1e-6)
        narrow = standard[:, np.abs(self.offsets) <= 2.5].mean(axis=1)
        wide = standard[:, np.abs(self.offsets) <= 3.5].mean(axis=1)
        score, wide_score = float(np.median(narrow)), float(np.median(wide))
        # Keep the signed center and shoulders separate so opposite errors cannot cancel.
        masks = {
            "center": np.abs(self.offsets) <= 0.5,
            "left": (self.offsets >= -3.5) & (self.offsets <= -1.0),
            "right": (self.offsets >= 1.0) & (self.offsets <= 3.5),
        }
        bands = {name: float(np.median(standard[:, mask].mean(axis=1))) for name, mask in masks.items()}
        if score * wide_score < 0 and min(abs(score), abs(wide_score)) > self.width_deadband:
            return {"valid": False, "reason": "width_disagreement", "score": score,
                    "wide_score": wide_score, "bands": bands}
        return {
            "valid": True,
            "score": score,
            "wide_score": wide_score,
            "bands": bands,
            "profile": narrow.tolist(),
        }
