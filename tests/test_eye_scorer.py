"""Tests for simulated-eye signed contrast extraction, black subtraction, moire immunity, and occlusion detection."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from empress.eye_scorer import DenseEyeScorer, EyeScorer, bands_to_signed_channels, detect_occlusion
from empress.layout import normalize_layout
from empress.patterns import generate_locator_pattern
from empress.registration import register_locator


def build_layout_4x2() -> dict:
    mods = []
    for r in range(2):
        for c in range(4):
            mods.append(
                {
                    "receiver": f"r{c // 2}_{r}",
                    "id": str((c % 2) + 1),
                    "x": c * 96,
                    "y": r * 192,
                    "width": 96,
                    "height": 192,
                }
            )
    return normalize_layout({"width": 384, "height": 384, "modules": mods, "ordering_verified": True})


class EyeScorerTests(unittest.TestCase):
    def test_black_subtraction_moire_cancellation_and_partial_coverage(self) -> None:
        layout = build_layout_4x2()
        loc_img, loc_meta = generate_locator_pattern(layout, cell_px=3, step=40, level=160)

        # Partial view covering left/center seams (x in [0, 310], excluding far-right x=288 seam controls/end)
        cam_w, cam_h = 1280, 900
        src = np.array([[0.0, 0.0], [310.0, 0.0], [310.0, 384.0], [0.0, 384.0]], dtype=np.float32)
        dst = np.array([[40.0, 40.0], [1230.0, 55.0], [1215.0, 855.0], [50.0, 845.0]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)

        black = np.full((cam_h, cam_w, 3), 28.0, dtype=np.float32)
        loc_cam = cv2.warpPerspective(np.asarray(loc_img, dtype=np.float32), H, (cam_w, cam_h)) + black
        mapping = register_locator(loc_cam, loc_meta, black_rgb=black)

        # Build wall uniform gray160 with known seam defects + strong moire wave
        w, h = layout["width"], layout["height"]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wall = np.full((h, w, 3), 160.0, dtype=np.float32)

        # Seam 0: vertical at x=96, y=0..192 -> dark top (-0.04) ramping to bright bottom (+0.04)
        # Seam 4: vertical at x=192, y=0..192 -> uniform dark (-0.03)
        # Seam 6: horizontal at y=192, x=0..96 -> uniform bright (+0.03)
        for seam in layout["seams"]:
            span = float(seam["span"])
            if seam["axis"] == "v":
                along = yy - seam["start"]
                off = xx - seam["pos"] + 0.5
            else:
                along = xx - seam["start"]
                off = yy - seam["pos"] + 0.5
            t = np.clip(along / span, 0.0, 1.0)
            amp = 0.0
            if seam["pos"] == 96 and seam["start"] == 0 and seam["axis"] == "v":
                amp = -0.04 * (1.0 - t) + 0.04 * t
            elif seam["pos"] == 192 and seam["start"] == 0 and seam["axis"] == "v":
                amp = -0.03
            elif seam["axis"] == "h" and seam["start"] == 0:
                amp = 0.03
            prof = np.exp(-(off**2) / 4.5) * ((along >= 0) & (along < span))
            wall *= (1.0 + amp * prof)[:, :, None]

        # Strong low/mid-frequency moire/vignetting field across wall
        wall *= (1.0 + 0.06 * np.sin(xx * 0.07 + yy * 0.04))[:, :, None]

        cam_gray = cv2.warpPerspective(wall, H, (cam_w, cam_h)) + black
        scorer = EyeScorer(mapping, layout)

        # Far-right seams at x=288 (beyond src x=310) must be uncovered rather than failing
        self.assertTrue(len(scorer.uncovered_seam_ids) >= 2)
        self.assertIn("0", scorer.covered_seam_ids)

        res = scorer.score(cam_gray, black_rgb=black)
        err, valid, defs = bands_to_signed_channels(res, layout)

        # Seam at x=96, y=0..192: start negative, end positive
        s_v0 = next(s["id"] for s in layout["seams"] if s["axis"] == "v" and s["pos"] == 96 and s["start"] == 0)
        ch_s0 = [d["channel"] for d in defs if d["seam_id"] == s_v0]
        self.assertTrue(all(valid[c] for c in ch_s0))
        self.assertLess(err[ch_s0[0]], -0.015)
        self.assertGreater(err[ch_s0[1]], 0.015)

        # Seam at x=192, y=0..192: both negative
        s_192 = next(s["id"] for s in layout["seams"] if s["axis"] == "v" and s["pos"] == 192 and s["start"] == 0)
        ch_192 = [d["channel"] for d in defs if d["seam_id"] == s_192]
        self.assertLess(err[ch_192[0]], -0.012)
        self.assertLess(err[ch_192[1]], -0.012)

        # Horizontal seam at x=0..96, y=192: positive
        s_h0 = next(s["id"] for s in layout["seams"] if s["axis"] == "h" and s["start"] == 0)
        ch_h0 = next(d["channel"] for d in defs if d["seam_id"] == s_h0)
        self.assertGreater(err[ch_h0], 0.012)

        # Unobstructed frame passes occlusion guard; adding a dark occluder inside hull triggers it
        self.assertFalse(detect_occlusion(cam_gray, cam_gray, mapping)["occluded"])
        occluded = cam_gray.copy()
        cv2.rectangle(occluded, (400, 200), (800, 650), (20.0, 20.0, 20.0), -1)
        occ_res = detect_occlusion(occluded, cam_gray, mapping)
        self.assertTrue(occ_res["occluded"])
        self.assertGreater(occ_res["occluded_fraction"], 0.15)

        # Clipped region invalidates only affected seam(s), not whole image
        clipped = cam_gray.copy()
        clipped[80:280, 320:480] = 255.0
        clip_res = scorer.score(clipped, black_rgb=black)
        self.assertGreater(len(clip_res["valid_seam_ids"]), 0)
        self.assertLess(len(clip_res["valid_seam_ids"]), len(clip_res["covered_seam_ids"]))


    def test_dense_scorer_uses_interior_and_sides_with_different_brightness(self):
        layout = build_layout_4x2()
        width, height = layout["width"], layout["height"]
        mapping = {
            "layout_hash": layout["hash"], "image_shape": [height, width],
            "width": width, "height": height, "kind": "homography",
            "homography": np.eye(3).tolist(), "hull": [[0, 0], [383, 0], [383, 383], [0, 383]],
        }
        seam = next(item for item in layout["seams"] if item["axis"] == "v" and item["pos"] == 96)
        image = np.full((height, width), 120.0, np.float32)
        image[:, 96:] = 140.0
        black = np.zeros_like(image)
        dense = DenseEyeScorer(mapping, layout)
        start, end = seam["start"], seam["start"] + seam["span"]
        image[start:start + 12, 94:98] = 220
        reference = dense.score(image, black, seam["id"])
        self.assertTrue(reference["valid"])
        self.assertLess(abs(reference["score"]), 0.01)
        image[start + 16:end - 16, 94:98] -= 8
        trial = dense.score(image, black, seam["id"])
        self.assertTrue(trial["valid"])
        self.assertLess(trial["score"], reference["score"] - 0.02)


    def test_two_widths_reject_a_bright_core_with_dark_shoulders(self):
        layout = build_layout_4x2()
        width, height = layout["width"], layout["height"]
        mapping = {
            "layout_hash": layout["hash"], "image_shape": [height, width],
            "width": width, "height": height, "kind": "homography",
            "homography": np.eye(3).tolist(), "hull": [[0, 0], [383, 0], [383, 383], [0, 383]],
        }
        seam = next(s for s in layout["seams"] if s["axis"] == "v" and s["pos"] == 96)
        image = np.full((height, width), 120.0, np.float32)
        image[:, 93:99] += 5
        image[:, [92, 99]] -= 60
        result = DenseEyeScorer(mapping, layout).score(image, np.zeros_like(image), seam["id"])
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "width_disagreement")


    def test_dark_center_and_bright_shoulders_are_reported_even_if_the_mean_is_flat(self):
        layout = build_layout_4x2()
        mapping = {
            "layout_hash": layout["hash"], "image_shape": [384, 384],
            "width": 384, "height": 384, "kind": "homography",
            "homography": np.eye(3).tolist(), "hull": [[0, 0], [383, 0], [383, 383], [0, 383]],
        }
        seam = next(s for s in layout["seams"] if s["axis"] == "v" and s["pos"] == 96)
        image = np.full((384, 384), 120.0, np.float32)
        image[:, [95, 96]] -= 10
        image[:, [94, 97]] += 10
        result = DenseEyeScorer(mapping, layout).score(image, np.zeros_like(image), seam["id"])
        self.assertTrue(result["valid"])
        self.assertAlmostEqual(result["score"], 0.0)
        self.assertLess(result["bands"]["center"], -0.05)
        self.assertGreater(result["bands"]["left"], 0.01)
        self.assertGreater(result["bands"]["right"], 0.01)


if __name__ == "__main__":
    unittest.main()
