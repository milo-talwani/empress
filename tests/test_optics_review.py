"""Exercise live-like focus qualification and per-view review offline."""

from __future__ import annotations

import tempfile
import unittest

import numpy as np

from empress.optics import fit_tone_curve, vertical_gap
from empress.patches import get_seam_endpoints, patches_equal, snapshot_seams
from empress.runner import SyntheticBackend, UnattendedEyeRunner
from empress.session import EmpressError, Session, read_json
from empress.zero_crossing import SeamReading

from test_runner import make_test_wall


class OpticalReviewTests(unittest.TestCase):
    def test_focus_prefers_lower_texture_that_still_detects_a_reversible_probe(self):
        layout = make_test_wall()

        class FocusBackend(SyntheticBackend):
            measurement_focus = 2000

            def capture(self, mode, frames, view_name):
                image, meta = super().capture(mode, frames, view_name)
                if self._active_pattern_name == "gray160":
                    x = np.arange(image.shape[1])
                    if self.measurement_focus == 1920:
                        image[:] = 160  # Extremely smooth, but a seam write is invisible.
                    elif self.measurement_focus == 2000:
                        image += (3 * np.sin(x * 0.8))[None, :, None]
                return image, meta

        backend = FocusBackend(layout, cam_size=(1100, 760), noise_std=0, moire_amp=0)
        before = snapshot_seams(backend.get_helios_state())
        sid = layout["seams"][1]["id"]
        config = {
            "camera": {"auto_defocus": True, "defocus_offsets": [0, -40, -80]},
            "control": {"settle_seconds": 0, "capture_frames": 2, "check_geometry": False},
        }
        stages = []
        def review(event):
            stages.append(event["stage"])
            if event["stage"] == "focus":
                self.assertTrue(patches_equal(snapshot_seams(backend.get_helios_state()), before))
                return "accept"
            return "skip"

        with tempfile.TemporaryDirectory() as tmp:
            runner = UnattendedEyeRunner(Session(tmp), config, layout, backend, only_seam_ids={sid}, review=review)
            runner.run()
            report = read_json(runner.session.path("maps", "main-focus.json"))
            self.assertEqual(report["selected"], 1960)
            self.assertFalse(any(option["valid"] for option in report["options"] if option["focus"] == 1920))
            self.assertEqual(stages.count("focus"), 1)
            self.assertTrue(patches_equal(snapshot_seams(backend.get_helios_state()), before))

    def test_review_shows_restored_wall_then_applies_one_verified_proposal(self):
        layout = make_test_wall()
        seam = layout["seams"][1]
        backend = SyntheticBackend(layout, cam_size=(1100, 760), noise_std=0)
        config = {"camera": {}, "control": {"capture_frames": 2, "settle_seconds": 0}}
        events = []

        def position():
            return get_seam_endpoints(snapshot_seams(backend.get_helios_state()), seam)[0][0]

        class Runner(UnattendedEyeRunner):
            def _reading(self, view, scorer, sid, label):
                return SeamReading(position() - 0.02, 0.0001)

        def review(event):
            events.append(event["stage"])
            if events == ["seams"]:
                self.assertAlmostEqual(position(), 0)
                return f"show {seam['id']}"
            if event["stage"] == "preview":
                expected = 0 if event["setting"] == "current" else 0.02
                self.assertAlmostEqual(position(), expected, places=3)
            return "accept"

        with tempfile.TemporaryDirectory() as tmp:
            run = Runner(Session(tmp), config, layout, backend, only_seam_ids={seam["id"]}, review=review)
            report = run.run()
            self.assertEqual(events, ["seams", "preview", "preview", "seams"])
            self.assertEqual(report["results"][seam["id"]]["status"], "improved")
            self.assertAlmostEqual(position(), 0.02, places=3)

    def test_tone_curve_and_vertical_gap_require_usable_samples(self):
        curve = fit_tone_curve([(0, 20), (128, 108), (240, 225)], gamma=2)
        self.assertEqual(curve["camera"], [20.0, 108.0, 225.0])
        self.assertAlmostEqual(curve["linear"][1], 128**2 / 255)
        with self.assertRaises(EmpressError):
            fit_tone_curve([(0, 10), (128, 110), (240, 110)], gamma=2)
        image = np.zeros((360, 500), np.float32)
        mapping = {"kind": "homography", "homography": [[8, 0, 0], [0, 8, 0], [0, 0, 1]],
                   "width": 62, "height": 45, "hull": [[0, 0], [62, 0], [62, 44], [0, 44]]}
        x = np.arange(500)
        for offset in (-2.5, -1.5, -0.375, 0.375, 1.5, 2.5):
            image += (200 * np.exp(-((x - 8 * (29.5 + offset)) ** 2) / 2))[None, :]
        seam = {"axis": "v", "pos": 30, "start": 2, "span": 42}
        self.assertLess(vertical_gap(image, mapping, seam), -0.15)
        self.assertIsNone(vertical_gap(np.zeros_like(image), mapping, seam))
