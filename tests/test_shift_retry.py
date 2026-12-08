"""Verify shifted-view recovery and precision gates in the existing offline suite."""

from contextlib import contextmanager
import tempfile
import unittest

import numpy as np

from empress.patches import get_seam_endpoints, snapshot_seams
from empress.runner import SyntheticBackend, UnattendedEyeRunner
from empress.session import Session
from empress.zero_crossing import SeamReading
from test_runner import make_test_wall


class ShiftRetryTests(unittest.TestCase):
    def test_noisy_near_zero_does_not_verify_as_acceptable(self):
        self.assertFalse(SeamReading(0.0, 0.002).verifies(0, 0.001, 0.0005))
        self.assertFalse(SeamReading(0.0009, 0.0003).verifies(0, 0.001, 0.0005))
        self.assertFalse(SeamReading(0.0002, 0.0001, 0.0002, 0.0007).verifies(0, 0.001, 0.0005))
        self.assertTrue(SeamReading(0.0007, 0.0001).verifies(0, 0.001, 0.0005))

    def test_shifted_candidate_requires_confirmation_from_home_in_both_modes(self):
        layout = make_test_wall()
        seam = layout["seams"][1]
        sid = seam["id"]
        config = {"camera": {}, "control": {"capture_frames": 2, "settle_seconds": 0}}

        class Backend(SyntheticBackend):
            moved = False
            shifts = 0

            @contextmanager
            def nearby_camera_pose(self):
                before = self.view_homographies["main"]
                self.view_homographies["main"] = np.array([[1, 0, 5], [0, 1, 0], [0, 0, 1]]) @ before
                self.moved = True
                self.shifts += 1
                try:
                    yield True
                finally:
                    self.view_homographies["main"] = before
                    self.moved = False

        cases = [(False, "better"), (True, "better"), (False, "unreadable"),
                 (False, "tied"), (True, "tied"), (False, "worse"), (False, "noisy_tie")]
        for reviewed, home in cases:
            keep = home in {"better", "tied"}
            with self.subTest(review=reviewed, home=home), tempfile.TemporaryDirectory() as tmp:
                backend = Backend(layout, cam_size=(1100, 760), noise_std=0)
                def position():
                    return get_seam_endpoints(snapshot_seams(backend.get_helios_state()), seam)[0][0]

                class Runner(UnattendedEyeRunner):
                    def _reading(self, view, scorer, seam_id, label):
                        if backend.moved:
                            return SeamReading(position() - 0.02, 0.0001)
                        if backend.shifts == 0 or (home == "unreadable" and "-return-check" in label):
                            return None
                        if home in {"tied", "noisy_tie"}:
                            return SeamReading(0.002, 0.002 if home == "noisy_tie" else 0.0001)
                        if home == "worse":
                            return SeamReading(0.002 + position(), 0.0001)
                        return SeamReading(position() - 0.02, 0.0001)

                def review(event):
                    self.assertFalse(backend.moved)
                    self.assertAlmostEqual(position(), 0)
                    return "accept"

                run = Runner(Session(tmp), config, layout, backend, only_seam_ids={sid},
                             review=review if reviewed else None)
                report = run.run()
                self.assertEqual(backend.shifts, 1)
                self.assertFalse(backend.moved)
                self.assertAlmostEqual(position(), 0.02 if keep else 0, places=3)
                self.assertEqual(report["results"][sid].get("verified", False), home == "better")
                if home == "tied":
                    retry = report["results"][sid]["camera_retry"]
                    self.assertEqual(retry["return_comparison"]["decision"], "tie")
                    self.assertEqual(retry["status"], "accepted_candidate")
