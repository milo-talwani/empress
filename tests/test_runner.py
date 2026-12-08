"""Offline tests for dry-run, sequential seam correction, occlusion retakes, and resume."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from empress.layout import normalize_layout
from empress.patches import patches_equal, snapshot_seams
from empress.runner import SyntheticBackend, UnattendedEyeRunner
from empress.session import Session, read_json


def make_test_wall() -> dict:
    """4x2 modules (384x384): 6 vertical seams and 4 horizontal seams (10 seams, 16 channels)."""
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


def make_two_overlapping_views(cam_w: int = 1280, cam_h: int = 800) -> dict[str, np.ndarray]:
    """Two partial views covering left+center and center+right of the 384x384 wall."""
    left_src = np.array([[0.0, 0.0], [250.0, 0.0], [250.0, 384.0], [0.0, 384.0]], dtype=np.float32)
    right_src = np.array([[134.0, 0.0], [384.0, 0.0], [384.0, 384.0], [134.0, 384.0]], dtype=np.float32)
    dst = np.array([[60.0, 40.0], [1220.0, 48.0], [1205.0, 760.0], [45.0, 750.0]], dtype=np.float32)
    return {
        "left": cv2.getPerspectiveTransform(left_src, dst),
        "right": cv2.getPerspectiveTransform(right_src, dst),
    }


class UnattendedRunnerTests(unittest.TestCase):
    def test_dry_run_then_unattended_multi_view_convergence_with_occlusion_and_resume(self) -> None:
        layout = make_test_wall()
        views_H = make_two_overlapping_views()
        config = {
            "helios": {"ws": "ws://127.0.0.1/unused", "http": "http://127.0.0.1", "node": "node"},
            "camera": {"device_name": "4K UVC Camera", "width": 1280, "height": 800, "fps": 30, "motion_max_fraction": 0.005},
            "canvas": {"mode": "remote", "remote_url": "http://127.0.0.1:8770", "token_env": "EMPRESS_CANVAS_TOKEN"},
            "control": {
                "endpoint_bound": 0.15,
                "residual_bound": 0.15,
                "allow_horizontal_gradient": False,
                "initial_power": 0.04,
                "min_power": 0.0025,
                "probe_amp": 0.04,
                "passes": 12,
                "repeats": 2,
                "capture_frames": 30,
                "settle_seconds": 0.0,
                "occlusion_drop_threshold": 0.15,
                "occlusion_max_area_fraction": 0.05,
            },
            "views": [{"name": "left", "ptz": None}, {"name": "right", "ptz": None}],
        }

        backend = SyntheticBackend(
            layout,
            cam_size=(1280, 800),
            view_homographies=views_H,
            seed=11,
            black_offset=26.0,
            moire_amp=0.04,
            gain_scale=0.30,
            noise_std=0.6,
            inject_occlusion_once=True,
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 1. Supervised dry-run: zero writes, produces dry-run-report.json & overlays
            dry_session = Session(tmp_path / "dry")
            dry_runner = UnattendedEyeRunner(dry_session, config, layout, backend, live=False, dry_run=True)
            dry_report = dry_runner.run()
            self.assertEqual(dry_report["live_writes"], 0)
            self.assertEqual(len(dry_report["covered_seams"]), len(layout["seams"]))
            self.assertTrue((dry_session.path("dry-run-report.json")).exists())
            self.assertTrue((dry_session.path("maps", "left-overlay.png")).exists())
            self.assertTrue((dry_session.path("captures", "dry-run-right-eye.png")).exists())

            # 2. Tune each seam with a bounded number of trials, then resume the finished run.
            run_backend = SyntheticBackend(
                layout,
                cam_size=(1280, 800),
                view_homographies=views_H,
                seed=11,
                black_offset=26.0,
                moire_amp=0.04,
                gain_scale=0.30,
                noise_std=0.6,
                inject_occlusion_once=True,
            )
            run_session = Session(tmp_path / "run")
            runner = UnattendedEyeRunner(run_session, config, layout, run_backend, live=False, dry_run=False)
            part1 = runner.run(passes=6, resume=False)
            self.assertEqual(len(part1["covered_seams"]), len(layout["seams"]))
            self.assertTrue(any(result["status"] == "improved" for result in part1["results"].values()))
            for result in part1["results"].values():
                if result["status"] == "improved":
                    self.assertLess(abs(result["score"]), abs(result["initial_score"]))

            tuned = snapshot_seams(run_backend.get_helios_state())
            part2 = runner.run(passes=12, resume=True)
            self.assertEqual(part2["results"], part1["results"])
            self.assertTrue(patches_equal(tuned, snapshot_seams(run_backend.get_helios_state())))

            # Confirm occlusion event was caught and retaken automatically
            events = [json.loads(line) for line in run_session.path("events.jsonl").read_text().splitlines()]
            self.assertTrue(any(ev["kind"] == "occlusion_retake" for ev in events))

            # Confirm baseline restore returns all seams to zero
            baseline = read_json(run_session.path("baseline.json"))
            restored = run_backend.apply_patch(run_session, layout, baseline, 0.15, live=False, settle_seconds=0.0)
            self.assertTrue(patches_equal(restored, snapshot_seams(run_backend.get_helios_state())))
            self.assertTrue(patches_equal(restored, baseline))


if __name__ == "__main__":
    unittest.main()
