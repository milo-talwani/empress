"""Offline tests for dry-run, sequential seam correction, occlusion retakes, and resume."""

from __future__ import annotations

import json
import tempfile
from unittest.mock import patch
import unittest
from pathlib import Path

import cv2
import numpy as np

from empress.layout import normalize_layout
from empress.patches import get_seam_endpoints, offset_seam, patches_equal, snapshot_seams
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


    def test_final_audit_rechecks_the_wall_and_retries_a_confirmed_regression_once(self):
        layout = make_test_wall()
        seam, neighbor = layout["seams"][:2]
        sid, other_id = seam["id"], neighbor["id"]
        backend = SyntheticBackend(layout, cam_size=(1100, 760))
        attempts = []
        audits = []

        def position(item):
            return get_seam_endpoints(snapshot_seams(backend.get_helios_state()), item)[0][0]

        class Runner(UnattendedEyeRunner):
            def _tune_with_retry(self, view, scorer, item, limit, label, locator, pattern, *, apply):
                attempts.append(item["id"])
                current = snapshot_seams(backend.get_helios_state())
                candidate = offset_seam(current, item, 0.01)
                if apply:
                    self._write(candidate)
                return {"status": "improved", "verified": True, "score": 0.0}, candidate, scorer

            def _compare_in_view(self, name, scorer, sid, candidate, label, **kwargs):
                return {"decision": "candidate", "repeatable": True}

            def _audit_view(self, view, locator, pattern):
                audits.append((position(seam), position(neighbor)))
                regressed = position(seam) < 0.015
                return {"seams": {sid: {"status": "outside_tolerance" if regressed else "verified", "score": 0.02},
                                  other_id: {"status": "verified", "score": 0.0}}}

        with tempfile.TemporaryDirectory() as tmp:
            runner = Runner(Session(tmp), {"camera": {}, "control": {"capture_frames": 2}}, layout, backend,
                            only_seam_ids={sid, other_id})
            report = runner.run()
            self.assertEqual(audits, [(0.01, 0.01), (0.02, 0.01)])
            self.assertEqual(attempts.count(sid), 2)
            self.assertEqual(attempts.count(other_id), 1)
            self.assertEqual(report["regressions_at_final_check"], {sid: ["main"]})
            self.assertEqual(report["solved_seams"], sorted([sid, other_id]))
            self.assertEqual(report["final_cleanup"][sid]["status"], "improved")
            self.assertTrue(runner.session.path("final-audit-after-cleanup.json").is_file())
            runner.run(resume=True)
            self.assertEqual(attempts.count(sid), 2)

    def test_read_only_audit_does_not_run_focus_probe_or_write(self):
        layout = make_test_wall()
        backend = SyntheticBackend(layout, cam_size=(1100, 760))
        with tempfile.TemporaryDirectory() as tmp:
            runner = UnattendedEyeRunner(Session(tmp), {"camera": {"auto_defocus": True}, "control": {}}, layout,
                                        backend)
            with patch.object(runner, "_select_focus", side_effect=AssertionError("focus probe writes to HELIOS")),                     patch.object(backend, "apply_patch", side_effect=AssertionError("audit writes to HELIOS")):
                result = runner._audit_view({"name": "main"}, {}, "gray160")
            self.assertIn("No verified focus", result["error"])


    def test_final_audit_flags_repeatable_bands_even_with_a_flat_average(self):
        layout = make_test_wall()
        backend = SyntheticBackend(layout)
        sid = layout["seams"][0]["id"]
        frames = np.zeros((4, 4, 3), dtype=np.float32)

        class Scorer:
            grids = {sid: None}
            def score(self, rgb, black, seam):
                return {"valid": True, "score": 0.0, "wide_score": 0.0,
                        "bands": {"center": -0.03, "left": 0.02, "right": 0.02}}

        with tempfile.TemporaryDirectory() as tmp:
            runner = UnattendedEyeRunner(Session(tmp), {"camera": {}, "control": {}}, layout, backend)
            runner.view_maps["main"] = {"registration_id": "test"}
            runner.view_blacks["main"] = frames
            with patch.object(runner, "_configure_view", return_value=Scorer()),                     patch.object(runner, "_capture_clean", return_value=frames):
                audit = runner._audit_view({"name": "main"}, {}, "gray160")
            self.assertEqual(audit["seams"][sid]["status"], "band_detected")
            self.assertEqual(audit["seams"][sid]["bands"]["left"], 0.02)


if __name__ == "__main__":
    unittest.main()
