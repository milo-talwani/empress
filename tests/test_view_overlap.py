"""Test overlap decisions using paired comparisons from distinct views."""

import tempfile
import unittest

from empress.patches import get_seam_endpoints, snapshot_seams
from empress.runner import SyntheticBackend
from empress.session import Session
from empress.zero_crossing import SeamReading

from test_runner import make_test_wall, make_two_overlapping_views

from empress.runner import UnattendedEyeRunner


class ViewOverlapTests(unittest.TestCase):
    def test_compares_views_and_respects_primary_on_disagreement(self):
        decide = UnattendedEyeRunner._overlap_decision
        self.assertEqual(decide({"A": "candidate", "B": "candidate"}, "B", None), "candidate")
        self.assertEqual(decide({"A": "tie", "B": "tie"}, "B", None), "current")
        self.assertEqual(decide({"A": "unusable", "B": "candidate"}, "B", None), "deferred")
        self.assertEqual(decide({"A": "current", "B": "candidate"}, "B", None), "disputed")
        self.assertEqual(decide({"A": "current", "B": "candidate"}, "B", "A"), "current")
        self.assertEqual(decide({"A": "current", "B": "candidate", "C": "candidate"}, "B", "C"), "candidate")


    def test_revisits_the_first_pose_and_preserves_its_setting_when_views_disagree(self):
        layout = make_test_wall()
        seam = next(s for s in layout["seams"] if s["axis"] == "v" and s["pos"] == 192)
        sid = seam["id"]
        config = {
            "camera": {},
            "control": {"settle_seconds": 0.0, "min_score_improvement": 0.0005},
            "views": [{"name": "left", "ptz": None}, {"name": "right", "ptz": None}],
        }
        backend = SyntheticBackend(layout, cam_size=(1280, 800), view_homographies=make_two_overlapping_views())

        class Runner(UnattendedEyeRunner):
            def _reading(self, view, scorer, seam_id, label):
                if seam_id not in scorer.grids:
                    return None
                setting = get_seam_endpoints(snapshot_seams(backend.get_helios_state()), seam)[0][0]
                best = -0.02 if view == "left" else -0.06
                return SeamReading(setting - best, 0.0001)

        with tempfile.TemporaryDirectory() as root:
            runner = Runner(Session(root), config, layout, backend, only_seam_ids={sid})
            report = runner.run()
            decision = report["overlaps"]["right"][sid]
            self.assertEqual(decision["comparisons"]["left"]["decision"], "current")
            self.assertEqual(decision["comparisons"]["right"]["decision"], "candidate")
            self.assertEqual(decision["status"], "disputed")
            self.assertAlmostEqual(
                get_seam_endpoints(snapshot_seams(backend.get_helios_state()), seam)[0][0], -0.02, places=3,
            )
            self.assertGreaterEqual(len(list(runner.session.path("maps", "visits").glob("*.json"))), 3)
