"""Recover journaled seam writes without changing other manual settings."""

import copy
import tempfile
import unittest
from pathlib import Path

from empress.patches import changed_endpoint_violations, offset_seam, patches_equal
from empress.seam_trial import SeamTrial
from empress.session import EmpressError, Session, atomic_write_json

FIELDS = dict.fromkeys(("l", "ld", "r", "rd", "t", "td", "b", "bd"), 0.0)
SEAM = {"id": "1", "edges": [["r", "1", "r"], ["r", "2", "l"]]}


class SeamTrialTests(unittest.TestCase):
    def test_only_the_target_edges_change_and_interrupted_write_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = Session(Path(tmp))
            original = {"dev": {"receivers": {"r": {"seams": dict(FIELDS, b=0.30), "ldms": {
                "1": {"seams": dict(FIELDS, r=-0.023, rd=0.01)},
                "2": {"seams": dict(FIELDS, l=-0.012, ld=0.02)},
            }}}}}
            state = copy.deepcopy(original)
            atomic_write_json(session.path("expected.json"), original)
            def interrupted_write(patch):
                nonlocal state
                state = patch
                raise OSError("lost response")
            trial = SeamTrial(session, lambda: state, interrupted_write)
            candidate = offset_seam(original, SEAM, 0.02)
            fields = candidate["dev"]["receivers"]["r"]["ldms"]["1"]["seams"]
            self.assertAlmostEqual(fields["r"], -0.003)
            self.assertEqual(fields["rd"], 0.01)
            self.assertEqual(changed_endpoint_violations(candidate, original, 0.15), [])

            with self.assertRaises(OSError):
                trial.apply(candidate)
            self.assertTrue(patches_equal(state, candidate))

            def write(patch):
                nonlocal state
                state = patch
                atomic_write_json(session.path("expected.json"), state)
                return state
            recovery = SeamTrial(session, lambda: state, write)
            recovery.recover()
            self.assertTrue(patches_equal(state, original))
            self.assertFalse(session.path("pending-trial.json").exists())

            with self.assertRaises(OSError):
                trial.apply(candidate)
            state = offset_seam(candidate, SEAM, -0.05)
            with self.assertRaisesRegex(EmpressError, "does not match HELIOS"):
                recovery.recover()
