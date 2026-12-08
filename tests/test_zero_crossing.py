"""Tests for signed zero-crossing controller, bounds, repeat guards, and response calibration."""

from __future__ import annotations

import unittest

from empress.zero_crossing import SeamReading, tune_seam

import numpy as np

from empress.zero_crossing import ZeroCrossingController, compute_response_calibration


class ZeroCrossingTests(unittest.TestCase):
    def test_sign_crossing_same_side_and_repeat_uncertainty(self) -> None:
        # 2 channels: ch0 positive response_sign (+1), ch1 negative response_sign (-1)
        ctrl = ZeroCrossingController.start(
            initial_error=[0.05, -0.05],
            initial_power=0.04,
            response_sign=[1.0, -1.0],
            total_bound=0.15,
            residual_bound=0.15,
            min_power=0.0025,
        )
        self.assertEqual(ctrl.direction.tolist(), [-1.0, -1.0])

        cur = np.array([0.0, 0.0])
        nxt, lim = ctrl.propose(cur)
        self.assertEqual(nxt.tolist(), [-0.04, -0.04])
        self.assertFalse(lim.any())

        # Same side error (even if larger magnitude) must NOT reverse or halve power
        crossed, eff = ctrl.observe([0.06, -0.07], repeats=[[0.05, -0.06], [0.07, -0.08]])
        self.assertEqual(crossed.tolist(), [False, False])
        self.assertEqual(eff.tolist(), [True, True])
        self.assertEqual(ctrl.power.tolist(), [0.04, 0.04])

        # Apparent crossing where repeats disagree on ch0 must hold ch0 uncertain (no halving!)
        crossed, eff = ctrl.observe([-0.01, 0.02], repeats=[[-0.02, 0.02], [0.005, 0.02]])
        self.assertEqual(eff.tolist(), [False, True])
        self.assertEqual(crossed.tolist(), [False, True])
        self.assertEqual(ctrl.power.tolist(), [0.04, 0.02])
        self.assertEqual(ctrl.direction.tolist(), [-1.0, 1.0])

        # Confirmed crossing on ch0 reverses and halves
        crossed, eff = ctrl.observe([-0.02, 0.01], repeats=[[-0.02, 0.01], [-0.015, 0.01]])
        self.assertEqual(crossed.tolist(), [True, False])
        self.assertEqual(ctrl.power.tolist(), [0.02, 0.02])
        self.assertEqual(ctrl.direction.tolist(), [1.0, 1.0])

    def test_anchor_and_residual_bounds_plus_serialization(self) -> None:
        ctrl = ZeroCrossingController.start(
            initial_error=[-0.10, 0.10],
            initial_power=0.08,
            response_sign=[1.0, 1.0],
            anchor=[0.05, -0.08],
            total_bound=0.15,
            residual_bound=0.06,
        )
        # ch0: anchor=0.05 -> max is min(0.15, 0.05+0.06)=0.11; ch1: anchor=-0.08 -> min is max(-0.15, -0.08-0.06)=-0.14
        nxt, limited = ctrl.propose([0.05, -0.08])
        self.assertEqual(nxt.tolist(), [0.11, -0.14])
        self.assertEqual(limited.tolist(), [True, True])

        reloaded = ZeroCrossingController.from_dict(ctrl.to_dict())
        self.assertEqual(reloaded.to_dict(), ctrl.to_dict())

    def test_response_calibration(self) -> None:
        defs = [
            {"channel": 0, "seam_index": 0, "seam_id": "0", "axis": "v", "end": 0},
            {"channel": 1, "seam_index": 0, "seam_id": "0", "axis": "v", "end": 1},
            {"channel": 2, "seam_index": 1, "seam_id": "1", "axis": "h", "end": None},
        ]
        # True optical gain: +0.30 on all channels, zero cross-leak
        cal = compute_response_calibration(
            constant_pos=[0.012, 0.012, 0.012],
            constant_neg=[-0.012, -0.012, -0.012],
            diff_pos=[0.012, -0.012, 0.012],
            diff_neg=[-0.012, 0.012, -0.012],
            probe_amp=0.04,
            channel_defs=defs,
        )
        self.assertTrue(all(cal["valid"]))
        self.assertEqual(cal["response_sign"], [1.0, 1.0, 1.0])
        np.testing.assert_allclose(cal["own_gain"], [0.3, 0.3, 0.3], atol=1e-6)


    def test_seam_search_tests_both_directions_and_keeps_best_verified_trial(self) -> None:
        tried = []
        def measure(offset):
            tried.append(offset)
            if offset is None:
                return SeamReading(0.05, 0.001)
            if offset > 0:
                return None
            return SeamReading(0.023 + offset * 0.5, 0.0001)

        offset, improved = tune_seam(
            SeamReading(0.023, 0.0001), measure, low=-0.15, high=0.15,
            probe=0.04, resolution=0.001, trial_limit=12,
            target=0.0, noise_floor=0.0003, test_zero=True,
        )
        self.assertEqual(tried[:3], [-0.04, 0.04, None])
        self.assertTrue(improved)
        self.assertAlmostEqual(offset, -0.046, delta=0.001)

    def test_zero_candidate_has_to_improve_current_setting(self) -> None:
        for zero_score, expected in ((0.0098, 0.0), (0.001, None)):
            with self.subTest(zero_score=zero_score):
                offset, improved = tune_seam(
                    SeamReading(0.01, 0.0001),
                    lambda offset: SeamReading(zero_score, 0.0001) if offset is None else None,
                    low=-0.15, high=0.15, probe=0.04, resolution=0.001, trial_limit=5,
                    target=0.0, noise_floor=0.001, test_zero=True,
                )
                self.assertEqual(offset, expected)
                self.assertEqual(improved, expected is None)


if __name__ == "__main__":
    unittest.main()
