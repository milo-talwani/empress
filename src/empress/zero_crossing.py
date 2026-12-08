"""Signed zero-crossing controller with pluggable geometric anchor and response calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .session import EmpressError


@dataclass
class ZeroCrossingController:
    """Per-channel signed zero-crossing search with bounded residual around an optional anchor.

    Advance from the current applied position. Only a confirmed signed-zero crossing
    reverses direction and halves step power. Same-side readings preserve direction and power.
    Uncertain or invalid readings leave controller state unchanged.
    """

    previous_error: np.ndarray
    direction: np.ndarray
    power: np.ndarray
    crossings: np.ndarray
    anchor: np.ndarray
    total_bound: float = 0.15
    residual_bound: float = 0.15
    min_power: float = 0.0025

    @classmethod
    def start(
        cls,
        initial_error: np.ndarray | list[float],
        initial_power: np.ndarray | list[float] | float,
        response_sign: np.ndarray | list[float] | float,
        anchor: np.ndarray | list[float] | None = None,
        total_bound: float = 0.15,
        residual_bound: float = 0.15,
        min_power: float = 0.0025,
        valid: np.ndarray | list[bool] | bool = True,
    ) -> "ZeroCrossingController":
        err = np.asarray(initial_error, dtype=np.float64).copy()
        pwr = np.broadcast_to(np.asarray(initial_power, dtype=np.float64), err.shape).copy()
        rsign = np.broadcast_to(np.asarray(response_sign, dtype=np.float64), err.shape).copy()
        anc = (
            np.zeros_like(err)
            if anchor is None
            else np.asarray(anchor, dtype=np.float64).copy()
        )
        valid_mask = np.broadcast_to(np.asarray(valid, dtype=bool), err.shape).copy()

        if err.ndim != 1 or anc.shape != err.shape:
            raise EmpressError("Controller arrays must be 1D with matching length")
        if not np.isfinite(err[valid_mask]).all() or not np.isfinite(pwr).all() or not np.isfinite(anc).all():
            raise EmpressError("Controller inputs must be finite")
        if np.any(pwr <= 0):
            raise EmpressError("Initial step power must be strictly positive")
        if not np.isin(rsign[valid_mask], [-1.0, 1.0]).all():
            raise EmpressError("Verified response_sign (+1 or -1) required for all valid channels")

        direction = np.zeros_like(err)
        direction[valid_mask] = -np.sign(err[valid_mask]) * rsign[valid_mask]
        return cls(
            previous_error=err,
            direction=direction,
            power=pwr,
            crossings=np.zeros(err.shape, dtype=int),
            anchor=anc,
            total_bound=float(total_bound),
            residual_bound=float(residual_bound),
            min_power=float(min_power),
        )

    def propose(self, current: np.ndarray | list[float], active_mask: np.ndarray | list[bool] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compute bounded next positions from current applied values."""
        cur = np.asarray(current, dtype=np.float64)
        if cur.shape != self.previous_error.shape or not np.isfinite(cur).all():
            raise EmpressError("Current applied position vector shape/value invalid")
        active = np.ones(cur.shape, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)

        raw = cur.copy()
        raw[active] = cur[active] + self.direction[active] * self.power[active]

        lo = np.maximum(-self.total_bound, self.anchor - self.residual_bound)
        hi = np.minimum(self.total_bound, self.anchor + self.residual_bound)
        clamped = np.round(np.clip(raw, lo, hi), 4)
        limited = np.abs(clamped - np.round(raw, 4)) > 5e-5
        return clamped, limited

    def observe(
        self,
        signed_error: np.ndarray | list[float],
        valid: np.ndarray | list[bool] | bool = True,
        repeats: np.ndarray | list[list[float]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update direction and power from observed signed errors.

        If `repeats` (shape 2 x C) is given, any apparent crossing where the two independent
        repeats disagree on sign is held as uncertain rather than halving step power on noise.
        Returns (crossed_mask, effective_valid_mask).
        """
        err = np.asarray(signed_error, dtype=np.float64)
        eff_valid = np.broadcast_to(np.asarray(valid, dtype=bool), self.previous_error.shape).copy()
        if err.shape != self.previous_error.shape:
            raise EmpressError("Observed error vector shape mismatch")
        if not np.isfinite(err[eff_valid]).all():
            raise EmpressError("Valid observed errors must be finite")

        apparent_cross = eff_valid & (self.previous_error * err < 0.0)
        if repeats is not None:
            rep_arr = np.asarray(repeats, dtype=np.float64)
            if rep_arr.ndim != 2 or rep_arr.shape[0] < 2 or rep_arr.shape[1] != err.shape[0]:
                raise EmpressError(f"Expected repeats shape (>=2, {err.shape[0]}), got {rep_arr.shape}")
            rep_signs = np.sign(rep_arr)
            target_sign = np.sign(err)
            agree = np.all(rep_signs == target_sign[None, :], axis=0)
            eff_valid &= ~apparent_cross | agree

        crossed = eff_valid & (self.previous_error * err < 0.0)
        self.direction[crossed] *= -1.0
        self.power[crossed] = np.maximum(self.power[crossed] * 0.5, self.min_power)
        self.crossings[crossed] += 1
        self.previous_error[eff_valid] = err[eff_valid]
        self.direction[eff_valid & (err == 0.0)] = 0.0
        return crossed, eff_valid

    def converged(self, active_mask: np.ndarray | list[bool] | None = None) -> bool:
        """True if every active channel is at exact zero or reached min_power after at least one crossing."""
        active = (
            np.ones(self.previous_error.shape, dtype=bool)
            if active_mask is None
            else np.asarray(active_mask, dtype=bool)
        )
        if not active.any():
            return False
        at_floor = (self.crossings > 0) & (self.power <= self.min_power + 1e-12)
        at_zero = self.direction == 0.0
        return bool(np.all((at_floor | at_zero)[active]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "previous_error": self.previous_error.tolist(),
            "direction": self.direction.tolist(),
            "power": self.power.tolist(),
            "crossings": self.crossings.tolist(),
            "anchor": self.anchor.tolist(),
            "total_bound": self.total_bound,
            "residual_bound": self.residual_bound,
            "min_power": self.min_power,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ZeroCrossingController":
        return cls(
            previous_error=np.asarray(data["previous_error"], dtype=np.float64),
            direction=np.asarray(data["direction"], dtype=np.float64),
            power=np.asarray(data["power"], dtype=np.float64),
            crossings=np.asarray(data["crossings"], dtype=int),
            anchor=np.asarray(data["anchor"], dtype=np.float64),
            total_bound=float(data["total_bound"]),
            residual_bound=float(data["residual_bound"]),
            min_power=float(data["min_power"]),
        )


def compute_response_calibration(
    constant_pos: np.ndarray | list[float],
    constant_neg: np.ndarray | list[float],
    diff_pos: np.ndarray | list[float],
    diff_neg: np.ndarray | list[float],
    probe_amp: float,
    channel_defs: list[dict[str, Any]],
    active_mask: np.ndarray | list[bool] | None = None,
    min_gain: float = 0.01,
) -> dict[str, Any]:
    """Compute per-channel own optical gain, cross-endpoint leakage, and verified response sign (+1/-1)."""
    if probe_amp <= 0:
        raise EmpressError("probe_amp must be positive")
    span = 2.0 * float(probe_amp)
    const_gain = (np.asarray(constant_pos, dtype=np.float64) - np.asarray(constant_neg, dtype=np.float64)) / span
    diff_gain = (np.asarray(diff_pos, dtype=np.float64) - np.asarray(diff_neg, dtype=np.float64)) / span

    n = len(channel_defs)
    active = np.ones(n, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool)
    own = np.zeros(n, dtype=np.float64)
    leak = np.zeros(n, dtype=np.float64)
    for k, ch in enumerate(channel_defs):
        if ch["end"] is None:
            own[k] = const_gain[k]
            leak[k] = 0.0
        elif ch["end"] == 0:
            own[k] = 0.5 * (const_gain[k] + diff_gain[k])
            leak[k] = 0.5 * (const_gain[k] - diff_gain[k])
        else:
            own[k] = 0.5 * (const_gain[k] - diff_gain[k])
            leak[k] = 0.5 * (const_gain[k] + diff_gain[k])

    valid = active & np.isfinite(own) & (np.abs(own) > float(min_gain))
    signs = np.where(valid, np.sign(own), 0.0)
    return {
        "probe_amp": float(probe_amp),
        "own_gain": own.tolist(),
        "cross_endpoint_gain": leak.tolist(),
        "constant_gain": const_gain.tolist(),
        "differential_gain": diff_gain.tolist(),
        "valid": valid.tolist(),
        "response_sign": signs.tolist(),
    }


@dataclass(frozen=True)
class SeamReading:
    score: float
    variation: float
    wide_score: float | None = None
    wide_variation: float = 0.0
    bands: tuple[float, float, float] | None = None
    band_variation: float = 0.0

    def band_peak(self, target: float) -> float:
        return max(abs(value - target) for value in self.bands) if self.bands else 0.0

    def verifies(
        self, target: float, tolerance: float, variation_limit: float, band_tolerance: float = np.inf,
    ) -> bool:
        """Require the measured spread to fit inside a fixed acceptance band."""
        return (
            max(self.variation, self.wide_variation) <= variation_limit
            and abs(self.score - target) + self.variation <= tolerance
            and self.band_peak(target) + self.band_variation <= band_tolerance
        )


def tune_seam(
    initial: SeamReading,
    measure: Callable[[float | None], SeamReading | None],
    *,
    low: float,
    high: float,
    probe: float,
    resolution: float,
    trial_limit: int,
    target: float,
    noise_floor: float,
    test_zero: bool,
    acceptance_tolerance: float = 0.001,
    verification_variation: float = 0.0005,
    stop_on_invalid: bool | Callable[[], bool] = False,
) -> tuple[float | None, bool]:
    """Find the best measured offset; None is an explicit zeroed-seam candidate."""
    best_offset: float | None = 0.0
    best = initial
    measured: dict[float | None, SeamReading | None] = {0.0: initial}
    if initial.verifies(target, acceptance_tolerance, verification_variation):
        return best_offset, False

    def stop_after_rejection() -> bool:
        return stop_on_invalid() if callable(stop_on_invalid) else stop_on_invalid

    def evaluate(offset: float | None) -> None:
        nonlocal best_offset, best
        if offset in measured or len(measured) > trial_limit:
            return
        reading = measure(offset)
        measured[offset] = reading
        if reading is None:
            return
        margin = max(noise_floor, best.variation, reading.variation)
        if reading.verifies(target, acceptance_tolerance, verification_variation) or (
            abs(best.score - target) - abs(reading.score - target) > margin
        ):
            best_offset, best = offset, reading

    direction = -1 if initial.score > target else 1
    probes = [round(min(high, max(low, direction * step)), 5) for step in (probe, -probe)]
    for offset in probes:
        evaluate(offset)
        if best.verifies(target, acceptance_tolerance, verification_variation):
            return best_offset, best_offset != 0.0
        if stop_after_rejection() and measured.get(offset) is None and offset in measured:
            return best_offset, best_offset != 0.0
    if test_zero:
        evaluate(None)

    while len(measured) <= trial_limit:
        samples = sorted((x, val) for x, val in measured.items() if x is not None and val is not None)
        if len(samples) < 2 or best.verifies(target, acceptance_tolerance, verification_variation):
            break
        if stop_after_rejection() and any(reading is None for reading in measured.values()):
            break
        pairs = list(zip(samples, samples[1:]))
        brackets = [
            pair for pair in pairs
            if (pair[0][1].score - target) * (pair[1][1].score - target) < 0
        ]
        if brackets:
            (x0, _), (x1, _) = min(brackets, key=lambda pair: pair[1][0] - pair[0][0])
            if x1 - x0 <= resolution:
                break
            proposed = (x0 + x1) / 2
        else:
            x, nearest = min(samples, key=lambda sample: abs(sample[1].score - target))
            other_x, other = min((s for s in samples if s[0] != x), key=lambda s: abs(s[0] - x))
            if abs(other.score - nearest.score) <= max(noise_floor, nearest.variation, other.variation):
                break
            estimated = (target - nearest.score) * (other_x - x) / (other.score - nearest.score)
            max_step = max(probe, abs(other_x - x))
            proposed = x + max(-max_step, min(max_step, estimated))
        offset = round(min(high, max(low, proposed)), 5)
        if any(abs(offset - x) < resolution for x in measured if x is not None):
            break
        evaluate(offset)
    return best_offset, best_offset != 0.0
