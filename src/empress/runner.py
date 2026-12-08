"""Unattended simulated-eye seam correction runner and live/synthetic backends."""

from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image

from .camera import UVCController, UVCStream
from .canvas import build_canvas_transport
from .eye_scorer import (
    DenseEyeScorer,
    detect_occlusion,
)
from .helios import HeliosClient, apply_patch, ensure_hdcp_none, save_baseline
from .layout import verify_inventory
from .patches import (
    SEAM_FIELDS,
    flatten_patch,
    get_seam_endpoints,
    offset_seam,
    patches_equal,
    snapshot_seams,
)
from .patterns import generate_pattern_pack
from .registration import register_locator, render_registration_overlay
from .seam_trial import SeamTrial
from .session import EmpressError, Session, atomic_write_json, read_json, sha256_json
from .zero_crossing import SeamReading, tune_seam


class Backend(Protocol):
    """Hardware or synthetic simulation backend consumed by UnattendedEyeRunner."""

    def get_helios_state(self) -> dict[str, Any]: ...
    def ensure_hdcp_none(self) -> dict[str, Any]: ...
    def save_baseline(self, session: Session, layout: dict[str, Any]) -> dict[str, Any]: ...
    def apply_patch(
        self,
        session: Session,
        layout: dict[str, Any],
        patch: dict[str, Any],
        endpoint_bound: float,
        live: bool,
        settle_seconds: float,
    ) -> dict[str, Any]: ...
    def apply_camera_view(self, ptz: dict[str, Any] | None) -> dict[str, Any] | None: ...
    def camera_snapshot(self) -> dict[str, Any]: ...
    def show_pattern(self, name: str, png_path: Path) -> dict[str, Any]: ...
    def capture(self, mode: str, frames: int, view_name: str) -> tuple[np.ndarray, dict[str, Any]]: ...
    def close(self) -> None: ...


class LiveBackend:
    """Live hardware backend wiring HELIOS, Tenveo AVFoundation/UVC, and Remote/Still Canvas."""

    def __init__(self, config: dict[str, Any], session: Session) -> None:
        self.config = config
        self.session = session
        self.helios = HeliosClient.from_config(config)
        self.canvas = build_canvas_transport(config, helios_client=self.helios)
        cam_cfg = config["camera"]
        self.uvc = UVCController(
            device_name=cam_cfg.get("device_name", "4K UVC Camera"),
            uvc_util_path=cam_cfg.get("uvc_util"),
        )
        self._stream: UVCStream | None = None
        self._stream_mode: str | None = None
        self._view_controls: dict[str, Any] = {}

    def get_helios_state(self) -> dict[str, Any]:
        return self.helios.get_state()

    def ensure_hdcp_none(self) -> dict[str, Any]:
        return ensure_hdcp_none(self.helios)

    def save_baseline(self, session: Session, layout: dict[str, Any]) -> dict[str, Any]:
        return save_baseline(session, self.helios, layout)

    def apply_patch(
        self,
        session: Session,
        layout: dict[str, Any],
        patch: dict[str, Any],
        endpoint_bound: float,
        live: bool,
        settle_seconds: float,
    ) -> dict[str, Any]:
        return apply_patch(
            session,
            self.helios,
            layout,
            patch,
            endpoint_bound=endpoint_bound,
            live=live,
            settle_seconds=settle_seconds,
        )

    def apply_camera_view(self, ptz: dict[str, Any] | None) -> dict[str, Any] | None:
        self._view_controls = {}
        if ptz is None:
            return None
        for key, control in (("focus", "focus-abs"), ("exposure_time_abs", "exposure-time-abs"),
                             ("gain", "gain"), ("white_balance_temp", "white-balance-temp")):
            if key in ptz:
                self._view_controls[control] = int(ptz[key])
        if self._stream is not None:
            self._stream.close()
            self._stream = None
            self._stream_mode = None
        return self.uvc.apply_view(ptz)

    def camera_snapshot(self) -> dict[str, Any]:
        return self.uvc.snapshot()

    def show_pattern(self, name: str, png_path: Path) -> dict[str, Any]:
        return self.canvas.show(png_path)

    def capture(self, mode: str, frames: int, view_name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if self._stream is None or self._stream_mode != mode:
            if self._stream is not None:
                self._stream.close()
            self._stream = UVCStream(
                self.config["camera"],
                mode=mode,
                log_path=self.session.path("camera.log"),
            )
            self._stream_mode = mode
            controls = {**self.config["camera"].get("capture_controls", {}), **self._view_controls}
            self.uvc.lock_capture_controls(controls)
        return self._stream.capture(frames)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self.helios.close()


def _make_default_synthetic_views(layout: dict[str, Any], cam_w: int, cam_h: int) -> dict[str, np.ndarray]:
    """Construct a mild perspective + scaled wall-to-camera homography covering the whole wall."""
    w, h = float(layout["width"]), float(layout["height"])
    margin = 48.0
    scale = min((cam_w - 2 * margin) / w, (cam_h - 2 * margin) / h)
    ox = 0.5 * (cam_w - w * scale)
    oy = 0.5 * (cam_h - h * scale)
    src = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)
    dst = np.array(
        [
            [ox + 6.0, oy + 4.0],
            [ox + w * scale - 4.0, oy + 10.0],
            [ox + w * scale - 8.0, oy + h * scale - 5.0],
            [ox + 3.0, oy + h * scale - 8.0],
        ],
        dtype=np.float32,
    )
    H = cv2.getPerspectiveTransform(src, dst)
    return {"main": H}


class SyntheticBackend:
    """In-memory synthetic LED wall + multi-view camera backend for offline testing."""

    def __init__(
        self,
        layout: dict[str, Any],
        cam_size: tuple[int, int] = (1600, 900),
        view_homographies: dict[str, np.ndarray] | None = None,
        seed: int = 42,
        defects: dict[str, tuple[float, float]] | None = None,
        black_offset: float = 26.0,
        moire_amp: float = 0.04,
        gain_scale: float = 0.30,
        noise_std: float = 0.7,
        inject_occlusion_once: bool = False,
    ) -> None:
        self.layout = layout
        self.cam_w, self.cam_h = int(cam_size[0]), int(cam_size[1])
        self.rng = np.random.default_rng(seed)
        self.black_offset = float(black_offset)
        self.moire_amp = float(moire_amp)
        self.gain_scale = float(gain_scale)
        self.noise_std = float(noise_std)
        self._inject_occlusion_once = bool(inject_occlusion_once)
        self._capture_calls = 0

        if view_homographies is None:
            self.view_homographies = _make_default_synthetic_views(layout, self.cam_w, self.cam_h)
        else:
            self.view_homographies = {k: np.asarray(v, dtype=np.float64) for k, v in view_homographies.items()}

        # Build initial HELIOS-like state from layout modules
        receivers: dict[str, Any] = {}
        for mod in layout["modules"]:
            rid = str(mod["receiver"])
            r = receivers.setdefault(
                rid,
                {
                    "x": mod.get("receiver_x", 0),
                    "y": mod.get("receiver_y", 0),
                    "seams": {k: 0.0 for k in SEAM_FIELDS},
                    "ldms": {},
                },
            )
            r["ldms"][str(mod["id"])] = {"seams": {k: 0.0 for k in SEAM_FIELDS}}

        self.state: dict[str, Any] = {
            "dev": {
                "display": {"brightness": 50, "seamsShow": "default"},
                "ingest": {
                    "boards": {
                        "VFMC1": {"vendorDesc": "MVR HDMI 2.0", "vendorPn": "VFMC_HDMI", "hdcpAllow": "none"}
                    }
                },
                "receivers": receivers,
            }
        }

        if defects is not None:
            self.defects = dict(defects)
        else:
            self.defects = {}
            for idx, seam in enumerate(layout["seams"]):
                if seam["axis"] == "v":
                    d0 = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.012, 0.028))
                    d1 = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.010, 0.025))
                else:
                    d0 = d1 = float(self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.012, 0.026))
                self.defects[seam["id"]] = (d0, d1)

        self._active_pattern: np.ndarray | None = None
        self._active_pattern_name: str = ""
        self._current_view: str = next(iter(self.view_homographies))

    def get_helios_state(self) -> dict[str, Any]:
        return copy.deepcopy(self.state)

    def ensure_hdcp_none(self) -> dict[str, Any]:
        self.state["dev"]["ingest"]["boards"]["VFMC1"]["hdcpAllow"] = "none"
        return {"VFMC1": dict(self.state["dev"]["ingest"]["boards"]["VFMC1"])}

    def save_baseline(self, session: Session, layout: dict[str, Any]) -> dict[str, Any]:
        baseline_path = session.path("baseline.json")
        if baseline_path.exists():
            raise EmpressError("Baseline already exists in this session")
        verify_inventory(layout, self.state)
        patch = snapshot_seams(self.state)
        atomic_write_json(baseline_path, patch)
        atomic_write_json(session.path("expected.json"), patch)
        return patch

    def apply_patch(
        self,
        session: Session,
        layout: dict[str, Any],
        patch: dict[str, Any],
        endpoint_bound: float,
        live: bool,
        settle_seconds: float,
    ) -> dict[str, Any]:
        verify_inventory(layout, self.state)
        for rid, rdata in patch["dev"]["receivers"].items():
            self.state["dev"]["receivers"][rid]["seams"] = copy.deepcopy(rdata["seams"])
            for mid, mdata in rdata["ldms"].items():
                self.state["dev"]["receivers"][rid]["ldms"][mid]["seams"] = copy.deepcopy(mdata["seams"])
        seams = snapshot_seams(self.state)
        atomic_write_json(session.path("expected.json"), seams)
        return seams

    def apply_camera_view(self, ptz: dict[str, Any] | None) -> dict[str, Any] | None:
        return ptz

    def camera_snapshot(self) -> dict[str, Any]:
        return {"synthetic": True, "view": self._current_view}

    def show_pattern(self, name: str, png_path: Path) -> dict[str, Any]:
        self._active_pattern_name = name
        self._active_pattern = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float32)
        return {"transport": "synthetic", "pattern": name, "device_ack": True, "optical_confirmation": False}

    def capture(self, mode: str, frames: int, view_name: str) -> tuple[np.ndarray, dict[str, Any]]:
        if self._active_pattern is None:
            raise EmpressError("No active pattern displayed")
        if view_name not in self.view_homographies:
            raise EmpressError(f"Unknown synthetic view {view_name!r}")
        self._current_view = view_name
        self._capture_calls += 1

        native = self._active_pattern.copy()
        w, h = int(self.layout["width"]), int(self.layout["height"])
        # Apply seam optical response + moire on uniform non-black patterns
        if np.ptp(native) < 1.0 and native.mean() > 5.0:
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            receivers = self.state["dev"]["receivers"]
            for seam in self.layout["seams"]:
                d0, d1 = self.defects[seam["id"]]
                span = float(seam["span"])
                if seam["axis"] == "v":
                    along = yy - float(seam["start"])
                    off = xx - float(seam["pos"]) + 0.5
                else:
                    along = xx - float(seam["start"])
                    off = yy - float(seam["pos"]) + 0.5
                t = np.clip(along / span, 0.0, 1.0)
                defect = d0 * (1.0 - t) + d1 * t

                edge_vals = []
                for rid, mid, side in seam["edges"]:
                    fields = receivers[str(rid)]["ldms"][str(mid)]["seams"]
                    edge_vals.append(float(fields[side]) + float(fields[side + "d"]) * t)
                corr = self.gain_scale * 0.5 * (edge_vals[0] + edge_vals[1])

                profile = np.exp(-(off**2) / 4.5) * ((along >= 0.0) & (along < span))
                native *= (1.0 + (defect + corr) * profile)[:, :, None]

            if self.moire_amp > 0:
                moire = 1.0 + self.moire_amp * np.sin(xx * 0.045 + yy * 0.03)
                native *= moire[:, :, None]

        H = self.view_homographies[view_name]
        warped = cv2.warpPerspective(native, H, (self.cam_w, self.cam_h), flags=cv2.INTER_LINEAR)
        warped += self.black_offset

        min_occlude_call = 3 * len(self.view_homographies) + 1
        if (
            self._inject_occlusion_once
            and self._active_pattern_name not in ("black", "locator")
            and self._capture_calls >= min_occlude_call
        ):
            self._inject_occlusion_once = False
            cv2.rectangle(
                warped,
                (self.cam_w // 4, self.cam_h // 5),
                (3 * self.cam_w // 4, 4 * self.cam_h // 5),
                (self.black_offset, self.black_offset, self.black_offset),
                -1,
            )

        sigma = self.noise_std / np.sqrt(max(frames, 1))
        warped += self.rng.normal(0.0, sigma, warped.shape).astype(np.float32)
        warped = np.clip(warped, 0.0, 255.0).astype(np.float32)
        out = warped if mode == "rgb" else warped[:, :, 1]
        return out, {"frames": frames, "motion_max_fraction": 0.0, "simulated": True}

    def close(self) -> None:
        pass


class UnstableCapture(EmpressError):
    """Repeated motion or occlusion prevented a clean image."""


class CaptureConditionsChanged(EmpressError):
    """Measurements in a candidate comparison no longer share the same conditions."""


class UnattendedEyeRunner:
    """Orchestrates dry-run or unattended closed-loop simulated-eye seam correction."""

    def __init__(
        self,
        session: Session,
        config: dict[str, Any],
        layout: dict[str, Any],
        backend: Backend,
        live: bool = False,
        dry_run: bool = False,
        anchor_patch: dict[str, Any] | None = None,
        exclude_seam_ids: set[str] | None = None,
        only_seam_ids: set[str] | None = None,
    ) -> None:
        self.session = session
        self.config = config
        self.layout = layout
        self.backend = backend
        self.live = bool(live)
        self.dry_run = bool(dry_run)
        self.anchor_patch = anchor_patch
        self.exclude_seam_ids = {str(s) for s in (exclude_seam_ids or ())}
        if only_seam_ids:
            ids = {s["id"] for s in layout["seams"]}
            unknown = only_seam_ids - ids
            if unknown:
                raise EmpressError(f"Unknown seam IDs: {sorted(unknown)}")
            self.exclude_seam_ids.update(ids - only_seam_ids)

        self.views = config.get("views") or [{"name": "main", "ptz": None}]
        names = [str(view["name"]) for view in self.views]
        if len(names) != len(set(names)) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in names):
            raise EmpressError("Camera view names must be unique and use letters, digits, dashes, or underscores")
        if self.live and len(self.views) > 1 and any(
            not {"pan", "tilt"} <= (view.get("ptz") or {}).keys() for view in self.views
        ):
            raise EmpressError("Specify pan and tilt for each live camera view")
        self.ctrl_cfg = config["control"]
        self.cam_cfg = config["camera"]

        self.view_maps: dict[str, dict[str, Any]] = {}
        self.view_blacks: dict[str, np.ndarray] = {}
        self.view_refs: dict[str, np.ndarray] = {}

    def _save_preview(self, path: Path, rgb: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)

    def _capture_clean(
        self, view_name: str, frames: int, check_occlusion: bool = True,
        brightness_limit: float | None = None,
    ) -> np.ndarray:
        motion_limit = float(self.cam_cfg.get("motion_max_fraction", 0.005))
        occ_drop = float(self.ctrl_cfg.get("occlusion_drop_threshold", 0.15))
        occ_area = float(self.ctrl_cfg.get("occlusion_max_area_fraction", 0.05))
        for attempt in range(6):
            rgb, meta = self.backend.capture("rgb", frames, view_name)
            motion = meta.get("motion_max_fraction")
            if motion is not None and motion > motion_limit:
                self.session.event("motion_retake", view=view_name, attempt=attempt, motion=motion)
                continue
            if check_occlusion and view_name in self.view_refs:
                occ = detect_occlusion(
                    rgb,
                    self.view_refs[view_name],
                    self.view_maps[view_name],
                    drop_threshold=occ_drop,
                    max_area_fraction=occ_area,
                )
                if occ["occluded"]:
                    self.session.event(
                        "occlusion_retake",
                        view=view_name,
                        attempt=attempt,
                        occluded_fraction=occ["occluded_fraction"],
                    )
                    continue
                ratio = occ["brightness_ratio"]
                if brightness_limit is not None and (ratio is None or abs(ratio - 1) > brightness_limit):
                    raise CaptureConditionsChanged(f"Gray reference changed in {view_name}")
            return rgb
        raise UnstableCapture(f"Persistent motion or occlusion on view {view_name!r}")

    def _prepare_view(
        self, view: dict[str, Any], locator_meta: dict[str, Any], measure_pattern_name: str,
    ) -> str:
        patterns_dir = self.session.path("patterns")
        frames = int(self.ctrl_cfg.get("capture_frames", 30))
        vname = str(view["name"])
        self.backend.apply_camera_view(view.get("ptz"))
        self.backend.show_pattern("black", patterns_dir / "black.png")
        black_rgb = self._capture_clean(vname, frames, check_occlusion=False)
        self.view_blacks[vname] = black_rgb

        self.backend.show_pattern("locator", patterns_dir / "locator.png")
        loc_rgb = self._capture_clean(vname, frames, check_occlusion=False)
        self._save_preview(self.session.path("captures", f"{vname}-locator-preview.png"), loc_rgb)
        mapping = register_locator(loc_rgb, locator_meta, black_rgb=black_rgb)
        mapping["view_name"] = vname
        mapping["registration_id"] = str(time.time_ns())
        mapping["camera"] = self.backend.camera_snapshot()
        self.view_maps[vname] = mapping
        atomic_write_json(self.session.path("maps", f"{vname}.json"), mapping)
        atomic_write_json(self.session.path("maps", "visits", f'{mapping["registration_id"]}.json'), mapping)

        overlay = render_registration_overlay(loc_rgb, mapping, self.layout)
        self._save_preview(self.session.path("maps", f"{vname}-overlay.png"), overlay)

        # Capture unobstructed reference frame at the measurement pattern for occlusion guard
        self.backend.show_pattern(measure_pattern_name, patterns_dir / f"{measure_pattern_name}.png")
        ref_rgb = self._capture_clean(vname, frames, check_occlusion=False)
        self.view_refs[vname] = ref_rgb
        self._save_preview(self.session.path("captures", f"{vname}-ref.png"), ref_rgb)

        self.session.event(
            "view_registered",
            view=vname,
            markers=len(mapping["marker_ids"]),
            mapping_kind=mapping["kind"],
            max_error=mapping["max_error"],
            loo_max_error=mapping["loo_max_error"],
        )
        return vname

    def run(self, passes: int | None = None, resume: bool = False) -> dict[str, Any]:
        """Run the existing dry-run or tune seams individually."""
        measure_pattern = str(self.ctrl_cfg.get("measure_pattern", "gray160"))
        with self.session.lock():
            if self.live and not self.dry_run and not self.layout.get("ordering_verified"):
                raise EmpressError("Verify physical module ordering before live seam writes")
            state = self.backend.get_helios_state()
            verify_inventory(self.layout, state)
            if self.live:
                self.backend.ensure_hdcp_none()
            if not self.session.path("baseline.json").exists():
                self.backend.save_baseline(self.session, self.layout)
            loc_json_path = self.session.path("patterns", "locator.json")
            if loc_json_path.exists() and read_json(loc_json_path).get("layout_hash") == self.layout["hash"]:
                locator_meta = read_json(loc_json_path)
            else:
                locator_meta = generate_pattern_pack(self.layout, self.session.path("patterns"))

            if self.dry_run:
                return self._dry_report(locator_meta, measure_pattern)
            return self._run_seams(locator_meta, measure_pattern, passes, resume)

    def _dry_report(self, locator: dict[str, Any], pattern: str) -> dict[str, Any]:
        covered: set[str] = set()
        scores: dict[str, dict[str, float]] = {}
        frames = int(self.ctrl_cfg.get("capture_frames", 30))
        for view in self.views:
            name = str(view["name"])
            scorer = self._configure_view(view, locator, pattern)
            covered.update(scorer.grids)
            rgb = self._capture_clean(name, frames)
            scores[name] = {
                sid: result["score"] for sid in scorer.grids
                if (result := scorer.score(rgb, self.view_blacks[name], sid))["valid"]
            }
            self._save_preview(self.session.path("captures", f"dry-run-{name}-eye.png"), rgb)
        report = {
            "mode": "dry_run",
            "live_writes": 0,
            "covered_seams": sorted(covered),
            "uncovered_seams": sorted({s["id"] for s in self.layout["seams"]} - covered),
            "valid_seams": sorted({sid for view in scores.values() for sid in view}),
            "scores_by_view": scores,
        }
        atomic_write_json(self.session.path("dry-run-report.json"), report)
        return report

    def _write(self, patch: dict[str, Any]) -> dict[str, Any]:
        return self.backend.apply_patch(
            self.session, self.layout, patch,
            endpoint_bound=float(self.ctrl_cfg.get("endpoint_bound", 0.15)),
            live=self.live,
            settle_seconds=float(self.ctrl_cfg.get("settle_seconds", 0.6)),
        )

    def _reading(self, view: str, scorer: DenseEyeScorer, sid: str, label: str) -> SeamReading | None:
        captures = []
        frames = int(self.ctrl_cfg.get("capture_frames", 30))
        repeats = max(2, int(self.ctrl_cfg.get("repeats", 2)))
        lighting_limit = float(self.ctrl_cfg.get("max_brightness_drift", 0.05))
        for attempt in range(2):
            captures.clear()
            for _ in range(repeats):
                try:
                    rgb = self._capture_clean(view, frames, brightness_limit=lighting_limit)
                except UnstableCapture:
                    captures.append({"valid": False, "reason": "unstable_capture"})
                    break
                captures.append(scorer.score(rgb, self.view_blacks[view], sid))
            if all(capture["valid"] for capture in captures):
                values = np.array([capture["score"] for capture in captures])
                variation = float(np.ptp(values))
                if variation <= float(self.ctrl_cfg.get("max_repeat_variation", 0.02)):
                    score = float(np.median(values))
                    atomic_write_json(self.session.path("measurements", f"{label}.json"), {
                        "view": view, "seam": sid, "score": score, "variation": variation,
                        "captures": captures, "registration_id": self.view_maps[view]["registration_id"],
                    })
                    return SeamReading(score, variation)
            self.session.event("seam_measurement_retake", view=view, seam=sid, attempt=attempt)
        atomic_write_json(self.session.path("measurements", f"{label}.json"), {
            "view": view, "seam": sid, "captures": captures, "valid": False,
        })
        return None

    def _configure_view(self, view: dict[str, Any], locator: dict[str, Any], pattern: str) -> DenseEyeScorer:
        self.view_maps.clear()
        self.view_blacks.clear()
        self.view_refs.clear()
        name = self._prepare_view(view, locator, pattern)
        return DenseEyeScorer(self.view_maps[name], self.layout)

    def _tune_one(
        self, view: str, scorer: DenseEyeScorer, seam: dict[str, Any], limit: int, label: str,
        *, apply: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        sid = seam["id"]
        trial = SeamTrial(self.session, self.backend.get_helios_state, self._write)
        initial = self._reading(view, scorer, sid, f"{label}-initial")
        if initial is None:
            return {"status": "deferred", "reason": "invalid_initial_reading"}, None
        values = [v for edge in get_seam_endpoints(trial.original, seam) for v in edge]
        bound = float(self.ctrl_cfg.get("endpoint_bound", 0.15))
        residual = float(self.ctrl_cfg.get("residual_bound", bound))
        low, high = max(-residual, -bound - min(values)), min(residual, bound - max(values))
        trial_count = 0
        readings: dict[float | None, SeamReading] = {0.0: initial}

        def measure(offset: float | None) -> SeamReading | None:
            nonlocal trial_count
            trial_count += 1
            trial.apply(offset_seam(trial.original, seam, offset))
            reading = self._reading(view, scorer, sid, f"{label}-try-{trial_count:03d}")
            if reading is None:
                trial.apply(trial.original)
            else:
                readings[offset] = reading
            return reading

        target = float(self.ctrl_cfg.get("target_contrast", 0.0))
        floor = float(self.ctrl_cfg.get("min_score_improvement", 0.001))
        try:
            if low > high or not low <= 0 <= high:
                low = high = 0.0
            # Zero is a separate candidate even when a manual endpoint is outside trial bounds.
            offset, improved = tune_seam(
                initial, measure, low=low, high=high,
                probe=float(self.ctrl_cfg.get("probe_amp", 0.04)),
                resolution=float(self.ctrl_cfg.get("min_power", 0.0025)),
                trial_limit=limit,
                target=target, noise_floor=floor,
                test_zero=not patches_equal(trial.original, offset_seam(trial.original, seam, None)),
            )
            best = trial.original if not improved else offset_seam(trial.original, seam, offset)
            best_reading = readings[offset]
            if self.anchor_patch is not None:
                candidate = copy.deepcopy(trial.original)
                for rid, mid, side in seam["edges"]:
                    rdata = self.anchor_patch["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
                    fields = candidate["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
                    fields.update({side: rdata[side], side + "d": rdata[side + "d"]})
                if max(abs(v) for edge in get_seam_endpoints(candidate, seam) for v in edge) <= bound:
                    trial.apply(candidate)
                    anchor_reading = self._reading(view, scorer, sid, f"{label}-anchor")
                    if anchor_reading and abs(best_reading.score - target) - abs(anchor_reading.score - target) > max(
                        floor, best_reading.variation, anchor_reading.variation,
                    ):
                        best, best_reading, improved = candidate, anchor_reading, True
                        offset = "anchor"
            if apply:
                trial.accept(best)
        finally:
            trial.recover()
        return {
            "status": "improved" if improved else "already_acceptable" if abs(initial.score - target)
            <= max(floor, initial.variation) else "unchanged",
            "offset": offset, "trials": trial_count,
            "initial_score": initial.score, "score": best_reading.score,
        }, best if improved else None

    def _compare_in_view(
        self, name: str, scorer: DenseEyeScorer, sid: str, candidate: dict[str, Any], label: str,
    ) -> dict[str, Any]:
        trial = SeamTrial(self.session, self.backend.get_helios_state, self._write)
        before = self._reading(name, scorer, sid, f"{label}-current")
        if before is None:
            return {"decision": "unusable"}
        try:
            trial.apply(candidate)
            after = self._reading(name, scorer, sid, f"{label}-candidate")
        finally:
            trial.recover()
        if after is None:
            return {"decision": "unusable"}
        target = float(self.ctrl_cfg.get("target_contrast", 0.0))
        margin = max(float(self.ctrl_cfg.get("min_score_improvement", 0.001)), before.variation, after.variation)
        improvement = abs(before.score - target) - abs(after.score - target)
        return {
            "decision": "candidate" if improvement > margin else "current" if improvement < -margin else "tie",
            "current_score": before.score, "candidate_score": after.score, "margin": margin,
        }

    @staticmethod
    def _overlap_decision(votes: dict[str, str], source: str, primary: str | None) -> str:
        usable = {name: vote for name, vote in votes.items() if vote != "unusable"}
        if len(usable) < 2 or source not in usable:
            return "deferred"
        if "candidate" in usable.values() and "current" in usable.values():
            return usable.get(primary, "disputed") if usable.get(primary) in {"current", "candidate"} else "disputed"
        if "candidate" in usable.values():
            return "candidate"
        return "current"

    def _run_seams(
        self, locator: dict[str, Any], pattern: str, passes: int | None, resume: bool,
    ) -> dict[str, Any]:
        key = self.session.path("seam-progress.json")
        SeamTrial(self.session, self.backend.get_helios_state, self._write).recover()
        expected_path = self.session.path("expected.json")
        current = snapshot_seams(self.backend.get_helios_state())
        if expected_path.exists() and not patches_equal(current, read_json(expected_path)):
            raise EmpressError("External seam changes detected; use a fresh session for the changed wall")
        if self.anchor_patch is not None and flatten_patch(self.anchor_patch).keys() != flatten_patch(current).keys():
            raise EmpressError("Anchor patch inventory does not match HELIOS")
        if resume and self.session.path("controller.json").exists() and not key.exists():
            raise EmpressError("Legacy pass-based sessions require a new session with this workflow")
        if key.exists() and not resume:
            raise EmpressError("Seam progress already exists; use --resume or a new session")
        limit = int(passes if passes is not None else self.ctrl_cfg.get("max_trials", self.ctrl_cfg.get("passes", 12)))
        if limit < 2:
            raise EmpressError("At least two trials per seam are required")
        signature = sha256_json({
            "layout": self.layout["hash"], "views": self.views, "camera": self.cam_cfg,
            "control": self.ctrl_cfg, "excluded": sorted(self.exclude_seam_ids), "anchor": self.anchor_patch,
        })
        checkpoint = read_json(key) if key.exists() else {
            "signature": signature, "results": {}, "overlaps": {}, "coverage": {},
        }
        if checkpoint.get("signature") != signature:
            raise EmpressError("Layout or run settings changed; start a new seam session")
        results = checkpoint["results"]
        overlaps = checkpoint["overlaps"]
        coverage = checkpoint["coverage"]
        views = {str(view["name"]): view for view in self.views}
        primary = self.ctrl_cfg.get("primary_view")
        if primary is not None and primary not in views:
            raise EmpressError("control.primary_view must name a configured camera view")
        seams = {seam["id"]: seam for seam in self.layout["seams"]}
        completed_views: list[str] = []
        for name, view in views.items():
            scorer = self._configure_view(view, locator, pattern)
            coverage[name] = sorted(scorer.grids)
            self.session.event("view_new_seams", view=name)
            for sid in scorer.grids:
                result = results.get(sid, {})
                if sid in self.exclude_seam_ids or (
                    result and (result["status"] != "deferred" or result["view"] == name)
                ):
                    continue
                for attempt in range(2):
                    try:
                        result, _ = self._tune_one(name, scorer, seams[sid], limit, f"{name}-{sid}-{attempt}")
                        break
                    except CaptureConditionsChanged:
                        result = {"status": "deferred", "reason": "unstable_lighting"}
                        scorer = self._configure_view(view, locator, pattern)
                results[sid] = {"view": name, **result}
                atomic_write_json(key, checkpoint)

            self.session.event("view_overlap_seams", view=name)
            view_overlaps = overlaps.setdefault(name, {})
            for sid, entry in list(results.items()):
                if sid in self.exclude_seam_ids or sid in view_overlaps or entry["view"] == name:
                    continue
                other_views = [prior for prior in completed_views if sid in coverage[prior]]
                if not other_views:
                    continue
                if name not in self.view_maps:
                    scorer = self._configure_view(view, locator, pattern)
                if sid not in scorer.grids:
                    continue
                for attempt in range(2):
                    try:
                        proposal, candidate = self._tune_one(
                            name, scorer, seams[sid], limit, f"{name}-{sid}-overlap-{attempt}", apply=False,
                        )
                        break
                    except CaptureConditionsChanged:
                        proposal, candidate = {"status": "deferred", "reason": "unstable_lighting"}, None
                        scorer = self._configure_view(view, locator, pattern)
                if candidate is None:
                    view_overlaps[sid] = proposal
                    atomic_write_json(key, checkpoint)
                    continue

                comparisons = {}
                for check in [name, *other_views]:
                    for attempt in range(2):
                        if check != name or attempt:
                            check_scorer = self._configure_view(views[check], locator, pattern)
                        else:
                            check_scorer = scorer
                        try:
                            comparisons[check] = self._compare_in_view(
                                check, check_scorer, sid, candidate, f"{name}-{sid}-verify-{check}-{attempt}",
                            )
                            break
                        except CaptureConditionsChanged:
                            comparisons[check] = {"decision": "unusable", "reason": "unstable_lighting"}
                decision = self._overlap_decision(
                    {check: comparison["decision"] for check, comparison in comparisons.items()}, name, primary,
                )
                entry = {"status": decision, "comparisons": comparisons}
                if decision == "candidate":
                    SeamTrial(self.session, self.backend.get_helios_state, self._write).accept(candidate)
                    results[sid] = {"view": name, **proposal}
                    view_overlaps[sid] = entry
                    atomic_write_json(key, checkpoint)
                    scorer = self._configure_view(view, locator, pattern)
                    modules = {tuple(edge[:2]) for edge in seams[sid]["edges"]}
                    rechecked = {}
                    for neighbor in scorer.grids:
                        if neighbor != sid and modules.intersection(tuple(edge[:2]) for edge in seams[neighbor]["edges"]):
                            try:
                                reading = self._reading(name, scorer, neighbor, f"{name}-{sid}-neighbor-{neighbor}")
                            except CaptureConditionsChanged:
                                reading = None
                            rechecked[neighbor] = reading.score if reading else None
                    entry["neighbor_scores"] = rechecked
                view_overlaps[sid] = entry
                atomic_write_json(key, checkpoint)
            completed_views.append(name)

        covered = {sid for ids in coverage.values() for sid in ids}
        final_seams = snapshot_seams(self.backend.get_helios_state())
        atomic_write_json(self.session.path("automatic-eye-seams.json"), final_seams)
        summary = {
            "results": results,
            "overlaps": overlaps,
            "coverage_by_view": coverage,
            "covered_seams": sorted(covered),
            "uncovered_seams": sorted(set(seams) - covered),
            "disputed_seams": sorted({sid for records in overlaps.values() for sid, result in records.items()
                                      if result["status"] == "disputed"}),
            "solved_seams": sorted(sid for sid, result in results.items()
                                  if result["status"] in {"improved", "already_acceptable"}),
            "excluded_seams": sorted(self.exclude_seam_ids),
        }
        atomic_write_json(self.session.path("summary.json"), summary)
        return summary
