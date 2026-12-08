"""Unattended simulated-eye seam correction runner and live/synthetic backends."""

from __future__ import annotations

import copy
import re
import time
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .camera import UVCController, UVCStream
from .canvas import build_canvas_transport
from .eye_scorer import (
    DenseEyeScorer,
    detect_occlusion,
    to_luminance,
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
from .optics import fit_tone_curve, focus_texture, vertical_gap
from .patterns import generate_pattern_pack, generate_uniform_pattern
from .registration import project_points, register_locator, render_registration_overlay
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
    def find_sharp_focus(self) -> int: ...
    def set_measurement_focus(self, value: int) -> None: ...
    def nearby_camera_pose(self) -> AbstractContextManager[bool]: ...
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

    def find_sharp_focus(self) -> int:
        return self.uvc.find_sharp_focus()

    def set_measurement_focus(self, value: int) -> None:
        self.uvc.set_focus(value)
        self._view_controls["focus-abs"] = value

    @contextmanager
    def nearby_camera_pose(self):
        """Try one native motor increment with the current zoom and focus locked."""
        try:
            original = self.uvc.pan_tilt()
            nearby = self.uvc.nearby_pan_tilt(original)
        except EmpressError as exc:
            self.session.event("camera_nudge_unavailable", reason=str(exc))
            nearby = None
        if nearby is None:
            yield False
            return
        try:
            self.uvc.set_pan_tilt(nearby)
        except EmpressError as exc:
            self.uvc.set_pan_tilt(original)
            self.session.event("camera_nudge_unavailable", reason=str(exc))
            yield False
            return
        try:
            yield True
        finally:
            self.uvc.set_pan_tilt(original)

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

    def find_sharp_focus(self) -> int:
        return 2000

    def set_measurement_focus(self, value: int) -> None:
        self.measurement_focus = value

    def nearby_camera_pose(self) -> AbstractContextManager[bool]:
        return nullcontext(False)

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


class FocusUnavailable(EmpressError):
    """A pose has no focus setting with a verified optical response."""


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
        review: Callable[[dict[str, Any]], str] | None = None,
    ) -> None:
        self.session = session
        self.config = config
        self.layout = layout
        self.backend = backend
        self.live = bool(live)
        self.dry_run = bool(dry_run)
        self.review = review
        self.focus_by_view: dict[str, int] = {}
        self.geometry: dict[str, dict[str, float]] = {}
        self.tone_by_view: dict[str, dict[str, list[float]]] = {}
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
        self.target = float(self.ctrl_cfg.get("target_contrast", 0.0))
        self.acceptance_tolerance = float(self.ctrl_cfg.get("acceptance_tolerance", 0.001))
        self.verification_variation = float(self.ctrl_cfg.get("verification_variation", 0.0005))
        self.band_tolerance = float(self.ctrl_cfg.get("band_tolerance", 0.01))
        if not np.isfinite(self.band_tolerance) or self.band_tolerance <= 0:
            raise EmpressError("Band tolerance must be a positive finite score")
        self.retry_camera_shift = bool(self.cam_cfg.get("retry_camera_shift", True))
        if not np.isfinite([self.target, self.acceptance_tolerance, self.verification_variation]).all() or not (
            0 < self.verification_variation <= self.acceptance_tolerance
        ):
            raise EmpressError("Verification variation must be positive and no greater than acceptance tolerance")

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

    def _pattern_capture(self, view: str, pattern: str) -> np.ndarray:
        self.backend.show_pattern(pattern, self.session.path("patterns", f"{pattern}.png"))
        if self.live:
            time.sleep(float(self.ctrl_cfg.get("pattern_settle_seconds", 1.2)))
        return self._capture_clean(view, int(self.ctrl_cfg.get("capture_frames", 30)), check_occlusion=False)

    @staticmethod
    def _wall_level(rgb: np.ndarray, mapping: dict[str, Any]) -> float:
        hull = project_points(mapping, mapping["hull"])
        h, w = rgb.shape[:2]
        thumb = cv2.resize(rgb, (160, 90), interpolation=cv2.INTER_AREA)
        mask = np.zeros((90, 160), np.uint8)
        cv2.fillConvexPoly(mask, np.round(hull * [160 / w, 90 / h]).astype(np.int32), 1)
        if not mask.any():
            raise EmpressError("Registered wall is outside the camera image")
        return float(np.median(to_luminance(thumb)[mask > 0]))

    def _capture_pose(
        self, name: str, locator: dict[str, Any], pattern: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        black = self._pattern_capture(name, "black")
        markers = self._pattern_capture(name, "locator")
        try:
            mapping = register_locator(markers, locator, black_rgb=black)
        except EmpressError as exc:
            raise UnstableCapture(f"Cannot register locator in {name}: {exc}") from exc
        gray = self._pattern_capture(name, pattern)
        if self._wall_level(black, mapping) > float(self.ctrl_cfg.get("max_black_level", 45)):
            raise UnstableCapture("Black pattern is too bright in the registered wall")
        if self._wall_level(gray, mapping) - self._wall_level(black, mapping) < 20:
            raise UnstableCapture("Gray pattern is too dark relative to black in the registered wall")
        return black, markers, gray, mapping

    def _prepare_view(
        self, view: dict[str, Any], locator_meta: dict[str, Any], measure_pattern_name: str,
        *, position_camera: bool = True, allow_focus_probe: bool = True,
    ) -> str:
        vname = str(view["name"])
        if position_camera:
            self.backend.apply_camera_view(view.get("ptz"))
            if vname in self.focus_by_view:
                self.backend.set_measurement_focus(self.focus_by_view[vname])
            elif bool(self.cam_cfg.get("auto_defocus", self.live)) and not self.dry_run:
                if not allow_focus_probe:
                    raise FocusUnavailable(f"No verified focus available for read-only audit of {vname}")
                self._select_focus(view, locator_meta, measure_pattern_name)
        black_rgb, loc_rgb, ref_rgb, mapping = self._capture_pose(vname, locator_meta, measure_pattern_name)
        self.view_blacks[vname] = black_rgb
        self._save_preview(self.session.path("captures", f"{vname}-locator-preview.png"), loc_rgb)
        mapping["view_name"] = vname
        mapping["registration_id"] = str(time.time_ns())
        mapping["camera"] = self.backend.camera_snapshot()
        self.view_maps[vname] = mapping
        atomic_write_json(self.session.path("maps", f"{vname}.json"), mapping)
        atomic_write_json(self.session.path("maps", "visits", f'{mapping["registration_id"]}.json'), mapping)

        overlay = render_registration_overlay(loc_rgb, mapping, self.layout)
        self._save_preview(self.session.path("maps", f"{vname}-overlay.png"), overlay)

        if self.ctrl_cfg.get("calibrate_tone") and vname not in self.tone_by_view:
            self._calibrate_tone(vname, mapping, black_rgb)
            ref_rgb = self._pattern_capture(vname, measure_pattern_name)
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

    def _calibrate_tone(self, name: str, mapping: dict[str, Any], black: np.ndarray) -> None:
        samples = [(0, self._wall_level(black, mapping))]
        for level in (48, 80, 112, 160, 208, 240):
            pattern = f"tone-{level}"
            path = self.session.path("patterns", f"{pattern}.png")
            generate_uniform_pattern(self.layout["width"], self.layout["height"], (level,) * 3).save(path)
            samples.append((level, self._wall_level(self._pattern_capture(name, pattern), mapping)))
        curve = fit_tone_curve(samples, float(self.ctrl_cfg.get("tone_gamma", 2.2)))
        self.tone_by_view[name] = curve
        atomic_write_json(self.session.path("maps", f"{name}-tone.json"), {"samples": samples, **curve})

    def _select_focus(self, view: dict[str, Any], locator: dict[str, Any], pattern: str) -> None:
        name = str(view["name"])
        self._pattern_capture(name, pattern)  # Open the stream before adjusting UVC controls.
        ptz = view.get("ptz") or {}
        original_focus = self.backend.camera_snapshot().get("focus-abs")
        configured_sharp = ptz.get("sharp_focus")
        try:
            sharp = int(configured_sharp) if configured_sharp is not None else self.backend.find_sharp_focus()
        except (EmpressError, OSError, ValueError) as exc:
            raise FocusUnavailable(f"Cannot find sharp focus in {name}: {exc}") from exc
        start = int(original_focus) if original_focus is not None and str(original_focus).isdigit() else sharp
        steps = self.cam_cfg.get("defocus_offsets", [0, -20, -40, -60, -80, 20, 40, 60])
        candidates = list(dict.fromkeys(sharp + int(step) for step in [0, *steps] if sharp + int(step) >= 0))
        trials = []
        trial = SeamTrial(self.session, self.backend.get_helios_state, self._write)
        bound = float(self.ctrl_cfg.get("endpoint_bound", 0.15))
        probe = float(self.ctrl_cfg.get("focus_probe_step", 0.03))
        floor = float(self.ctrl_cfg.get("min_score_improvement", 0.001))
        validation = []
        for seam in self.layout["seams"]:
            if seam["id"] in self.exclude_seam_ids:
                continue
            values = [value for edge in get_seam_endpoints(trial.original, seam) for value in edge]
            for delta in (probe, -probe):
                if probe > 0 and all(abs(value + delta) <= bound for value in values):
                    validation.append((seam, delta))
                    break

        probe_seam = None
        try:
            for focus in candidates:
                try:
                    self.backend.set_measurement_focus(focus)
                    black, _, gray, mapping = self._capture_pose(name, locator, pattern)
                except (EmpressError, ValueError) as exc:
                    trials.append({"focus": focus, "valid": False, "reason": str(exc)})
                    continue
                if focus == sharp and self.ctrl_cfg.get("check_geometry", True):
                    green = np.ascontiguousarray(gray[..., 1])
                    self.geometry[name] = {
                        seam["id"]: gap for seam in self.layout["seams"]
                        if (gap := vertical_gap(green, mapping, seam)) is not None
                    }
                    atomic_write_json(self.session.path("maps", f"{name}-geometry.json"), {
                        "sharp_focus": sharp, "gap_by_seam": self.geometry[name], "map": mapping,
                    })
                texture = focus_texture(to_luminance(gray), mapping, self.layout)
                scorer = DenseEyeScorer(mapping, self.layout)
                if texture is None:
                    trials.append({"focus": focus, "valid": False, "reason": "no_usable_tile_interior"})
                    continue
                attempts = 0
                for seam, delta in validation:
                    sid = seam["id"]
                    if sid not in scorer.grids or (probe_seam is not None and sid != probe_seam):
                        continue
                    if attempts:
                        gray = self._pattern_capture(name, pattern)
                    before = scorer.score(gray, black, sid)
                    if not before["valid"]:
                        continue
                    attempts += 1
                    trial.apply(offset_seam(trial.original, seam, delta))
                    try:
                        adjusted = self._pattern_capture(name, pattern)
                        changed = scorer.score(adjusted, black, sid)
                    finally:
                        trial.recover()
                    restored = self._pattern_capture(name, pattern)
                    returned = scorer.score(restored, black, sid)
                    level = self._wall_level(gray, mapping)
                    drift = max(abs(self._wall_level(image, mapping) / level - 1) for image in (adjusted, restored))
                    if not changed["valid"] or not returned["valid"] or drift > float(
                        self.ctrl_cfg.get("max_brightness_drift", 0.05)
                    ):
                        if attempts >= 3:
                            break
                        continue
                    signal = min(
                        (changed[key] - before[key]) * np.sign(delta)
                        for key in ("score", "wide_score")
                    )
                    noise = max(abs(returned[key] - before[key]) for key in ("score", "wide_score"))
                    trials.append({"focus": focus, "texture": texture, "probe_seam": sid,
                                   "signal": float(signal), "noise": noise,
                                   "valid": bool(signal > max(floor, noise * 2))})
                    if trials[-1]["valid"]:
                        probe_seam = sid
                        break
                    if attempts >= 3:
                        break
                if not any(row["focus"] == focus for row in trials):
                    trials.append({"focus": focus, "valid": False, "reason": "no_usable_seam_probe"})
            valid = sorted((row for row in trials if row["valid"]), key=lambda row: row["texture"])
            report = {"view": name, "sharp": sharp, "options": trials, "selected": valid[0]["focus"] if valid else None}
            atomic_write_json(self.session.path("maps", f"{name}-focus.json"), report)
            if self.review:
                if valid:
                    self.backend.set_measurement_focus(valid[0]["focus"])
                while True:
                    decision = self.review({"stage": "focus", **report}).strip().lower()
                    if decision == "skip":
                        raise FocusUnavailable(f"Operator skipped focus in {name}")
                    if decision in {"", "accept"} and valid:
                        break
                    if decision.isdigit() and any(row["focus"] == int(decision) for row in valid):
                        report["selected"] = int(decision)
                        break
            if report["selected"] is None:
                raise FocusUnavailable(f"No verified focus candidate for view {name}")
            self.backend.set_measurement_focus(report["selected"])
            self.focus_by_view[name] = report["selected"]
            atomic_write_json(self.session.path("maps", f"{name}-focus.json"), report)
        finally:
            trial.recover()
            if name not in self.focus_by_view:
                self.backend.set_measurement_focus(start)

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

    def _reading_from_captures(self, captures: list[dict[str, Any]]) -> SeamReading | None:
        if not captures or not all(capture["valid"] for capture in captures):
            return None
        narrow = np.array([capture["score"] for capture in captures])
        wide = np.array([capture["wide_score"] for capture in captures])
        variation, wide_variation = float(np.ptp(narrow)), float(np.ptp(wide))
        if max(variation, wide_variation) > float(self.ctrl_cfg.get("max_repeat_variation", 0.02)):
            return None
        bands, band_variation = self._band_samples(captures)
        return SeamReading(float(np.median(narrow)), variation, float(np.median(wide)), wide_variation,
                           bands, band_variation)

    @staticmethod
    def _band_samples(
        captures: list[dict[str, Any]],
    ) -> tuple[tuple[float, float, float] | None, float]:
        if not captures or not all("bands" in capture for capture in captures):
            return None, 0.0
        values = np.array([[capture["bands"][key] for key in ("center", "left", "right")] for capture in captures])
        center, left, right = np.median(values, axis=0)
        return (float(center), float(left), float(right)), float(np.ptp(values, axis=0).max())

    def _reading(self, view: str, scorer: DenseEyeScorer, sid: str, label: str) -> SeamReading | None:
        captures = []
        rgb = None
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
            reading = self._reading_from_captures(captures)
            if reading is not None:
                if self.ctrl_cfg.get("save_trial_captures"):
                    path = self.session.path("captures", f"{label}.npz")
                    np.savez_compressed(path, image=rgb, black=self.view_blacks[view])
                atomic_write_json(self.session.path("measurements", f"{label}.json"), {
                    "view": view, "seam": sid, "score": reading.score, "variation": reading.variation,
                    "captures": captures, "registration_id": self.view_maps[view]["registration_id"],
                })
                return reading
            self.session.event("seam_measurement_retake", view=view, seam=sid, attempt=attempt)
        if rgb is not None and self.ctrl_cfg.get("save_trial_captures"):
            np.savez_compressed(self.session.path("captures", f"{label}.npz"), image=rgb, black=self.view_blacks[view])
        atomic_write_json(self.session.path("measurements", f"{label}.json"), {
            "view": view, "seam": sid, "captures": captures, "valid": False,
        })
        return None

    def _configure_view(
        self, view: dict[str, Any], locator: dict[str, Any], pattern: str, *, position_camera: bool = True,
        allow_focus_probe: bool = True,
    ) -> DenseEyeScorer:
        self.view_maps.clear()
        self.view_blacks.clear()
        self.view_refs.clear()
        name = self._prepare_view(
            view, locator, pattern, position_camera=position_camera, allow_focus_probe=allow_focus_probe,
        )
        return DenseEyeScorer(self.view_maps[name], self.layout, tone_curve=self.tone_by_view.get(name))

    def _widths_confirm(self, before: SeamReading, after: SeamReading) -> bool:
        if before.wide_score is None or after.wide_score is None:
            return True
        narrow = after.score - before.score
        wide = after.wide_score - before.wide_score
        floor = min(float(self.ctrl_cfg.get("min_score_improvement", 0.001)), self.verification_variation)
        if abs(narrow) <= max(floor, before.variation, after.variation):
            return abs(wide) <= max(floor, before.wide_variation, after.wide_variation)
        return narrow * wide > 0 and abs(wide) > max(floor, before.wide_variation, after.wide_variation)

    def _verifies(self, reading: SeamReading) -> bool:
        return reading.verifies(
            self.target, self.acceptance_tolerance, self.verification_variation, self.band_tolerance,
        )

    def _band_regressed(self, before: SeamReading, after: SeamReading) -> bool:
        current, proposed = before.band_peak(self.target), after.band_peak(self.target)
        if proposed <= self.band_tolerance:
            return False
        noise = before.band_variation + after.band_variation
        return proposed - noise > max(current, self.band_tolerance)

    def _tune_one(
        self, view: str, scorer: DenseEyeScorer, seam: dict[str, Any], limit: int, label: str,
        *, stop_on_invalid: bool = False, use_geometry: bool = True,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        sid = seam["id"]
        trial = SeamTrial(self.session, self.backend.get_helios_state, self._write)
        initial = self._reading(view, scorer, sid, f"{label}-initial")
        if initial is None:
            return {"status": "deferred", "reason": "invalid_initial_reading", "retry_measurement": True}, None
        gap = self.geometry.get(view, {}).get(sid) if use_geometry else None
        target = self.target
        floor = float(self.ctrl_cfg.get("min_score_improvement", 0.001))
        if gap is not None and abs(gap) > 0.04 and abs(initial.score - target) > max(floor, initial.variation, 0.005):
            if gap * (initial.score - target) > 0:
                retry = self._reading(view, scorer, sid, f"{label}-geometry-recheck")
                if retry is None or gap * (retry.score - target) > 0:
                    return {"status": "deferred", "reason": "geometry_disagreement", "gap": gap,
                            "retry_measurement": True}, None
                initial = retry
        if stop_on_invalid and max(initial.variation, initial.wide_variation) > self.verification_variation and (
            abs(initial.score - target) <= self.acceptance_tolerance + initial.variation
        ):
            return {"status": "deferred", "reason": "uncertain_near_target", "retry_measurement": True,
                    "initial_score": initial.score}, None
        values = [v for edge in get_seam_endpoints(trial.original, seam) for v in edge]
        bound = float(self.ctrl_cfg.get("endpoint_bound", 0.15))
        residual = float(self.ctrl_cfg.get("residual_bound", bound))
        low, high = max(-residual, -bound - min(values)), min(residual, bound - max(values))
        trial_count = 0
        invalid_trials = 0
        band_rejections = 0
        readings: dict[float | None, SeamReading] = {0.0: initial}

        def measure(offset: float | None) -> SeamReading | None:
            nonlocal trial_count, invalid_trials, band_rejections
            trial_count += 1
            trial.apply(offset_seam(trial.original, seam, offset))
            reading = self._reading(view, scorer, sid, f"{label}-try-{trial_count:03d}")
            if reading is None or not self._widths_confirm(initial, reading):
                invalid_trials += 1
                trial.apply(trial.original)
                return None
            if self._band_regressed(initial, reading):
                trial.apply(trial.original)
                band_rejections += 1
                return None
            readings[offset] = reading
            return reading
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
                acceptance_tolerance=self.acceptance_tolerance,
                verification_variation=self.verification_variation,
                stop_on_invalid=lambda: stop_on_invalid and invalid_trials > 0,
            )
            best = trial.original if not improved else offset_seam(trial.original, seam, offset)
            best_reading = readings[offset]
            if self.anchor_patch is not None and not (stop_on_invalid and invalid_trials):
                candidate = copy.deepcopy(trial.original)
                for rid, mid, side in seam["edges"]:
                    rdata = self.anchor_patch["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
                    fields = candidate["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
                    fields.update({side: rdata[side], side + "d": rdata[side + "d"]})
                if max(abs(v) for edge in get_seam_endpoints(candidate, seam) for v in edge) <= bound:
                    trial.apply(candidate)
                    anchor_reading = self._reading(view, scorer, sid, f"{label}-anchor")
                    if (anchor_reading and self._widths_confirm(initial, anchor_reading)
                            and not self._band_regressed(initial, anchor_reading)
                            and abs(best_reading.score - target) - abs(anchor_reading.score - target) > max(
                                floor, best_reading.variation, anchor_reading.variation,
                            )):
                        best, best_reading, improved = candidate, anchor_reading, True
                        offset = "anchor"
        finally:
            trial.recover()
        verified = self._verifies(best_reading)
        resolution = float(self.ctrl_cfg.get("min_power", 0.0025))
        at_limit = isinstance(offset, (int, float)) and (offset <= low + resolution or offset >= high - resolution)
        retry = not verified and (
            invalid_trials > 0 or max(best_reading.variation, best_reading.wide_variation) > self.verification_variation
            or (trial_count >= limit and not at_limit)
        )
        return {
            "status": "improved" if improved else "already_acceptable" if verified else "unchanged",
            "offset": offset, "trials": trial_count, "invalid_trials": invalid_trials,
            "band_rejections": band_rejections,
            "initial_score": initial.score, "score": best_reading.score, "verified": verified,
            "retry_measurement": retry,
        }, best if improved else None

    def _tune_with_retry(
        self, view: dict[str, Any], scorer: DenseEyeScorer, seam: dict[str, Any], limit: int, label: str,
        locator: dict[str, Any], pattern: str, *, apply: bool,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, DenseEyeScorer]:
        name, sid = str(view["name"]), seam["id"]
        original = snapshot_seams(self.backend.get_helios_state())
        result, best = self._tune_one(
            name, scorer, seam, limit, label, stop_on_invalid=self.live and self.retry_camera_shift,
        )
        if result.get("retry_measurement") and self.retry_camera_shift:
            point = [[seam["pos"] - 0.5, seam["start"] + seam["span"] / 2]]
            if seam["axis"] == "h":
                point = [point[0][::-1]]
            home = project_points(self.view_maps[name], point)
            shifted_candidate = None
            moved = False
            prior_best = best
            prior_setting = result.get("offset"), result.get("score"), result["status"]
            reference = best if best is not None else original
            retry: dict[str, Any] = {"status": "unavailable"}
            with self.backend.nearby_camera_pose() as moved:
                if moved:
                    try:
                        alternative = self._configure_view(view, locator, pattern, position_camera=False)
                        displacement = float(np.linalg.norm(project_points(self.view_maps[name], point) - home))
                        retry = {"status": "unusable", "displacement_pixels": displacement}
                        if sid in alternative.grids and 0.25 <= displacement <= float(
                            self.cam_cfg.get("retry_camera_max_pixels", 48)
                        ):
                            shifted_result, shifted_candidate = self._tune_one(
                                name, alternative, seam, limit, f"{label}-shifted", use_geometry=False,
                            )
                            retry.update(status="measured", shifted_search=shifted_result)
                            if shifted_candidate is not None:
                                retry["shifted_comparison"] = self._compare_in_view(
                                    name, alternative, sid, shifted_candidate, f"{label}-shifted-check",
                                    reference=reference,
                                )
                    except (CaptureConditionsChanged, UnstableCapture, FocusUnavailable) as exc:
                        retry.update(status="unusable", reason=str(exc))
            if moved:
                # The nudge context restores the physical camera even if registration or capture fails.
                scorer = self._configure_view(view, locator, pattern, position_camera=False)
                if shifted_candidate is not None and retry.get("shifted_comparison", {}).get("decision") == "candidate":
                    try:
                        home_comparison = self._compare_in_view(
                            name, scorer, sid, shifted_candidate, f"{label}-return-check", reference=reference,
                        )
                    except CaptureConditionsChanged:
                        home_comparison = {"decision": "unusable", "reason": "unstable_lighting"}
                    retry["return_comparison"] = home_comparison
                    if self._home_allows_shift(home_comparison):
                        best = shifted_candidate
                        result.update(
                            status="improved", score=home_comparison["candidate_score"],
                            offset=shifted_result.get("offset"), verified=home_comparison["candidate_verified"],
                        )
                        retry["status"] = "accepted_candidate"
                try:
                    if best is not None:
                        verified_home = self._compare_in_view(name, scorer, sid, best, f"{label}-final-home")
                        retry["final_home_comparison"] = verified_home
                        if retry["status"] == "accepted_candidate":
                            if self._home_allows_shift(verified_home):
                                result["verified"] = verified_home["candidate_verified"]
                            else:
                                best = prior_best
                                retry["status"] = "return_unusable"
                                result["offset"], result["score"], result["status"] = prior_setting
                                result["verified"] = False
                        elif verified_home["decision"] in {"current", "tie"}:
                            result.update(status="already_acceptable" if verified_home["current_verified"] else "unchanged",
                                          score=verified_home["current_score"], offset=0.0,
                                          verified=verified_home["current_verified"])
                            best = None
                        else:
                            result["verified"] = verified_home.get("candidate_verified", False)
                    else:
                        confirmed = self._reading(name, scorer, sid, f"{label}-final-home")
                        result["verified"] = bool(confirmed and self._verifies(confirmed))
                        if result["verified"]:
                            result.update(status="already_acceptable", score=confirmed.score)
                except CaptureConditionsChanged:
                    result["verified"] = False
                    if retry["status"] == "accepted_candidate":
                        best = prior_best
                        retry["status"] = "return_unusable"
                        result["offset"], result["score"], result["status"] = prior_setting
                    retry["final_home_comparison"] = {"decision": "unusable", "reason": "unstable_lighting"}
            result["camera_retry"] = retry
        if apply and best is not None:
            SeamTrial(self.session, self.backend.get_helios_state, self._write).accept(best)
        return result, best, scorer

    def _compare_in_view(
        self, name: str, scorer: DenseEyeScorer, sid: str, candidate: dict[str, Any], label: str,
        *, reference: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        trial = SeamTrial(self.session, self.backend.get_helios_state, self._write)
        try:
            if reference is not None:
                trial.apply(reference)
            before = self._reading(name, scorer, sid, f"{label}-current")
            if before is None:
                return {"decision": "unusable"}
            trial.apply(candidate)
            after = self._reading(name, scorer, sid, f"{label}-candidate")
        finally:
            trial.recover()
        if after is None:
            return {"decision": "unusable"}
        if not self._widths_confirm(before, after):
            return {"decision": "unusable", "reason": "widths_disagree_on_change"}
        target = float(self.ctrl_cfg.get("target_contrast", 0.0))
        margin = max(float(self.ctrl_cfg.get("min_score_improvement", 0.001)), before.variation, after.variation)
        improvement = abs(before.score - target) - abs(after.score - target)
        current_verified = self._verifies(before)
        candidate_verified = self._verifies(after)
        if current_verified != candidate_verified:
            # Allow a clearly measurable small move that crosses the acceptance threshold.
            margin = max(before.variation, after.variation)
        band_regression = self._band_regressed(before, after)
        decision = "candidate" if improvement > margin else "current" if improvement < -margin else "tie"
        return {
            "decision": "current" if band_regression else decision,
            "current_score": before.score, "candidate_score": after.score, "margin": margin,
            "current_verified": current_verified, "candidate_verified": candidate_verified,
            "band_regression": band_regression,
            "repeatable": max(before.variation, before.wide_variation, after.variation, after.wide_variation)
            <= self.verification_variation,
            "upper_regression": max(0.0, -improvement) + before.variation + after.variation,
        }

    def _home_allows_shift(self, comparison: dict[str, Any]) -> bool:
        """A shifted win may pass a repeatable home comparison with no meaningful regression."""
        if not comparison.get("repeatable"):
            return False
        if comparison["decision"] == "candidate":
            return True
        return comparison["decision"] == "tie" and comparison["upper_regression"] <= self.acceptance_tolerance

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

    def _review_overlay(self, name: str, seams: dict[str, dict[str, Any]], pending: dict[str, Any]) -> None:
        image = generate_uniform_pattern(self.layout["width"], self.layout["height"], (128,) * 3)
        draw = ImageDraw.Draw(image)
        target = float(self.ctrl_cfg.get("target_contrast", 0.0))
        for sid, (proposal, _) in pending.items():
            seam = seams[sid]
            p, start, end = seam["pos"], seam["start"], seam["start"] + seam["span"]
            line = (p, start, p, end) if seam["axis"] == "v" else (start, p, end, p)
            color = (240, 75, 65) if proposal.get("initial_score", target) > target else (75, 165, 255)
            draw.line(line, fill=color, width=3)
            draw.text((line[0] + 3, line[1] + 3), sid, fill="white", stroke_width=1, stroke_fill="black")
        path = self.session.path("captures", f"{name}-review.png")
        image.save(path)
        self.backend.show_pattern("review", path)

    def _review_candidate(
        self, seam: dict[str, Any], candidate: dict[str, Any],
    ) -> dict[str, Any]:
        """Copy only this seam's fields onto the latest wall settings."""
        current = snapshot_seams(self.backend.get_helios_state())
        for receiver, module, edge in seam["edges"]:
            target = current["dev"]["receivers"][receiver]["ldms"][module]["seams"]
            source = candidate["dev"]["receivers"][receiver]["ldms"][module]["seams"]
            target.update({edge: source[edge], edge + "d": source[edge + "d"]})
        return current

    def _review_view(
        self, view: dict[str, Any], locator: dict[str, Any], pattern: str,
        seams: dict[str, dict[str, Any]], pending: dict[str, tuple[dict[str, Any], dict[str, Any] | None]],
    ):
        """Yield decisions only after applying and verifying each approved change."""
        name = str(view["name"])
        skipped: set[str] = set()
        overrides: set[str] = set()
        assert self.review is not None
        try:
            while pending:
                self._review_overlay(name, seams, pending)
                command = self.review({
                    "stage": "seams", "view": name,
                    "proposals": {sid: result for sid, (result, _) in pending.items()},
                    "skipped": sorted(skipped),
                }).strip().split()
                action = command[0].lower() if command else "accept"
                sid = command[1] if len(command) > 1 else None
                if action == "skip" and sid in pending:
                    skipped.add(sid)
                elif action in {"accept", "skip", "stop"} and sid is None:
                    if action == "stop":
                        raise EmpressError("Operator stopped the review")
                    if action == "skip":
                        skipped.update(pending)
                    break
                elif action == "set" and sid in pending and len(command) == 3:
                    try:
                        offset = float(command[2])
                    except ValueError:
                        continue
                    current = snapshot_seams(self.backend.get_helios_state())
                    bound = float(self.ctrl_cfg.get("endpoint_bound", 0.15))
                    limits = get_seam_endpoints(current, seams[sid])
                    if not np.isfinite(offset) or any(abs(value + offset) > bound for edge in limits for value in edge):
                        continue
                    pending[sid] = ({**pending[sid][0], "offset": offset}, offset_seam(current, seams[sid], offset))
                    overrides.add(sid)
                    skipped.discard(sid)
                elif action == "show" and sid in pending and pending[sid][1] is not None:
                    trial = SeamTrial(self.session, self.backend.get_helios_state, self._write)
                    self._pattern_capture(name, pattern)
                    try:
                        self.review({"stage": "preview", "view": name, "seam": sid, "setting": "current"})
                        trial.apply(self._review_candidate(seams[sid], pending[sid][1]))
                        self.review({"stage": "preview", "view": name, "seam": sid, "setting": "candidate"})
                    finally:
                        trial.recover()
        finally:
            self.backend.show_pattern(pattern, self.session.path("patterns", f"{pattern}.png"))

        if skipped == set(pending):
            for sid, (result, _) in pending.items():
                yield sid, {**result, "status": "operator_skipped"}
            return
        scorer = self._configure_view(view, locator, pattern)
        for sid, (result, patch) in pending.items():
            if sid in skipped:
                yield sid, {**result, "status": "operator_skipped"}
                continue
            if patch is None:
                yield sid, result
                continue
            candidate = self._review_candidate(seams[sid], patch)
            for attempt in range(2):
                try:
                    comparison = self._compare_in_view(name, scorer, sid, candidate, f"{name}-{sid}-approved-{attempt}")
                    break
                except CaptureConditionsChanged:
                    self.tone_by_view.pop(name, None)
                    comparison = {"decision": "unusable"}
                    scorer = self._configure_view(view, locator, pattern)
            shifted_win = result.get("camera_retry", {}).get("status") == "accepted_candidate"
            accepted = (
                self._home_allows_shift(comparison) if shifted_win else comparison["decision"] == "candidate"
            ) or (sid in overrides and comparison["decision"] != "unusable")
            if accepted:
                SeamTrial(self.session, self.backend.get_helios_state, self._write).accept(candidate)
            status = "operator_override" if accepted and sid in overrides else "improved" if accepted else "deferred"
            yield sid, {**result, "status": status,
                        "verified": accepted and comparison.get("candidate_verified", False),
                        "review_verification": comparison}

    def _audit_view(
        self, view: dict[str, Any], locator: dict[str, Any], pattern: str,
    ) -> dict[str, Any]:
        """Score the same settled wall state across this view without a seam trial."""
        name = str(view["name"])
        frames = int(self.ctrl_cfg.get("capture_frames", 30))
        repeats = max(2, int(self.ctrl_cfg.get("repeats", 2)))
        lighting_limit = float(self.ctrl_cfg.get("max_brightness_drift", 0.05))
        for attempt in range(2):
            try:
                scorer = self._configure_view(view, locator, pattern, allow_focus_probe=False)
                captures = {sid: [] for sid in scorer.grids if sid not in self.exclude_seam_ids}
                for _ in range(repeats):
                    rgb = self._capture_clean(name, frames, brightness_limit=lighting_limit)
                    for sid in captures:
                        captures[sid].append(scorer.score(rgb, self.view_blacks[name], sid))
                break
            except (CaptureConditionsChanged, FocusUnavailable, UnstableCapture) as exc:
                self.tone_by_view.pop(name, None)
                if isinstance(exc, FocusUnavailable) or attempt:
                    return {"seams": {}, "error": str(exc)}
        records = {}
        for sid, scores in captures.items():
            reading = self._reading_from_captures(scores)
            if reading is None:
                reasons = sorted({row.get("reason", "unstable_repeats") for row in scores})
                bands, variation = self._band_samples(scores)
                peak = max(abs(value - self.target) for value in bands) if bands else 0.0
                detected = peak - variation > self.band_tolerance
                records[sid] = {"status": "band_detected" if detected else "unverified", "reasons": reasons,
                                "band_status": "band_detected" if detected else "unverified",
                                "bands": dict(zip(("center", "left", "right"), bands)) if bands else None,
                                "band_variation": variation}
                continue
            repeatable = max(reading.variation, reading.wide_variation) <= self.verification_variation
            peak = reading.band_peak(self.target)
            if peak - reading.band_variation > self.band_tolerance:
                band_status = "band_detected"
            elif peak + reading.band_variation <= self.band_tolerance:
                band_status = "clear"
            else:
                band_status = "unverified"
            if self._verifies(reading):
                status = "verified"
            elif repeatable and abs(reading.score - self.target) - reading.variation > self.acceptance_tolerance:
                status = "outside_tolerance"
            else:
                status = "band_detected" if band_status == "band_detected" else "unverified"
            records[sid] = {
                "status": status, "score": reading.score, "variation": reading.variation,
                "band_status": band_status, "band_variation": reading.band_variation,
                "bands": dict(zip(("center", "left", "right"), reading.bands)) if reading.bands else None,
            }
        return {"seams": records, "registration_id": self.view_maps[name]["registration_id"]}

    def _audit_wall(
        self, views: dict[str, dict[str, Any]], locator: dict[str, Any], pattern: str,
        coverage: dict[str, list[str]], label: str,
    ) -> dict[str, Any]:
        expected = read_json(self.session.path("expected.json"))
        if not patches_equal(expected, snapshot_seams(self.backend.get_helios_state())):
            raise EmpressError("External seam changes detected before final audit")
        records = {}
        for name, view in views.items():
            audit = self._audit_view(view, locator, pattern)
            for sid in coverage.get(name, []):
                if sid not in self.exclude_seam_ids:
                    audit["seams"].setdefault(sid, {"status": "unverified", "reasons": ["view_unavailable"]})
            records[name] = audit
        if not patches_equal(expected, snapshot_seams(self.backend.get_helios_state())):
            raise EmpressError("External seam changes detected during final audit")
        atomic_write_json(self.session.path(f"{label}.json"), records)
        return records

    def _clean_up_regressions(
        self, regressions: dict[str, list[str]], views: dict[str, dict[str, Any]],
        audit: dict[str, Any], seams: dict[str, dict[str, Any]], locator: dict[str, Any], pattern: str, limit: int,
    ) -> dict[str, Any]:
        """Try each regression once and preserve every audited view's result."""
        records = {}
        for sid, regressed_views in regressions.items():
            name = max(regressed_views, key=lambda view: abs(audit[view]["seams"][sid]["score"] - self.target))
            view = views[name]
            comparisons = {}
            try:
                scorer = self._configure_view(view, locator, pattern, allow_focus_probe=False)
                _, candidate, _ = self._tune_with_retry(
                    view, scorer, seams[sid], limit, f"cleanup-{name}-{sid}", locator, pattern, apply=False,
                )
                if candidate is None:
                    records[sid] = {"status": "kept_current"}
                    continue
                for other, other_view in views.items():
                    if sid not in audit[other]["seams"]:
                        continue
                    scorer = self._configure_view(other_view, locator, pattern, allow_focus_probe=False)
                    comparisons[other] = self._compare_in_view(
                        other, scorer, sid, candidate, f"cleanup-{name}-{sid}-{other}",
                    )
            except (CaptureConditionsChanged, FocusUnavailable, UnstableCapture) as exc:
                records[sid] = {"status": "unverified", "reason": str(exc)}
                continue
            accepted = comparisons[name]["decision"] == "candidate" and all(
                self._home_allows_shift(comparison) for comparison in comparisons.values()
            )
            if accepted:
                SeamTrial(self.session, self.backend.get_helios_state, self._write).accept(candidate)
            records[sid] = {"status": "improved" if accepted else "kept_current", "comparisons": comparisons}
        return records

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
            **({"review": True} if self.review else {}),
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
        deferred_views: dict[str, str] = {}
        for name, view in views.items():
            try:
                scorer = self._configure_view(view, locator, pattern)
            except (FocusUnavailable, UnstableCapture) as exc:
                deferred_views[name] = str(exc)
                self.session.event("view_deferred", view=name, reason=str(exc))
                continue
            pending: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {}
            pose_lost = False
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
                        result, candidate, scorer = self._tune_with_retry(
                            view, scorer, seams[sid], limit, f"{name}-{sid}-{attempt}", locator, pattern,
                            apply=self.review is None,
                        )
                        break
                    except CaptureConditionsChanged:
                        self.tone_by_view.pop(name, None)
                        result, candidate = {"status": "deferred", "reason": "unstable_lighting"}, None
                        try:
                            scorer = self._configure_view(view, locator, pattern)
                        except (FocusUnavailable, UnstableCapture) as exc:
                            deferred_views[name] = str(exc)
                            pose_lost = True
                            break
                    except (FocusUnavailable, UnstableCapture) as exc:
                        deferred_views[name] = str(exc)
                        result, candidate = {"status": "deferred", "reason": "camera_view_unverified"}, None
                        pose_lost = True
                        break
                if self.review and not pose_lost and (candidate is not None or result["status"] == "deferred"):
                    pending[sid] = ({"view": name, **result}, candidate)
                else:
                    results[sid] = {"view": name, **result}
                    atomic_write_json(key, checkpoint)
                if pose_lost:
                    break
            if pose_lost:
                continue

            self.session.event("view_overlap_seams", view=name)
            view_overlaps = overlaps.setdefault(name, {})
            for sid, entry in list(results.items()):
                if sid in self.exclude_seam_ids or sid in view_overlaps or entry["view"] == name:
                    continue
                if entry["status"] == "operator_override" and self.review is None:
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
                        proposal, candidate, scorer = self._tune_with_retry(
                            view, scorer, seams[sid], limit, f"{name}-{sid}-overlap-{attempt}", locator, pattern,
                            apply=False,
                        )
                        break
                    except CaptureConditionsChanged:
                        self.tone_by_view.pop(name, None)
                        proposal, candidate = {"status": "deferred", "reason": "unstable_lighting"}, None
                        try:
                            scorer = self._configure_view(view, locator, pattern)
                        except (FocusUnavailable, UnstableCapture) as exc:
                            deferred_views[name] = str(exc)
                            pose_lost = True
                            break
                    except (FocusUnavailable, UnstableCapture) as exc:
                        deferred_views[name] = str(exc)
                        proposal, candidate = {"status": "deferred", "reason": "camera_view_unverified"}, None
                        pose_lost = True
                        break
                if candidate is None:
                    view_overlaps[sid] = proposal
                    atomic_write_json(key, checkpoint)
                    if pose_lost:
                        break
                    continue

                comparisons = {}
                for check in [name, *other_views]:
                    for attempt in range(2):
                        try:
                            if check != name or attempt:
                                check_scorer = self._configure_view(views[check], locator, pattern)
                            else:
                                check_scorer = scorer
                            comparisons[check] = self._compare_in_view(
                                check, check_scorer, sid, candidate, f"{name}-{sid}-verify-{check}-{attempt}",
                            )
                            break
                        except (CaptureConditionsChanged, UnstableCapture, FocusUnavailable) as exc:
                            self.tone_by_view.pop(check, None)
                            comparisons[check] = {"decision": "unusable", "reason": str(exc)}
                decision = self._overlap_decision(
                    {check: comparison["decision"] for check, comparison in comparisons.items()}, name, primary,
                )
                entry = {"status": decision, "comparisons": comparisons}
                if self.review and (decision == "candidate" or decision == "disputed"):
                    pending[sid] = ({"view": name, **proposal, "comparisons": comparisons}, candidate)
                    continue
                if decision == "candidate":
                    SeamTrial(self.session, self.backend.get_helios_state, self._write).accept(candidate)
                    results[sid] = {"view": name, **proposal, "verified": all(
                        comparison.get("candidate_verified", False)
                        for comparison in comparisons.values() if comparison["decision"] != "unusable"
                    )}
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
            if pose_lost:
                continue
            if pending:
                for sid, result in self._review_view(view, locator, pattern, seams, pending):
                    if sid in results and "comparisons" in result:
                        view_overlaps[sid] = result
                        if result["status"] in {"improved", "operator_override"}:
                            results[sid] = result
                    else:
                        results[sid] = result
                    atomic_write_json(key, checkpoint)
            completed_views.append(name)

        covered = {sid for ids in coverage.values() for sid in ids}
        for sid in covered - results.keys() - self.exclude_seam_ids:
            results[sid] = {"status": "deferred", "reason": "no_verified_measurement"}
        audit = self._audit_wall(views, locator, pattern, coverage, "final-audit")
        regressions = {
            sid: [name for name, entry in audit.items()
                  if entry["seams"].get(sid, {}).get("status") == "outside_tolerance"]
            for sid, result in results.items()
            if result.get("verified") and result["status"] not in {"operator_skipped", "operator_override"}
        }
        regressions = {sid: names for sid, names in regressions.items() if names}
        cleanup = checkpoint.get("final_cleanup")
        if cleanup is None:
            cleanup = {}
            if regressions and self.review is None and self.ctrl_cfg.get("final_cleanup", True):
                # Persist the one-pass boundary before making any cleanup writes.
                checkpoint["final_cleanup"] = {}
                atomic_write_json(key, checkpoint)
                cleanup = self._clean_up_regressions(regressions, views, audit, seams, locator, pattern, limit)
                if any(row["status"] == "improved" for row in cleanup.values()):
                    audit = self._audit_wall(views, locator, pattern, coverage, "final-audit-after-cleanup")
            checkpoint["final_cleanup"] = cleanup
            atomic_write_json(key, checkpoint)
        audited = {}
        for view_audit in audit.values():
            for sid, row in view_audit["seams"].items():
                audited.setdefault(sid, []).append(row["status"])
        verified_final = {sid for sid, statuses in audited.items() if all(status == "verified" for status in statuses)}
        covered.update(audited)
        final_seams = snapshot_seams(self.backend.get_helios_state())
        atomic_write_json(self.session.path("automatic-eye-seams.json"), final_seams)
        summary = {
            "results": results,
            "overlaps": overlaps,
            "coverage_by_view": coverage,
            "final_audit": audit,
            "regressions_at_final_check": regressions,
            "final_cleanup": cleanup,
            "deferred_views": deferred_views,
            "acceptance": {"target": self.target, "tolerance": self.acceptance_tolerance,
                           "max_variation": self.verification_variation, "band_tolerance": self.band_tolerance},
            "review_queue": {
                "seams": sorted(sid for sid, result in results.items()
                                if sid not in verified_final and result["status"] != "operator_skipped"),
                "bands": {name: sorted(sid for sid, result in entry["seams"].items()
                                        if result.get("band_status") == "band_detected") for name, entry in audit.items()},
                "overlaps": {name: sorted(sid for sid, result in records.items()
                                          if result["status"] in {"deferred", "disputed"})
                             for name, records in overlaps.items()},
            },
            "covered_seams": sorted(covered),
            "uncovered_seams": sorted(set(seams) - covered),
            "disputed_seams": sorted({sid for records in overlaps.values() for sid, result in records.items()
                                      if result["status"] == "disputed"}),
            "solved_seams": sorted(verified_final),
            "excluded_seams": sorted(self.exclude_seam_ids),
        }
        atomic_write_json(self.session.path("summary.json"), summary)
        return summary
