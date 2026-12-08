"""Unattended simulated-eye seam correction runner and live/synthetic backends."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from PIL import Image

from .camera import UVCController, UVCStream
from .canvas import build_canvas_transport
from .eye_scorer import (
    EyeScorer,
    bands_to_signed_channels,
    detect_occlusion,
    merge_view_scores,
    render_eye_overlay,
)
from .helios import HeliosClient, apply_patch, ensure_hdcp_none, save_baseline
from .layout import verify_inventory
from .patches import (
    SEAM_FIELDS,
    channel_definitions,
    channel_vector_to_patch,
    patch_to_channel_vector,
    patches_equal,
    snapshot_seams,
    zero_patch,
)
from .patterns import generate_pattern_pack
from .registration import register_locator, render_registration_overlay
from .session import EmpressError, Session, atomic_write_json, read_json
from .zero_crossing import ZeroCrossingController, compute_response_calibration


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
    ) -> None:
        self.session = session
        self.config = config
        self.layout = layout
        self.backend = backend
        self.live = bool(live)
        self.dry_run = bool(dry_run)
        self.anchor_patch = anchor_patch
        self.exclude_seam_ids = {str(s) for s in (exclude_seam_ids or ())}

        self.views = config.get("views") or [{"name": "main", "ptz": None}]
        self.ctrl_cfg = config["control"]
        self.cam_cfg = config["camera"]

        self.view_maps: dict[str, dict[str, Any]] = {}
        self.view_blacks: dict[str, np.ndarray] = {}
        self.view_refs: dict[str, np.ndarray] = {}
        self.view_scorers: dict[str, EyeScorer] = {}

    def _save_preview(self, path: Path, rgb: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)

    def _capture_clean(self, view_name: str, frames: int, check_occlusion: bool = True) -> np.ndarray:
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
            return rgb
        raise EmpressError(f"Persistent motion or occlusion on view {view_name!r}; aborting safely")

    def _register_views(self, locator_meta: dict[str, Any], measure_pattern_name: str) -> None:
        for view in self.views:
            self._prepare_view(view, locator_meta, measure_pattern_name)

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
        np.savez_compressed(self.session.path("captures", f"{vname}-black.npz"), mean=black_rgb)

        self.backend.show_pattern("locator", patterns_dir / "locator.png")
        loc_rgb = self._capture_clean(vname, frames, check_occlusion=False)
        np.savez_compressed(self.session.path("captures", f"{vname}-locator.npz"), mean=loc_rgb)
        self._save_preview(self.session.path("captures", f"{vname}-locator-preview.png"), loc_rgb)
        mapping = register_locator(loc_rgb, locator_meta, black_rgb=black_rgb)
        mapping["view_name"] = vname
        mapping["camera"] = self.backend.camera_snapshot()
        self.view_maps[vname] = mapping
        atomic_write_json(self.session.path("maps", f"{vname}.json"), mapping)

        overlay = render_registration_overlay(loc_rgb, mapping, self.layout)
        self._save_preview(self.session.path("maps", f"{vname}-overlay.png"), overlay)

        scorer = EyeScorer(mapping, self.layout)
        if not scorer.covered_seam_ids:
            raise EmpressError(f"View {vname!r} covers 0 seams inside its registered marker hull")
        self.view_scorers[vname] = scorer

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
            covered_seams=len(scorer.covered_seam_ids),
        )
        return vname

    def _measure_all_views(self, label: str, pattern_name: str = "gray160") -> dict[str, Any]:
        patterns_dir = self.session.path("patterns")
        frames = int(self.ctrl_cfg.get("capture_frames", 30))
        repeats = int(self.ctrl_cfg.get("repeats", 2))
        allow_h = bool(self.ctrl_cfg.get("allow_horizontal_gradient", False))

        per_repeat_views: list[list[dict[str, Any]]] = [[] for _ in range(repeats)]
        if len(self.views) == 1:
            vname = str(self.views[0]["name"])
            self.backend.show_pattern(pattern_name, patterns_dir / f"{pattern_name}.png")
            for rep in range(repeats):
                rgb = self._capture_clean(vname, frames, check_occlusion=True)
                sr = self.view_scorers[vname].score(rgb, black_rgb=self.view_blacks[vname])
                per_repeat_views[rep].append(sr)
                if rep == 0:
                    overlay = render_eye_overlay(rgb, self.view_maps[vname], self.layout, sr)
                    self._save_preview(self.session.path("captures", f"{label}-{vname}-eye.png"), overlay)
        else:
            for view in self.views:
                vname = str(view["name"])
                self.backend.apply_camera_view(view.get("ptz"))
                self.backend.show_pattern(pattern_name, patterns_dir / f"{pattern_name}.png")
                for rep in range(repeats):
                    rgb = self._capture_clean(vname, frames, check_occlusion=True)
                    sr = self.view_scorers[vname].score(rgb, black_rgb=self.view_blacks[vname])
                    per_repeat_views[rep].append(sr)
                    if rep == 0:
                        overlay = render_eye_overlay(rgb, self.view_maps[vname], self.layout, sr)
                        self._save_preview(self.session.path("captures", f"{label}-{vname}-eye.png"), overlay)

        repeat_merged = [merge_view_scores(vr_list, self.layout) for vr_list in per_repeat_views]
        overall = merge_view_scores([sr for vr_list in per_repeat_views for sr in vr_list], self.layout)

        repeat_channels = []
        repeat_valid = []
        for rm in repeat_merged:
            ch_err, ch_val, _ = bands_to_signed_channels(rm, self.layout, allow_horizontal_gradient=allow_h)
            repeat_channels.append(ch_err.tolist())
            repeat_valid.append(ch_val)

        err, valid, defs = bands_to_signed_channels(overall, self.layout, allow_horizontal_gradient=allow_h)
        combined_valid = valid & np.all(np.stack(repeat_valid, axis=0), axis=0)

        result = {
            "label": label,
            "pattern": pattern_name,
            "merged": overall,
            "signed_channels": err.tolist(),
            "repeat_channels": repeat_channels,
            "valid": combined_valid.tolist(),
            "channels": defs,
        }
        atomic_write_json(self.session.path("measurements", f"{label}.json"), result)
        return result

    def run(self, passes: int | None = None, resume: bool = False) -> dict[str, Any]:
        """Execute dry-run or full unattended closed-loop simulated-eye correction."""
        allow_h = bool(self.ctrl_cfg.get("allow_horizontal_gradient", False))
        endpoint_bound = float(self.ctrl_cfg.get("endpoint_bound", 0.15))
        residual_bound = float(self.ctrl_cfg.get("residual_bound", 0.15))
        initial_power = float(self.ctrl_cfg.get("initial_power", 0.04))
        min_power = float(self.ctrl_cfg.get("min_power", 0.0025))
        probe_amp = float(self.ctrl_cfg.get("probe_amp", 0.04))
        settle_s = float(self.ctrl_cfg.get("settle_seconds", 0.6))
        total_passes = int(passes if passes is not None else self.ctrl_cfg.get("passes", 12))
        measure_pattern = str(self.ctrl_cfg.get("measure_pattern", "gray160"))

        with self.session.lock():
            if self.live and not self.dry_run and not self.layout.get("ordering_verified"):
                raise EmpressError(
                    "layout.ordering_verified must be True before live closed-loop seam writes"
                )

            state = self.backend.get_helios_state()
            verify_inventory(self.layout, state)
            if self.live:
                self.backend.ensure_hdcp_none()

            if not self.session.path("baseline.json").exists():
                baseline_patch = self.backend.save_baseline(self.session, self.layout)
            else:
                baseline_patch = read_json(self.session.path("baseline.json"))

            zero = zero_patch(baseline_patch)
            anchor_patch = self.anchor_patch if self.anchor_patch is not None else zero
            anchor_vec = np.asarray(
                patch_to_channel_vector(anchor_patch, self.layout, allow_horizontal_gradient=allow_h),
                dtype=np.float64,
            )

            loc_json_path = self.session.path("patterns", "locator.json")
            if loc_json_path.exists() and read_json(loc_json_path).get("layout_hash") == self.layout["hash"]:
                locator_meta = read_json(loc_json_path)
            else:
                locator_meta = generate_pattern_pack(self.layout, self.session.path("patterns"))

            self._register_views(locator_meta, measure_pattern_name=measure_pattern)

            if self.dry_run:
                meas = self._measure_all_views("dry-run", pattern_name=measure_pattern)
                valid_mask = np.asarray(meas["valid"], dtype=bool)
                err = np.asarray(meas["signed_channels"], dtype=np.float64)
                ctrl = ZeroCrossingController.start(
                    err,
                    initial_power=initial_power,
                    response_sign=np.ones_like(err),
                    anchor=anchor_vec,
                    total_bound=endpoint_bound,
                    residual_bound=residual_bound,
                    min_power=min_power,
                    valid=valid_mask,
                )
                current = np.asarray(
                    patch_to_channel_vector(
                        snapshot_seams(self.backend.get_helios_state()),
                        self.layout,
                        allow_horizontal_gradient=allow_h,
                    ),
                    dtype=np.float64,
                )
                proposed, limited = ctrl.propose(current, active_mask=valid_mask)
                report = {
                    "mode": "dry_run",
                    "live_writes": 0,
                    "covered_seams": meas["merged"]["covered_seam_ids"],
                    "uncovered_seams": meas["merged"]["uncovered_seam_ids"],
                    "valid_seams": meas["merged"]["valid_seam_ids"],
                    "body_rms": meas["merged"]["body_rms"],
                    "endpoint_rms": meas["merged"]["endpoint_rms"],
                    "all_rms": meas["merged"]["all_rms"],
                    "proposed_next_positions": proposed.tolist(),
                    "limited_channels": np.flatnonzero(limited).tolist(),
                }
                atomic_write_json(self.session.path("dry-run-report.json"), report)
                self.session.event("dry_run_complete", all_rms=report["all_rms"])
                return report

            cal_path = self.session.path("response-calibration.json")
            ctrl_path = self.session.path("controller.json")
            defs = channel_definitions(self.layout, allow_horizontal_gradient=allow_h)

            if resume and cal_path.exists() and ctrl_path.exists():
                cal = read_json(cal_path)
                controller = ZeroCrossingController.from_dict(read_json(ctrl_path))
                completed = sorted(self.session.path("passes").glob("pass-*.json"))
                start_step = len(completed) + 1
                active_mask = np.asarray(cal["valid"], dtype=bool)
                self.session.event("resumed", next_pass=start_step)
            else:
                if not patches_equal(snapshot_seams(self.backend.get_helios_state()), anchor_patch):
                    self.backend.apply_patch(
                        self.session,
                        self.layout,
                        anchor_patch,
                        endpoint_bound=endpoint_bound,
                        live=self.live,
                        settle_seconds=settle_s,
                    )
                initial_meas = self._measure_all_views("cal-initial", pattern_name=measure_pattern)
                active_mask = np.asarray(initial_meas["valid"], dtype=bool)
                if self.exclude_seam_ids:
                    for k, ch in enumerate(defs):
                        if ch["seam_id"] in self.exclude_seam_ids:
                            active_mask[k] = False
                if not active_mask.any():
                    raise EmpressError("No valid covered channels available for calibration (after exclusions)")

                probe_const = np.zeros(len(defs), dtype=np.float64)
                probe_diff = np.zeros(len(defs), dtype=np.float64)
                for k, ch in enumerate(defs):
                    if active_mask[k]:
                        probe_const[k] = probe_amp
                        probe_diff[k] = -probe_amp if ch["end"] == 1 else probe_amp

                readings: dict[str, np.ndarray] = {}
                for tag, delta in (
                    ("const_pos", probe_const),
                    ("const_neg", -probe_const),
                    ("diff_pos", probe_diff),
                    ("diff_neg", -probe_diff),
                ):
                    p = channel_vector_to_patch(
                        zero,
                        np.clip(anchor_vec + delta, -endpoint_bound, endpoint_bound),
                        self.layout,
                        allow_horizontal_gradient=allow_h,
                    )
                    self.backend.apply_patch(
                        self.session,
                        self.layout,
                        p,
                        endpoint_bound=endpoint_bound,
                        live=self.live,
                        settle_seconds=settle_s,
                    )
                    m = self._measure_all_views(f"cal-{tag}", pattern_name=measure_pattern)
                    readings[tag] = np.asarray(m["signed_channels"], dtype=np.float64)

                self.backend.apply_patch(
                    self.session,
                    self.layout,
                    anchor_patch,
                    endpoint_bound=endpoint_bound,
                    live=self.live,
                    settle_seconds=settle_s,
                )
                cal = compute_response_calibration(
                    readings["const_pos"],
                    readings["const_neg"],
                    readings["diff_pos"],
                    readings["diff_neg"],
                    probe_amp=probe_amp,
                    channel_defs=defs,
                    active_mask=active_mask,
                )
                atomic_write_json(cal_path, cal)
                if not np.all(np.asarray(cal["valid"], dtype=bool)[active_mask]):
                    bad = np.flatnonzero(active_mask & ~np.asarray(cal["valid"], dtype=bool)).tolist()
                    raise EmpressError(f"Unverified optical response sign on channels: {bad}")

                controller = ZeroCrossingController.start(
                    initial_meas["signed_channels"],
                    initial_power=initial_power,
                    response_sign=cal["response_sign"],
                    anchor=anchor_vec,
                    total_bound=endpoint_bound,
                    residual_bound=residual_bound,
                    min_power=min_power,
                    valid=active_mask,
                )
                atomic_write_json(ctrl_path, controller.to_dict())
                start_step = 1
                self.session.event(
                    "calibration_complete",
                    active_channels=int(active_mask.sum()),
                    initial_rms=initial_meas["merged"]["all_rms"],
                )

            pass_records: list[dict[str, Any]] = [
                read_json(p) for p in sorted(self.session.path("passes").glob("pass-*.json"))
            ]
            for step in range(start_step, total_passes + 1):
                current_patch = snapshot_seams(self.backend.get_helios_state())
                current_vec = np.asarray(
                    patch_to_channel_vector(current_patch, self.layout, allow_horizontal_gradient=allow_h),
                    dtype=np.float64,
                )
                proposed_vec, limited = controller.propose(current_vec, active_mask=active_mask)
                next_patch = channel_vector_to_patch(
                    zero,
                    proposed_vec,
                    self.layout,
                    allow_horizontal_gradient=allow_h,
                )
                applied_patch = self.backend.apply_patch(
                    self.session,
                    self.layout,
                    next_patch,
                    endpoint_bound=endpoint_bound,
                    live=self.live,
                    settle_seconds=settle_s,
                )
                actual_vec = np.asarray(
                    patch_to_channel_vector(applied_patch, self.layout, allow_horizontal_gradient=allow_h),
                    dtype=np.float64,
                )
                meas = self._measure_all_views(f"pass-{step:02d}", pattern_name=measure_pattern)
                err = np.asarray(meas["signed_channels"], dtype=np.float64)
                obs_valid = active_mask & np.asarray(meas["valid"], dtype=bool)
                crossed, eff_valid = controller.observe(
                    err,
                    valid=obs_valid,
                    repeats=meas["repeat_channels"],
                )
                uncertain = np.flatnonzero(obs_valid & ~eff_valid).tolist()

                record = {
                    "step": step,
                    "current": current_vec.tolist(),
                    "proposed": proposed_vec.tolist(),
                    "actual": actual_vec.tolist(),
                    "limited_channels": np.flatnonzero(limited).tolist(),
                    "signed_errors": err.tolist(),
                    "valid": eff_valid.tolist(),
                    "crossed": crossed.tolist(),
                    "uncertain_channels": uncertain,
                    "body_rms": meas["merged"]["body_rms"],
                    "endpoint_rms": meas["merged"]["endpoint_rms"],
                    "all_rms": meas["merged"]["all_rms"],
                    "controller": controller.to_dict(),
                }
                atomic_write_json(self.session.path("passes", f"pass-{step:02d}.json"), record)
                atomic_write_json(ctrl_path, controller.to_dict())
                atomic_write_json(self.session.path("automatic-eye-seams.json"), applied_patch)
                pass_records.append(record)

                self.session.event(
                    "pass_complete",
                    step=step,
                    all_rms=record["all_rms"],
                    body_rms=record["body_rms"],
                    endpoint_rms=record["endpoint_rms"],
                    crossings=int(crossed.sum()),
                    uncertain=len(uncertain),
                )
                if controller.converged(active_mask=active_mask):
                    self.session.event("converged", step=step, all_rms=record["all_rms"])
                    break

            final_seams = snapshot_seams(self.backend.get_helios_state())
            atomic_write_json(self.session.path("automatic-eye-seams.json"), final_seams)
            summary = {
                "passes_completed": len(pass_records),
                "initial_all_rms": read_json(self.session.path("measurements", "cal-initial.json"))["merged"]["all_rms"],
                "final_all_rms": pass_records[-1]["all_rms"] if pass_records else None,
                "final_body_rms": pass_records[-1]["body_rms"] if pass_records else None,
                "final_endpoint_rms": pass_records[-1]["endpoint_rms"] if pass_records else None,
                "total_crossings": int(controller.crossings.sum()),
                "active_channels": int(active_mask.sum()),
                "covered_seams": sorted({sid for sc in self.view_scorers.values() for sid in sc.covered_seam_ids}),
                "solved_seams": sorted({ch["seam_id"] for k, ch in enumerate(defs) if active_mask[k]}),
                "excluded_seams": sorted(self.exclude_seam_ids),
            }
            atomic_write_json(self.session.path("summary.json"), summary)
            return summary
