"""Tenveo 4K USB capture (macOS AVFoundation) and optional USB UVC controls via uvc-util."""

from __future__ import annotations

import collections
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .session import EmpressError


def enumerate_avfoundation_video(ffmpeg: str = "ffmpeg") -> list[tuple[str, str]]:
    """Return [(index, name), ...] for all AVFoundation video devices."""
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True,
        text=True,
        timeout=10,
    )
    video_section = proc.stderr.split("AVFoundation audio devices:")[0]
    return re.findall(r"\[(\d+)\]\s+(.+?)\s*$", video_section, re.M)


def resolve_camera_index(device_name: str = "4K UVC Camera", ffmpeg: str = "ffmpeg") -> str:
    """Resolve exact AVFoundation numeric video index for device_name (never passes name:none)."""
    devices = enumerate_avfoundation_video(ffmpeg=ffmpeg)
    matches = [idx for idx, name in devices if name == device_name]
    if len(matches) != 1:
        raise EmpressError(
            f"Expected exactly one AVFoundation device named {device_name!r}, found {devices}"
        )
    return matches[0]


class UVCStream:
    """Continuous frame drainer with float64 frame averaging and motion guard."""

    def __init__(
        self,
        config: dict[str, Any],
        mode: str = "rgb",
        log_path: str | Path | None = None,
    ) -> None:
        if mode not in ("rgb", "green"):
            raise EmpressError(f"Unsupported capture mode: {mode}")
        self.config = config
        self.mode = mode
        self._cond = threading.Condition()
        self._sequence = 0
        self._request: dict[str, Any] | None = None
        self._error: str | None = None
        self._closed = False
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)

        ffmpeg = config.get("ffmpeg", "ffmpeg")
        device_name = config.get("device_name", "4K UVC Camera")
        index = resolve_camera_index(device_name=device_name, ffmpeg=ffmpeg)

        width = int(config["width"])
        height = int(config["height"])
        self.shape = (height, width, 3) if mode == "rgb" else (height, width)
        self._log_file = open(log_path, "ab") if log_path is not None else None

        filters = "format=rgb24" + (",extractplanes=g" if mode == "green" else "")
        out_pix_fmt = "rgb24" if mode == "rgb" else "gray"
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "avfoundation",
            "-pixel_format",
            config.get("pixel_format", "uyvy422"),
            "-framerate",
            str(config["fps"]),
            "-video_size",
            f"{width}x{height}",
            "-i",
            f"{index}:none",
            "-vf",
            filters,
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            out_pix_fmt,
            "pipe:1",
        ]

        try:
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
            self._stderr_thread.start()
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()

            warmup = int(config.get("warmup_frames", 30))
            timeout = float(config.get("timeout_seconds", 25.0))
            deadline = time.monotonic() + timeout
            with self._cond:
                while self._sequence < warmup:
                    if self._error:
                        raise EmpressError(self._error)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        tail = "; ".join(self._stderr_tail)
                        raise EmpressError(f"Camera warm-up timed out ({tail})")
                    self._cond.wait(remaining)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> "UVCStream":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for raw in self._proc.stderr:
                if self._log_file is not None:
                    self._log_file.write(raw)
                    self._log_file.flush()
                self._stderr_tail.append(raw.decode("utf-8", errors="replace").rstrip("\n"))
        except Exception:
            pass

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        frame_bytes = int(np.prod(self.shape))
        motion_guard = bool(self.config.get("motion_guard", True))
        try:
            while not self._closed:
                chunks = []
                remaining = frame_bytes
                while remaining > 0:
                    chunk = self._proc.stdout.read(remaining)
                    if not chunk:
                        tail = "; ".join(self._stderr_tail)
                        raise EmpressError(f"Camera stream ended mid-frame ({tail})")
                    chunks.append(chunk)
                    remaining -= len(chunk)

                frame = np.frombuffer(b"".join(chunks), np.uint8).reshape(self.shape)
                with self._cond:
                    self._sequence += 1
                    req = self._request
                    if req is not None:
                        if req["skip"] > 0:
                            req["skip"] -= 1
                        else:
                            req["sum"] += frame
                            req["count"] += 1
                            if motion_guard:
                                plane = frame[:, :, 1] if frame.ndim == 3 else frame
                                thumb = cv2.GaussianBlur(
                                    cv2.resize(plane, (192, 108), interpolation=cv2.INTER_AREA),
                                    (0, 0),
                                    1.0,
                                )
                                if req["first_thumb"] is None:
                                    req["first_thumb"] = thumb.copy()
                                delta = np.abs(thumb.astype(np.float32) - req["first_thumb"].astype(np.float32))
                                frac = float(np.mean(delta > 10.0))
                                req["motion_max"] = max(req["motion_max"], frac)
                            req["trace"].append(
                                {
                                    "received_monotonic": time.monotonic(),
                                    "mean": float(frame[::16, ::16].mean()),
                                }
                            )
                            if req["count"] == req["frames"]:
                                req["last_sequence"] = self._sequence
                                req["done"] = True
                                self._request = None
                    self._cond.notify_all()
        except Exception as exc:
            with self._cond:
                self._error = str(exc)
                self._cond.notify_all()

    def capture(self, frames: int) -> tuple[np.ndarray, dict[str, Any]]:
        """Average `frames` consecutive frames (after configured skip_frames) into float32."""
        if type(frames) is not int or not 0 < frames < 1000000:
            raise EmpressError(f"Invalid frame averaging count: {frames!r}")
        started = time.monotonic()
        timeout = float(self.config.get("timeout_seconds", 25.0))
        req: dict[str, Any] = {
            "sum": np.zeros(self.shape, dtype=np.float64),
            "skip": int(self.config.get("skip_frames", 12)),
            "count": 0,
            "frames": frames,
            "done": False,
            "first_thumb": None,
            "motion_max": 0.0,
            "trace": [],
        }
        with self._cond:
            if self._request is not None:
                raise EmpressError("Capture already in progress")
            req["first_sequence"] = self._sequence
            self._request = req
            try:
                while not req["done"]:
                    if self._error:
                        raise EmpressError(self._error)
                    remaining = timeout - (time.monotonic() - started)
                    if remaining <= 0:
                        raise EmpressError("Averaged capture timed out; partial frames discarded")
                    self._cond.wait(remaining)
            finally:
                if self._request is req:
                    self._request = None

        mean_img = (req["sum"] / float(frames)).astype(np.float32)
        meta = {
            "frames": req["count"],
            "first_sequence": req["first_sequence"],
            "last_sequence": req["last_sequence"],
            "seconds": time.monotonic() - started,
            "motion_max_fraction": req["motion_max"] if self.config.get("motion_guard", True) else None,
            "trace": req["trace"],
        }
        return mean_img, meta

    def close(self) -> None:
        self._closed = True
        if hasattr(self, "_proc"):
            if self._proc.stdout is not None and not self._proc.stdout.closed:
                try:
                    self._proc.stdout.close()
                except Exception:
                    pass
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
            if hasattr(self, "_thread"):
                self._thread.join(timeout=2)
            if hasattr(self, "_stderr_thread"):
                self._stderr_thread.join(timeout=1)
        if getattr(self, "_log_file", None) is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


class UVCController:
    """Optional USB UVC control/readback via uvc-util for Tenveo PTZ, zoom, focus, and exposure."""

    READABLE_CONTROLS = (
        "pan-tilt-abs",
        "zoom-abs",
        "focus-abs",
        "auto-focus",
        "auto-exposure-mode",
        "exposure-time-abs",
        "iris-abs",
        "gain",
        "brightness",
        "contrast",
        "saturation",
        "sharpness",
        "white-balance-temp",
        "auto-white-balance-temp",
    )

    def __init__(self, device_name: str = "4K UVC Camera", uvc_util_path: str | None = None) -> None:
        self.device_name = device_name
        local_bin = Path(__file__).resolve().parents[2] / "bin" / "uvc-util"
        resolved = uvc_util_path or shutil.which("uvc-util") or (str(local_bin) if local_bin.exists() else None)
        self.tool = resolved

    @property
    def available(self) -> bool:
        return self.tool is not None and shutil.which(self.tool) is not None

    def _call(self, *args: str) -> str:
        if not self.available:
            raise EmpressError(
                "uvc-util binary not found; configure camera.uvc_util or position camera manually"
            )
        try:
            proc = subprocess.run(
                [self.tool, "-N", self.device_name, *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise EmpressError(f"Cannot read or set UVC camera controls: {exc}") from exc
        if proc.returncode != 0:
            raise EmpressError(f"uvc-util {args} failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc.stdout.strip()

    def get(self, control: str) -> str:
        return self._call("-o", control)

    def set(self, control: str, value: Any, settle_seconds: float = 0.5) -> str:
        self._call("-s", f"{control}={value}")
        if settle_seconds > 0:
            time.sleep(settle_seconds)
        return self.get(control)

    def snapshot(self) -> dict[str, str]:
        if not self.available:
            return {"uvc_util": "unavailable"}
        out: dict[str, str] = {}
        for ctrl in self.READABLE_CONTROLS:
            try:
                out[ctrl] = self.get(ctrl)
            except EmpressError as exc:
                out[ctrl] = f"error: {exc}"
        return out

    @staticmethod
    def parse_pan_tilt(value: str) -> tuple[int, int]:
        fields = {key: int(number) for key, number in re.findall(r"(pan|tilt)\s*=\s*(-?\d+)", value)}
        if set(fields) != {"pan", "tilt"}:
            raise EmpressError(f"Cannot read camera pan and tilt: {value}")
        return fields["pan"], fields["tilt"]

    def pan_tilt(self) -> tuple[int, int]:
        return self.parse_pan_tilt(self.get("pan-tilt-abs"))

    def nearby_pan_tilt(self, current: tuple[int, int]) -> tuple[int, int] | None:
        properties = {}
        for line in self._call("-S", "pan-tilt-abs").splitlines():
            name, _, value = line.partition(":")
            if name.strip() in {"minimum", "maximum", "step-size"}:
                properties[name.strip()] = self.parse_pan_tilt(value)
        if not {"minimum", "maximum", "step-size"} <= properties.keys():
            return None
        for axis, step in enumerate(properties["step-size"]):
            if step <= 0:
                continue
            for delta in (step, -step):
                destination = list(current)
                destination[axis] += delta
                if all(lo <= x <= hi for lo, x, hi in zip(properties["minimum"], destination, properties["maximum"])):
                    return destination[0], destination[1]
        return None

    def set_pan_tilt(self, position: tuple[int, int]) -> None:
        pan, tilt = position
        actual = self.parse_pan_tilt(self.set("pan-tilt-abs", f"{{pan={pan},tilt={tilt}}}", settle_seconds=2.5))
        if actual != position:
            raise EmpressError(f"Camera pan/tilt read back {actual}, expected {position}")

    def find_sharp_focus(self) -> int:
        """Let autofocus settle at the current zoom, then lock the lens again."""
        self.set("auto-focus", "true")
        try:
            previous = None
            stable = 0
            for _ in range(10):
                value = int(self.get("focus-abs"))
                stable = stable + 1 if previous is not None and abs(value - previous) <= 1 else 0
                if stable >= 3:
                    return value
                previous = value
                time.sleep(0.35)
            raise EmpressError("Autofocus did not settle")
        finally:
            self.set("auto-focus", "false")

    def set_focus(self, value: int) -> None:
        actual = int(self.set("focus-abs", value))
        if actual != value:
            raise EmpressError(f"Focus readback {actual} differs from requested {value}")

    def lock_capture_controls(self, configured: dict[str, Any]) -> None:
        """Set configured controls after opening the stream and verify readable manual modes."""
        if not self.available and not configured:
            return
        requested = dict(configured)
        if self.available:
            observed = self.snapshot()
            for control, manual in (
                ("auto-focus", "false"),
                ("auto-exposure-mode", "1"),
                ("auto-white-balance-temp", "false"),
            ):
                actual = observed.get(control)
                if actual is not None and not actual.startswith("error:"):
                    requested[control] = manual
        for control, value in sorted(requested.items(), key=lambda item: not item[0].startswith("auto-")):
            expected = str(value).lower()
            actual = self.get(control).strip().lower()
            if actual != expected:
                actual = self.set(control, expected).strip().lower()
            if actual != expected:
                raise EmpressError(f"Camera control {control} read back {actual!r}, expected {expected!r}")

    def apply_view(self, ptz: dict[str, Any] | None) -> dict[str, str] | None:
        """Apply optional per-view pan/tilt, zoom, focus, or exposure settings via USB UVC."""
        if not ptz:
            return None
        if not self.available:
            raise EmpressError("View specifies ptz controls, but uvc-util is not installed")
        if "pan" in ptz and "tilt" in ptz:
            self.set("pan-tilt-abs", f"{{pan={int(ptz['pan'])},tilt={int(ptz['tilt'])}}}", settle_seconds=2.5)
        if "zoom" in ptz:
            self.set("zoom-abs", int(ptz["zoom"]), settle_seconds=4.0)
        if "focus" in ptz:
            self.set("auto-focus", "false", settle_seconds=0.3)
            self.set("focus-abs", int(ptz["focus"]), settle_seconds=1.5)
        if "exposure_time_abs" in ptz:
            self.set("auto-exposure-mode", 1, settle_seconds=0.3)
            self.set("exposure-time-abs", int(ptz["exposure_time_abs"]), settle_seconds=0.5)
        return self.snapshot()
