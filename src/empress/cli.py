"""Unified CLI for supervised checks, dry-runs, and unattended simulated-eye correction."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .broadcaster import serve_forever
from .camera import UVCController, UVCStream, enumerate_avfoundation_video
from .canvas import build_canvas_transport
from .eye_scorer import DenseEyeScorer, EyeScorer, bands_to_signed_channels, render_eye_overlay
from .helios import HeliosClient, apply_patch, ensure_hdcp_none, inspect_hdmi_hdcp, save_baseline
from .layout import candidate_layout_from_helios, normalize_layout, verify_inventory
from .patches import patches_equal, snapshot_seams
from .patterns import generate_pattern_pack
from .registration import register_locator, render_registration_overlay
from .runner import LiveBackend, SyntheticBackend, UnattendedEyeRunner
from .session import EmpressError, Session, atomic_write_json, read_json


def _load_image(path: str | Path) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npz":
        with np.load(p) as capture:
            return capture["mean" if "mean" in capture else "image"]
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)


def _emit(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


def _require_live(args: argparse.Namespace) -> None:
    if not getattr(args, "live", False):
        raise EmpressError("This hardware command requires explicit --live")


def cmd_discover(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    with HeliosClient.from_config(cfg) as client:
        state = client.get_state()
        hdcp = ensure_hdcp_none(client) if args.set_hdcp_none else inspect_hdmi_hdcp(state)
    atomic_write_json(args.output, state)
    out: dict[str, Any] = {
        "state_saved": str(args.output),
        "receivers": len(state.get("dev", {}).get("receivers", {})),
        "hdmi_hdcp": hdcp,
        "display": state.get("dev", {}).get("display", {}),
    }
    if args.candidate_layout:
        layout = candidate_layout_from_helios(state)
        atomic_write_json(args.candidate_layout, layout)
        out["candidate_layout"] = str(args.candidate_layout)
        out["wall_dimensions"] = f"{layout['width']}x{layout['height']}"
        out["seams"] = len(layout["seams"])
        out["ordering_verified"] = layout["ordering_verified"]
    _emit(out)


def cmd_check_camera(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    devices = enumerate_avfoundation_video(cfg["camera"].get("ffmpeg", "ffmpeg"))
    uvc = UVCController(
        device_name=cfg["camera"].get("device_name", "4K UVC Camera"),
        uvc_util_path=cfg["camera"].get("uvc_util"),
    )
    with UVCStream(cfg["camera"], mode="rgb", log_path=out_dir / "camera.log") as stream:
        rgb, meta = stream.capture(args.frames)
    preview = out_dir / "preview.png"
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(preview)
    np.savez_compressed(out_dir / "mean.npz", mean=rgb)
    _emit(
        {
            "avfoundation_video_devices": devices,
            "preview": str(preview),
            "shape": list(rgb.shape),
            "mean_rgb": rgb.mean(axis=(0, 1)).tolist(),
            "acquisition": meta,
            "uvc_controls": uvc.snapshot(),
        }
    )


def cmd_make_patterns(args: argparse.Namespace) -> None:
    layout = normalize_layout(read_json(args.layout))
    meta = generate_pattern_pack(
        layout,
        args.output_dir,
        cell_px=args.cell_px,
        step=args.step,
        level=args.level,
    )
    _emit(
        {
            "output_dir": str(args.output_dir),
            "width": meta["width"],
            "height": meta["height"],
            "marker_count": len(meta["markers"]),
            "marker_size": meta["marker_size"],
            "step": meta["step"],
            "layout_hash": meta["layout_hash"],
        }
    )


def cmd_show(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    if cfg["canvas"].get("mode") == "still":
        with HeliosClient.from_config(cfg) as client:
            res = build_canvas_transport(cfg, helios_client=client).show(args.image)
    else:
        res = build_canvas_transport(cfg).show(args.image)
    _emit(res)


def cmd_register(args: argparse.Namespace) -> None:
    pattern = read_json(args.pattern_json)
    loc_rgb = _load_image(args.locator_image)
    black_rgb = _load_image(args.black_image) if args.black_image else None
    mapping = register_locator(loc_rgb, pattern, black_rgb=black_rgb, max_error=args.max_error)
    atomic_write_json(args.output, mapping)
    if args.overlay and args.layout:
        layout = normalize_layout(read_json(args.layout))
        vis = render_registration_overlay(loc_rgb, mapping, layout)
        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(vis).save(args.overlay)
    _emit(
        {
            "output": str(args.output),
            "kind": mapping["kind"],
            "markers": len(mapping["marker_ids"]),
            "rejected_markers": len(mapping["rejected_marker_ids"]),
            "max_error": mapping["max_error"],
            "loo_max_error": mapping["loo_max_error"],
        }
    )


def cmd_measure_eye(args: argparse.Namespace) -> None:
    layout = normalize_layout(read_json(args.layout))
    mapping = read_json(args.map)
    rgb = _load_image(args.image)
    black_rgb = _load_image(args.black_image) if args.black_image else None
    if black_rgb is None and Path(args.image).suffix == ".npz":
        with np.load(args.image) as capture:
            if "black" in capture:
                black_rgb = capture["black"]
    if args.dense:
        if args.overlay:
            raise EmpressError("--overlay is available with the original scorer")
        if black_rgb is None:
            raise EmpressError("Dense replay requires --black-image or a trial capture containing black")
        tone = read_json(args.tone_curve) if args.tone_curve else None
        scorer = DenseEyeScorer(mapping, layout, tone_curve=tone)
        result = {
            "seams": {seam["id"]: scorer.score(rgb, black_rgb, seam["id"]) for seam in layout["seams"]},
            "output": str(args.output),
        }
        atomic_write_json(args.output, result)
        _emit({"output": str(args.output), "valid_seams": sum(s["valid"] for s in result["seams"].values())})
        return
    if args.tone_curve:
        raise EmpressError("--tone-curve requires --dense")
    scorer = EyeScorer(mapping, layout)
    score_res = scorer.score(rgb, black_rgb=black_rgb)
    err, valid, defs = bands_to_signed_channels(score_res, layout)
    out = {
        **score_res,
        "signed_channels": err.tolist(),
        "valid_channels": valid.tolist(),
        "channels": defs,
    }
    atomic_write_json(args.output, out)
    if args.overlay:
        vis = render_eye_overlay(rgb, mapping, layout, score_res)
        Path(args.overlay).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(vis).save(args.overlay)
    _emit(
        {
            "output": str(args.output),
            "covered_seams": len(score_res["covered_seam_ids"]),
            "uncovered_seams": len(score_res["uncovered_seam_ids"]),
            "valid_seams": len(score_res["valid_seam_ids"]),
            "body_rms": score_res["body_rms"],
            "endpoint_rms": score_res["endpoint_rms"],
            "all_rms": score_res["all_rms"],
        }
    )


def _review_prompt(report: dict[str, Any]) -> str:
    """One focus decision and one proposal review per view, on the operator terminal."""
    stage = report["stage"]
    if stage == "focus":
        print(f"Focus candidates for {report['view']}", file=sys.stderr)
        for option in report["options"]:
            if option["valid"]:
                print(f"  {option['focus']}: texture {option['texture']:.4f}, "
                      f"probe response {option['signal']:+.4f}", file=sys.stderr)
        print(f"Selected focus {report['selected']}. Enter to accept, a tested focus to override, or skip.",
              file=sys.stderr)
    elif stage == "preview":
        print(f"Seam {report['seam']}, {report['setting']} setting is on the wall. Press Enter.",
              file=sys.stderr)
    else:
        print(f"Seam proposals for {report['view']}", file=sys.stderr)
        for sid, result in report["proposals"].items():
            print(f"  {sid}: {result.get('initial_score', 0):+.4f} → {result.get('score', 0):+.4f}"
                  f" (offset {result.get('offset')}, {result.get('comparisons', {})})", file=sys.stderr)
        print("Enter to accept, 'skip' to decline all, 'skip ID', 'show ID', 'set ID OFFSET', or 'stop'.",
              file=sys.stderr)
    try:
        return input()
    except EOFError as exc:
        raise EmpressError("Review requires an operator terminal") from exc


def _run_runner(args: argparse.Namespace, dry_run: bool) -> None:
    if not args.live and not args.synthetic:
        raise EmpressError("Specify either --live or --synthetic")
    if args.live and args.synthetic:
        raise EmpressError("Choose only one of --live or --synthetic")
    cfg = read_json(args.config)
    review = bool(getattr(args, "review", False))
    if review and not sys.stdin.isatty():
        raise EmpressError("--review requires an interactive terminal")
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    anchor_patch = read_json(args.anchor_patch) if getattr(args, "anchor_patch", None) else None
    exclude_seam_ids: set[str] = set()
    for p in getattr(args, "exclude_seams_from", []) or []:
        data = read_json(p)
        exclude_seam_ids.update(str(s) for s in (data.get("solved_seams") or data.get("covered_seams") or []))

    backend = LiveBackend(cfg, session) if args.live else SyntheticBackend(layout)
    try:
        runner = UnattendedEyeRunner(
            session=session,
            config=cfg,
            layout=layout,
            backend=backend,
            live=bool(args.live),
            dry_run=dry_run,
            anchor_patch=anchor_patch,
            exclude_seam_ids=exclude_seam_ids,
            only_seam_ids=set(getattr(args, "only_seam", []) or []),
            review=_review_prompt if review else None,
        )
        res = runner.run(passes=getattr(args, "passes", None), resume=getattr(args, "resume", False))
        _emit(res)
    finally:
        backend.close()


def cmd_dry_run(args: argparse.Namespace) -> None:
    _run_runner(args, dry_run=True)


def cmd_run_eye(args: argparse.Namespace) -> None:
    _run_runner(args, dry_run=False)


def cmd_baseline(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    with HeliosClient.from_config(cfg) as client:
        patch = save_baseline(session, client, layout)
    _emit({"baseline": str(session.path("baseline.json")), "receivers": len(patch["dev"]["receivers"])})


def cmd_apply(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    patch = read_json(args.patch)
    with HeliosClient.from_config(cfg) as client:
        applied = apply_patch(
            session,
            client,
            layout,
            patch,
            endpoint_bound=float(cfg["control"].get("endpoint_bound", 0.15)),
            live=True,
            settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
        )
    _emit({"applied": True, "receivers": len(applied["dev"]["receivers"])})


def cmd_restore_baseline(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    layout = normalize_layout(read_json(args.layout))
    session = Session(args.session)
    baseline = read_json(session.path("baseline.json"))
    with HeliosClient.from_config(cfg) as client:
        apply_patch(
            session,
            client,
            layout,
            baseline,
            endpoint_bound=float(cfg["control"].get("endpoint_bound", 0.15)),
            live=True,
            settle_seconds=float(cfg["control"].get("settle_seconds", 0.6)),
        )
    _emit({"restored_baseline": str(session.path("baseline.json"))})


def cmd_serve_canvas(args: argparse.Namespace) -> None:
    token = os.environ.get(args.token_env)
    allow_renderers = args.allow_renderer or ["192.168.0.3"]
    serve_forever(
        bind=args.bind,
        port=args.port,
        token=token,
        allow_renderers=allow_renderers,
        allow_controllers=args.allow_controller,
    )


def cmd_ptz(args: argparse.Namespace) -> None:
    _require_live(args)
    cfg = read_json(args.config)
    cam_cfg = cfg["camera"]
    uvc = UVCController(
        device_name=cam_cfg.get("device_name", "4K UVC Camera"),
        uvc_util_path=cam_cfg.get("uvc_util"),
    )
    if args.pan is not None or args.tilt is not None:
        cur_pt = uvc.get("pan-tilt-abs")
        import re

        parsed = {k: int(v) for k, v in re.findall(r"(pan|tilt)=(-?\d+)", cur_pt)}
        if "pan" not in parsed or "tilt" not in parsed:
            raise EmpressError(f"Unable to parse current pan-tilt-abs: {cur_pt!r}")
        pan = int(args.pan) if args.pan is not None else parsed["pan"]
        tilt = int(args.tilt) if args.tilt is not None else parsed["tilt"]
        uvc.set("pan-tilt-abs", f"{{pan={pan},tilt={tilt}}}", settle_seconds=2.5)
    if args.zoom is not None:
        uvc.set("zoom-abs", int(args.zoom), settle_seconds=4.0)
    if args.auto_focus is not None:
        uvc.set("auto-focus", args.auto_focus.lower(), settle_seconds=0.5)
    if args.focus is not None:
        uvc.set("auto-focus", "false", settle_seconds=0.3)
        uvc.set("focus-abs", int(args.focus), settle_seconds=1.5)
    if args.auto_exposure is not None:
        uvc.set("auto-exposure-mode", int(args.auto_exposure), settle_seconds=0.3)
    if args.exposure is not None:
        uvc.set("exposure-time-abs", int(args.exposure), settle_seconds=0.5)
    for item in args.set_control:
        if "=" not in item:
            raise EmpressError(f"--set expects key=value, got {item!r}")
        k, v = item.split("=", 1)
        uvc.set(k, v, settle_seconds=0.5)
    _emit(uvc.snapshot())


def cmd_probe_ldm(args: argparse.Namespace) -> None:
    _require_live(args)
    if args.side not in ("l", "r", "t", "b"):
        raise EmpressError("--side must be l, r, t, or b")
    cfg = read_json(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with HeliosClient.from_config(cfg) as client:
        before_state = client.get_state()
        before = snapshot_seams(before_state)
        receivers = before["dev"]["receivers"]
        if args.receiver not in receivers:
            raise EmpressError(f"Unknown receiver {args.receiver!r}")
        ldms = receivers[args.receiver]["ldms"]
        if args.ldm not in ldms:
            raise EmpressError(f"Unknown LDM {args.ldm!r} on receiver {args.receiver}")

        probe = copy.deepcopy(before)
        cur_val = float(probe["dev"]["receivers"][args.receiver]["ldms"][args.ldm]["seams"][args.side])
        probe["dev"]["receivers"][args.receiver]["ldms"][args.ldm]["seams"][args.side] = round(cur_val + args.delta, 5)
        try:
            client.set_state(probe)
            client.set_state({"dev": {"display": {"seamsShow": "default"}}})
            time.sleep(args.hold)
            with UVCStream(cfg["camera"], mode="rgb", log_path=out_dir / "camera.log") as stream:
                rgb, meta = stream.capture(10)
            tag = args.receiver.replace(":", "")[-6:]
            preview_path = out_dir / f"probe-{tag}-m{args.ldm}-{args.side}.png"
            Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(preview_path)
        finally:
            client.set_state(before)
            time.sleep(0.3)
            restored = snapshot_seams(client.get_state())
            if not patches_equal(restored, before):
                raise EmpressError("Failed to restore HELIOS seams after probe-ldm!")
    _emit(
        {
            "preview": str(preview_path),
            "receiver": args.receiver,
            "ldm": args.ldm,
            "side": args.side,
            "delta": args.delta,
            "restored": True,
            "acquisition": meta,
        }
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="empress", description="Empress LED wall seam correction CLI")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("discover", help="Read HELIOS inventory and optionally check/set HDCP=none")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--candidate-layout")
    p.add_argument("--set-hdcp-none", action="store_true")
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_discover)

    p = sub.add_parser("check-camera", help="Capture preview frame and inspect USB camera controls")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--frames", type=int, default=15)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_check_camera)

    p = sub.add_parser("make-patterns", help="Generate native-resolution ArUco locator and measurement PNGs")
    p.add_argument("--layout", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--cell-px", type=int, default=3)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--level", type=int, default=160)
    p.set_defaults(func=cmd_make_patterns)

    p = sub.add_parser("show", help="Display a PNG on the wall via RemoteCanvas or StillStore")
    p.add_argument("--config", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_show)

    p = sub.add_parser("register", help="Register locator capture and emit wall-to-camera mapping")
    p.add_argument("--locator-image", required=True)
    p.add_argument("--pattern-json", required=True)
    p.add_argument("--black-image")
    p.add_argument("--layout")
    p.add_argument("--max-error", type=float, default=3.0)
    p.add_argument("--output", required=True)
    p.add_argument("--overlay")
    p.set_defaults(func=cmd_register)

    p = sub.add_parser("measure-eye", help="Measure simulated-eye signed seam contrasts on a captured image")
    p.add_argument("--image", required=True)
    p.add_argument("--map", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--black-image")
    p.add_argument("--output", required=True)
    p.add_argument("--overlay")
    p.add_argument("--dense", action="store_true", help="Replay with the live two-width scorer")
    p.add_argument("--tone-curve", help="Optional live tone calibration JSON for dense replay")
    p.set_defaults(func=cmd_measure_eye)

    p = sub.add_parser("dry-run", help="Register + measure simulated eye + preview step with zero HELIOS writes")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--anchor-patch")
    p.add_argument("--live", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(func=cmd_dry_run)

    p = sub.add_parser("run-eye", help="Run automatic or operator-reviewed seam correction")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--anchor-patch")
    p.add_argument("--exclude-seams-from", action="append", default=[])
    p.add_argument("--max-trials", "--passes", dest="passes", type=int, default=None,
                   help="Maximum trial settings per seam search")
    p.add_argument("--only-seam", action="append", default=[], metavar="ID",
                   help="Restrict seam writes to this seam ID; repeat for multiple seams")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--review", action="store_true", help="Review focus and correction proposals at each view")
    p.add_argument("--live", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(func=cmd_run_eye)

    p = sub.add_parser("baseline", help="Save immutable HELIOS arrival baseline for a session")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("apply", help="Apply a validated seam patch to HELIOS with readback verification")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--patch", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("restore-baseline", help="Restore the session baseline seam patch to HELIOS")
    p.add_argument("--session", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--layout", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_restore_baseline)

    p = sub.add_parser(
        "serve-canvas",
        help="Host HDMI pattern broadcaster on this Mac for the Windows browser (e.g. 192.168.0.3)",
    )
    p.add_argument("--bind", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument(
        "--allow-renderer",
        action="append",
        default=[],
        help="Allowlisted Windows browser IP (default 192.168.0.3; repeatable)",
    )
    p.add_argument("--allow-controller", action="append", default=[])
    p.add_argument("--token-env", default="EMPRESS_CANVAS_TOKEN")
    p.set_defaults(func=cmd_serve_canvas)

    p = sub.add_parser("ptz", help="Inspect or adjust Tenveo USB UVC controls (pan/tilt/zoom/focus/exposure)")
    p.add_argument("--config", required=True)
    p.add_argument("--pan", type=int, default=None)
    p.add_argument("--tilt", type=int, default=None)
    p.add_argument("--zoom", type=int, default=None)
    p.add_argument("--focus", type=int, default=None)
    p.add_argument("--auto-focus", default=None)
    p.add_argument("--exposure", type=int, default=None)
    p.add_argument("--auto-exposure", type=int, default=None)
    p.add_argument("--set", dest="set_control", action="append", default=[])
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_ptz)

    p = sub.add_parser("probe-ldm", help="Temporarily pulse one LDM seam edge, capture preview, and restore")
    p.add_argument("--config", required=True)
    p.add_argument("--receiver", required=True)
    p.add_argument("--ldm", required=True)
    p.add_argument("--side", required=True, choices=["l", "r", "t", "b"])
    p.add_argument("--delta", type=float, default=0.12)
    p.add_argument("--hold", type=float, default=0.8)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--live", action="store_true")
    p.set_defaults(func=cmd_probe_ldm)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except EmpressError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
