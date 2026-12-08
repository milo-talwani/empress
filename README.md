# Empress

Clean, self-contained LED wall seam-correction toolkit targeting:
- **HELIOS** processor at `192.168.0.51` (WebSocket JSON-RPC + Still Store fallback)
- **Tenveo 4K USB camera** via macOS AVFoundation (`4K UVC Camera` numeric index lookup + optional `uvc-util` USB UVC controls)
- **Mac-hosted HDMI pattern broadcaster** (`empress serve-canvas`, e.g. `192.168.0.250:8770`) viewed in fullscreen Chrome/Edge on the Windows HDMI laptop (`192.168.0.3`) — no SSH or Python install required on Windows.

The runner starts from the current HELIOS settings and tunes one seam at a time with repeated optical measurements. It scans camera views in configuration order. New seams in each view are handled before seams that overlap earlier views. Overlap decisions compare the same candidate settings from both positions.

## Quick Start

```sh
# 1. Run offline synthetic verification suite (no lab hardware touched)
.venv/bin/python -m unittest discover -s tests -v

# 2. Start the pattern broadcaster on this Mac (leave running in a terminal tab)
.venv/bin/empress serve-canvas --allow-renderer 192.168.0.3
# Then on the Windows HDMI machine (192.168.0.3):
#   - Set HDMI display scaling to 100% at native resolution
#   - Open http://192.168.0.250:8770 in Chrome/Edge on the HDMI monitor
#   - Click "Fullscreen on HDMI display"

# 3. Discover HELIOS inventory & check/set HDMI HDCP=none (when ready for live check)
.venv/bin/empress discover --config config/example.json --output session/state.json --candidate-layout session/layout.json --set-hdcp-none --live

# 4. Check Tenveo USB camera capture
.venv/bin/empress check-camera --config config/example.json --output-dir session/cam-check --live

# 5. Generate native-resolution patterns & visually verify physical module ordering
.venv/bin/empress make-patterns --layout session/layout.json --output-dir session/patterns
.venv/bin/empress show --config config/example.json --image session/patterns/module_verify.png --live

# 6. Supervised dry-run (no HELIOS seam writes)
.venv/bin/empress dry-run --session session/dry01 --config config/example.json --layout session/layout.json --live

# 7. Unattended simulated-eye run (requires ordering_verified: true in session/layout.json)
.venv/bin/empress run-eye --session session/eye01 --config config/example.json --layout session/layout.json --live
```


## Pilot a live run

Use a fresh session and pass `--only-seam ID --max-trials 6` to limit the first run to one seam.
You can repeat `--only-seam` for additional seams. The dry run displays patterns and reports
coverage and signed scores without writing seam settings. Live results and overlap comparisons are
recorded in `summary.json`, and repeated measurements are saved under `measurements/`.

The default target is zero contrast. Use `control.target_contrast` only after validating another target
against seams that look correct on your wall. An optional `control.primary_view` names a camera pose
to use when reliable overlapping views favor different settings. Use distinct names for poses.

On cameras with USB controls, configure optional `camera.capture_controls` using the UVC control
names for gain and other manual values. Per-view `ptz` settings can override focus,
`exposure_time_abs`, gain, and `white_balance_temp`. The camera settings are checked after opening
the stream. Resume with the same layout, view settings, and seam selection. Start a new session
when switching from the prior pass-based workflow.

## Automatic focus and operator review

`run-eye --live` automatically tests nearby focus settings at each new view when
`camera.auto_defocus` is enabled. It uses the UVC focus control, a gray field, and a temporary
one-seam HELIOS probe. The probe is restored after every trial. The runner picks the focus with
the lowest in-tile texture among settings that reliably detect the probe at both strip widths.
Use `camera.defocus_offsets` to tune the search around sharp focus, or `ptz.sharp_focus` for a
known sharp starting point. Set `camera.auto_defocus=false` for an explicitly fixed-focus setup.
`dry-run` uses the current or configured focus and performs no seam probes.

Run the same command with `--review` in an interactive terminal to review focus and seam
proposals per view. Enter accepts the proposed choices, `skip ID` skips a seam, `show ID`
shows its two settings in succession, and `set ID OFFSET` overrides the brightness offset.
Offsets are relative to the current HELIOS setting. The runner checks both settings again on
the live wall before retaining any change. Automatic mode reports unresolved decisions in the
session's review queue. Use a fresh session when switching modes.

`control.check_geometry` enables the optional sharp-frame vertical-spacing check. It is used
only where the camera resolves the emitter positions with enough confidence. To try the
optional gray-ramp calibration, set `control.calibrate_tone=true`. Validate it on your wall before
making it your default; it assumes the configured `control.tone_gamma` describes your display.
`control.save_trial_captures=true` preserves frames for offline diagnosis. Both modes always
take fresh measurements after a HELIOS write. To compare scorers offline, run `measure-eye` on
a saved trial NPZ and its map under `maps/visits/`, once with `--dense` and once without.
The trial's measurement JSON includes the matching registration ID.


### Precision and camera retries

A seam is counted as solved only when its narrow-strip score and repeat variation
fit within `control.acceptance_tolerance` of the target (default `0.001`) and both
strip widths are repeatable within `control.verification_variation` (default
`0.0005`). These are score units. Verify the target and tolerances against seams
that already look excellent before a full live run. Camera noise cannot increase
the acceptance tolerance.

On an uncertain reading or an exhausted trial budget, the runner can try one
small pan or tilt increment reported by the camera, rebuild the registration,
and remeasure that seam. A clear improvement from the shifted pose can be kept
if repeatable readings from the original pose show an improvement or a tie
within the acceptance tolerance. Cameras without a readable
position and motor step retain their original behavior and report the retry
as unavailable. `camera.retry_camera_shift=false` disables movement.
`camera.retry_camera_max_pixels` limits the image displacement usable for this
comparison (default `48`). This works in automatic and review modes.


### Final audit

At the end of every run, Empress revisits the configured views and records fresh,
read-only measurements in `final-audit.json`. A seam is listed as solved only when
it passes the final check in all audited views where it is covered. In automatic
mode, if a previously verified seam now has a repeatable regression, Empress can
try one cleanup pass. It keeps a cleanup adjustment only if the affected view
improves and the other audited views reliably show no meaningful regression.
If any cleanup changes are applied, `final-audit-after-cleanup.json` reports the
wall with those changes in place. Review mode reports regressions for the operator.
Set `control.final_cleanup=false` to keep the final stage entirely read-only.


The audit also reports signed contrast for the seam center and both adjacent
strips. The separate `control.band_tolerance` (default `0.01` in camera score
units) catches profiles where bright and dark regions average to a good center
score. A band prevents the seam from being listed as solved. Ordinary automatic
trials also reject a clearly new or worse band. Band-only findings are reported
for inspection, since a uniform brightness offset may not fix their shape.
