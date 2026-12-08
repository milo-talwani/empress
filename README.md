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
