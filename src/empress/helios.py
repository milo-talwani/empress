"""HELIOS WebSocket JSON-RPC client, HDCP check, Still Store REST, and guarded writes."""

from __future__ import annotations

import collections
import json
import selectors
import subprocess
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from .layout import verify_inventory
from .patches import changed_endpoint_violations, flatten_patch, patches_equal, snapshot_seams
from .session import EmpressError, Session, atomic_write_json, read_json


def http_request(
    url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    method: str | None = None,
    timeout: float = 15.0,
) -> bytes:
    """Direct HTTP request bypassing environment proxies."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


class HeliosClient:
    """Persistent JSON-RPC client over Node 22 WebSocket worker."""

    def __init__(
        self,
        ws_url: str,
        http_url: str | None = None,
        node: str = "node",
        timeout: float = 8.0,
    ) -> None:
        if not isinstance(ws_url, str) or not ws_url.startswith(("ws://", "wss://")):
            raise EmpressError(f"Explicit HELIOS WebSocket URL required, got {ws_url!r}")
        self.ws_url = ws_url
        self.http_url = http_url.rstrip("/") if http_url else None
        self.timeout = float(timeout)
        self._lock = threading.Lock()
        self._seq = 0
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=40)
        worker_path = Path(__file__).with_name("rpc_worker.js")
        self._proc = subprocess.Popen(
            [node, str(worker_path), ws_url],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        try:
            for line in self._proc.stderr:
                self._stderr_lines.append(line.rstrip("\n"))
        except Exception:
            pass

    def _stderr_tail(self) -> str:
        return "; ".join(self._stderr_lines) if self._stderr_lines else "no stderr"

    def __enter__(self) -> "HeliosClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def rpc(self, method: str, params: Any = None) -> Any:
        with self._lock:
            if self._proc.poll() is not None:
                raise EmpressError(
                    f"HELIOS worker exited (code={self._proc.returncode}): {self._stderr_tail()}"
                )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._seq += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": self._seq, "method": method}
            if params is not None:
                payload["params"] = params
            self._proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
            self._proc.stdin.flush()

            with selectors.DefaultSelector() as sel:
                sel.register(self._proc.stdout, selectors.EVENT_READ)
                if not sel.select(self.timeout):
                    self.close()
                    raise TimeoutError(
                        f"HELIOS RPC '{method}' timed out after {self.timeout}s ({self._stderr_tail()}); "
                        "do not blindly retry a write"
                    )

            line = self._proc.stdout.readline()
            if not line:
                raise ConnectionError(f"HELIOS connection ended ({self._stderr_tail()})")
            response = json.loads(line)
            if response.get("id") != self._seq:
                raise EmpressError(f"Unexpected HELIOS RPC id: {response.get('id')} != {self._seq}")
            if "error" in response:
                raise EmpressError(f"HELIOS RPC error: {response['error']}")
            return response["result"]

    def get_state(self) -> dict[str, Any]:
        return self.rpc("state")

    def set_state(self, patch: dict[str, Any]) -> Any:
        return self.rpc("set", patch)

    def close(self) -> None:
        for stream in (self._proc.stdin, self._proc.stdout):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except Exception:
                    pass
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        if self._proc.stderr is not None and not self._proc.stderr.closed:
            try:
                self._proc.stderr.close()
            except Exception:
                pass
        self._stderr_thread.join(timeout=1)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HeliosClient":
        h = config["helios"]
        return cls(
            ws_url=h["ws"],
            http_url=h.get("http"),
            node=h.get("node", "node"),
            timeout=float(h.get("timeout_seconds", 8.0)),
        )


def inspect_hdmi_hdcp(helios_state: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Locate HDMI board(s) in dev.ingest.boards dynamically and return their HDCP status."""
    boards = helios_state.get("dev", {}).get("ingest", {}).get("boards", {})
    found: dict[str, dict[str, Any]] = {}
    for name, info in boards.items():
        if not isinstance(info, dict):
            continue
        desc = str(info.get("vendorDesc", "")) + " " + str(info.get("vendorPn", ""))
        if "hdcpAllow" in info or "HDMI" in desc.upper():
            found[str(name)] = {
                "vendorDesc": info.get("vendorDesc"),
                "vendorPn": info.get("vendorPn"),
                "hdcpAllow": info.get("hdcpAllow"),
            }
    return found


def ensure_hdcp_none(client: HeliosClient) -> dict[str, dict[str, Any]]:
    """Set hdcpAllow='none' on every discovered HDMI ingest board and read back to verify."""
    state = client.get_state()
    boards = inspect_hdmi_hdcp(state)
    if not boards:
        raise EmpressError("No HDMI ingest board with HDCP control found in dev.ingest.boards")
    updates: dict[str, Any] = {}
    for name, info in boards.items():
        if info.get("hdcpAllow") != "none":
            updates[name] = {"hdcpAllow": "none"}
    if updates:
        client.set_state({"dev": {"ingest": {"boards": updates}}})
        after = inspect_hdmi_hdcp(client.get_state())
        for name in updates:
            if after.get(name, {}).get("hdcpAllow") != "none":
                raise EmpressError(
                    f"Failed to set {name}.hdcpAllow='none', readback={after.get(name)}"
                )
        return after
    return boards


def upload_media(http_url: str, png_path: str | Path) -> dict[str, Any]:
    """Upload a PNG pattern to HELIOS Still Store via multipart POST."""
    path = Path(png_path)
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\n'
        f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f'Content-Type: image/png\r\n\r\n'
    ).encode("utf-8") + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")
    raw = http_request(
        http_url.rstrip("/") + "/api/v1/media",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    return json.loads(raw.decode("utf-8"))


def show_media(http_url: str, media_id: str | int) -> None:
    """Activate an uploaded Still Store media item on HELIOS."""
    http_request(f"{http_url.rstrip('/')}/api/v1/media/{media_id}/show", data=b"", method="POST")


def save_baseline(session: Session, client: HeliosClient, layout: dict[str, Any]) -> dict[str, Any]:
    """Capture immutable arrival baseline seam patch and full HELIOS state."""
    baseline_path = session.path("baseline.json")
    if baseline_path.exists():
        raise EmpressError("Baseline already exists in this session; start a new session to replace it")
    with session.lock():
        state = client.get_state()
        verify_inventory(layout, state)
        patch = snapshot_seams(state)
        atomic_write_json(baseline_path, patch)
        atomic_write_json(session.path("expected.json"), patch)
        atomic_write_json(session.path("baseline-state.json"), state)
        session.event("baseline_saved", receivers=len(patch["dev"]["receivers"]))
        return patch


def apply_patch(
    session: Session,
    client: HeliosClient,
    layout: dict[str, Any],
    patch: dict[str, Any],
    endpoint_bound: float = 0.15,
    live: bool = False,
    settle_seconds: float = 0.6,
) -> dict[str, Any]:
    """Guarded seam write: enforces --live, ordering_verified, baseline, external-edit check, bounds, and readback."""
    if not live:
        raise EmpressError("Live HELIOS write requires explicit live=True / --live")
    if not layout.get("ordering_verified"):
        raise EmpressError(
            "layout.ordering_verified is False; visually verify physical LDM order before writing seams"
        )
    baseline_path = session.path("baseline.json")
    if not baseline_path.exists():
        raise EmpressError("Save baseline before applying any HELIOS seam write")

    flatten_patch(patch)
    expected_path = session.path("expected.json")

    with session.lock():
        before_state = client.get_state()
        verify_inventory(layout, before_state)
        current = snapshot_seams(before_state)

        if flatten_patch(patch).keys() != flatten_patch(current).keys():
            raise EmpressError("Patch inventory does not match live HELIOS receivers/modules")
        if expected_path.exists() and not patches_equal(current, read_json(expected_path)):
            raise EmpressError(
                "External seam changes detected on HELIOS since last verified write; aborting"
            )

        baseline_patch = read_json(baseline_path)
        restoring = patches_equal(patch, baseline_patch)
        if not restoring:
            trial_path = session.path("pending-trial.json")
            trial = read_json(trial_path) if trial_path.exists() else None
            restore = trial["original"] if trial and patches_equal(patch, trial["original"]) else None
            violations = changed_endpoint_violations(patch, current, endpoint_bound, restore)
            if violations:
                raise EmpressError(
                    f"Patch exceeds endpoint_bound={endpoint_bound}: first={violations[0]}"
                )

        write_dir = session.path("writes", str(time.time_ns()))
        atomic_write_json(write_dir / "before.json", before_state)
        atomic_write_json(write_dir / "requested.json", patch)

        client.set_state(patch)
        client.set_state({"dev": {"display": {"seamsShow": "default"}}})
        if settle_seconds > 0:
            time.sleep(settle_seconds)

        after_state = client.get_state()
        atomic_write_json(write_dir / "after.json", after_state)
        after_seams = snapshot_seams(after_state)
        if not patches_equal(after_seams, patch):
            raise EmpressError(
                f"HELIOS write readback mismatch; inspect {write_dir} before retrying"
            )
        if after_state.get("dev", {}).get("display", {}).get("seamsShow") != "default":
            raise EmpressError("HELIOS seamsShow did not read back as 'default'")

        atomic_write_json(expected_path, after_seams)
        session.event("write_verified", write_dir=str(write_dir), restoring=restoring)
        return after_seams
