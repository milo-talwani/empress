"""Journal individual seam trials so an unaccepted write can be recovered."""

from __future__ import annotations

from typing import Any, Callable

from .patches import patches_equal, snapshot_seams
from .session import EmpressError, Session, atomic_write_json, read_json

Patch = dict[str, Any]


class SeamTrial:
    def __init__(self, session: Session, get_state: Callable[[], Patch], write: Callable[[Patch], Patch]):
        self.session = session
        self.get_state = get_state
        self.write = write
        self.path = session.path("pending-trial.json")
        self.expected_path = session.path("expected.json")
        self.original = snapshot_seams(get_state())

    def apply(self, patch: Patch) -> Patch:
        current = snapshot_seams(self.get_state())
        if self.expected_path.exists() and not patches_equal(current, read_json(self.expected_path)):
            raise EmpressError("External seam changes detected before trial")
        if patches_equal(current, patch):
            return current
        atomic_write_json(self.path, {"original": self.original, "before": current, "requested": patch})
        return self.write(patch)

    def accept(self, patch: Patch) -> None:
        self.apply(patch)
        self.path.unlink(missing_ok=True)

    def recover(self) -> None:
        if not self.path.exists():
            return
        pending = read_json(self.path)
        current = snapshot_seams(self.get_state())
        if not any(patches_equal(current, pending[key]) for key in ("before", "requested")):
            raise EmpressError("Pending trial does not match HELIOS; inspect its journal before restoring")
        expected = read_json(self.expected_path)
        if not any(patches_equal(expected, pending[key]) for key in ("before", "requested")):
            raise EmpressError("Pending trial conflicts with last verified HELIOS state")
        # A process may have stopped after HELIOS accepted a write and before readback was saved.
        if not patches_equal(current, expected):
            atomic_write_json(self.expected_path, current)
        original = pending["original"]
        if not patches_equal(current, original):
            atomic_write_json(self.path, {"original": original, "before": current, "requested": original})
            self.write(original)
        self.path.unlink()
