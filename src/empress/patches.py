"""Full HELIOS seam-only snapshots, bounds validation, and channel vector mapping."""

from __future__ import annotations

import copy
import math
from typing import Any

from .session import EmpressError

SEAM_FIELDS: tuple[str, ...] = ("l", "ld", "r", "rd", "t", "td", "b", "bd")


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EmpressError(f"Non-finite seam field {label}: {value!r}")
    return float(value)


def snapshot_seams(helios_state: dict[str, Any]) -> dict[str, Any]:
    """Extract only receiver and LDM seam fields from a full HELIOS state dict."""
    receivers = helios_state.get("dev", {}).get("receivers")
    if not isinstance(receivers, dict) or not receivers:
        raise EmpressError("HELIOS state missing dev.receivers")
    patch = {"dev": {"receivers": {}}}
    for rid, rdata in receivers.items():
        patch["dev"]["receivers"][str(rid)] = {
            "seams": copy.deepcopy(rdata["seams"]),
            "ldms": {
                str(mid): {"seams": copy.deepcopy(mdata["seams"])}
                for mid, mdata in rdata["ldms"].items()
            },
        }
    flatten_patch(patch)
    return patch


def flatten_patch(patch: dict[str, Any]) -> dict[tuple[str, str, str], float]:
    """Validate seam-only patch schema and flatten into (receiver, module_or_@receiver, field) -> float."""
    if not isinstance(patch, dict) or set(patch) != {"dev"}:
        raise EmpressError("Patch must contain only top-level 'dev'")
    dev = patch["dev"]
    if not isinstance(dev, dict) or set(dev) != {"receivers"}:
        raise EmpressError("Patch dev must contain only 'receivers'")

    out: dict[tuple[str, str, str], float] = {}
    for rid, rdata in dev["receivers"].items():
        if not isinstance(rdata, dict) or set(rdata) != {"seams", "ldms"}:
            raise EmpressError(f"Receiver {rid} must contain only 'seams' and 'ldms'")
        groups = [("@receiver", rdata["seams"])]
        for mid, mdata in rdata["ldms"].items():
            if not isinstance(mdata, dict) or set(mdata) != {"seams"}:
                raise EmpressError(f"Module {rid}/{mid} must contain only 'seams'")
            groups.append((str(mid), mdata["seams"]))
        for owner, fields in groups:
            if not isinstance(fields, dict) or set(fields) != set(SEAM_FIELDS):
                raise EmpressError(f"Unrecognized seam fields for {rid}/{owner}: {fields!r}")
            for key, val in fields.items():
                out[(str(rid), owner, key)] = _finite_float(val, f"{rid}/{owner}.{key}")
    if not out:
        raise EmpressError("Seam patch cannot be empty")
    return out


def patches_equal(a: dict[str, Any], b: dict[str, Any], tol: float = 2e-5) -> bool:
    """Compare two seam patches within numeric readback tolerance."""
    fa, fb = flatten_patch(a), flatten_patch(b)
    return fa.keys() == fb.keys() and all(abs(fa[k] - fb[k]) <= tol for k in fa)


def zero_patch(patch: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of patch with all receiver and LDM seam fields set to 0.0."""
    out = copy.deepcopy(patch)
    flatten_patch(out)
    for rdata in out["dev"]["receivers"].values():
        rdata["seams"] = {k: 0.0 for k in SEAM_FIELDS}
        for mdata in rdata["ldms"].values():
            mdata["seams"] = {k: 0.0 for k in SEAM_FIELDS}
    return out


def set_seam(
    patch: dict[str, Any],
    seam: dict[str, Any],
    start: float,
    end: float,
    allow_horizontal_gradient: bool = False,
) -> dict[str, Any]:
    """Return a new patch with paired start/end coefficients written to both adjoining module edges."""
    start_f = _finite_float(start, "start")
    end_f = _finite_float(end, "end")
    if seam["axis"] == "h" and not allow_horizontal_gradient and abs(start_f - end_f) > 1e-8:
        raise EmpressError("Horizontal gradient disabled by policy")
    out = copy.deepcopy(patch)
    for rid, mid, side in seam["edges"]:
        fields = out["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
        fields[side] = round(start_f, 5)
        fields[side + "d"] = round(end_f - start_f, 5)
    return out


def get_seam_endpoints(patch: dict[str, Any], seam: dict[str, Any]) -> list[list[float]]:
    """Return [[start, end], [start, end]] for both module edges bordering a seam."""
    out: list[list[float]] = []
    for rid, mid, side in seam["edges"]:
        fields = patch["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
        s0 = float(fields[side])
        s1 = s0 + float(fields[side + "d"])
        out.append([s0, s1])
    return out


def channel_definitions(
    layout: dict[str, Any],
    allow_horizontal_gradient: bool = False,
) -> list[dict[str, Any]]:
    """Expand layout seams into scalar control channels.

    Vertical seams have 2 channels (end=0 start/top, end=1 finish/bottom).
    Horizontal seams have 1 channel (end=None constant) unless allow_horizontal_gradient=True.
    """
    defs: list[dict[str, Any]] = []
    for idx, seam in enumerate(layout["seams"]):
        if seam["axis"] == "v" or allow_horizontal_gradient:
            defs.append({"channel": len(defs), "seam_index": idx, "seam_id": seam["id"], "axis": seam["axis"], "end": 0})
            defs.append({"channel": len(defs), "seam_index": idx, "seam_id": seam["id"], "axis": seam["axis"], "end": 1})
        else:
            defs.append({"channel": len(defs), "seam_index": idx, "seam_id": seam["id"], "axis": seam["axis"], "end": None})
    return defs


def patch_to_channel_vector(
    patch: dict[str, Any],
    layout: dict[str, Any],
    allow_horizontal_gradient: bool = False,
    tol: float = 2e-5,
) -> list[float]:
    """Read paired scalar channel positions from a full patch."""
    vec: list[float] = []
    for seam in layout["seams"]:
        pairs = get_seam_endpoints(patch, seam)
        if len(pairs) != 2:
            raise EmpressError(f"Seam {seam['id']} does not have 2 edges")
        if abs(pairs[0][0] - pairs[1][0]) > tol or abs(pairs[0][1] - pairs[1][1]) > tol:
            raise EmpressError(f"Asymmetric manual seam fields on seam {seam['id']}: {pairs}")
        if seam["axis"] == "v" or allow_horizontal_gradient:
            vec.extend([float(pairs[0][0]), float(pairs[0][1])])
        else:
            if abs(pairs[0][0] - pairs[0][1]) > tol:
                raise EmpressError(f"Unexpected horizontal gradient on seam {seam['id']}: {pairs[0]}")
            vec.append(float(pairs[0][0]))
    return vec


def channel_vector_to_patch(
    base_patch: dict[str, Any],
    vector: list[float] | Any,
    layout: dict[str, Any],
    allow_horizontal_gradient: bool = False,
) -> dict[str, Any]:
    """Apply a scalar channel vector onto a copy of base_patch."""
    vals = [float(v) for v in vector]
    defs = channel_definitions(layout, allow_horizontal_gradient=allow_horizontal_gradient)
    if len(vals) != len(defs):
        raise EmpressError(f"Expected {len(defs)} channels, got {len(vals)}")
    out = copy.deepcopy(base_patch)
    k = 0
    for seam in layout["seams"]:
        if seam["axis"] == "v" or allow_horizontal_gradient:
            start, end = vals[k], vals[k + 1]
            k += 2
        else:
            start = end = vals[k]
            k += 1
        for rid, mid, side in seam["edges"]:
            fields = out["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
            fields[side] = round(start, 5)
            fields[side + "d"] = round(end - start, 5)
    return out


def check_endpoint_bounds(patch: dict[str, Any], bound: float) -> list[tuple[str, str, str, float, float]]:
    """Return any receiver/module edges whose start or end exceeds [-bound, +bound]."""
    flatten_patch(patch)
    violations: list[tuple[str, str, str, float, float]] = []
    eps = 1e-5
    for rid, rdata in patch["dev"]["receivers"].items():
        owners = [("@receiver", rdata["seams"])] + [
            (str(mid), mdata["seams"]) for mid, mdata in rdata["ldms"].items()
        ]
        for owner, fields in owners:
            for side in ("l", "r", "t", "b"):
                start = float(fields[side])
                end = start + float(fields[side + "d"])
                if max(abs(start), abs(end)) > bound + eps:
                    violations.append((str(rid), owner, side, start, end))
    return violations


def offset_seam(
    patch: dict[str, Any], seam: dict[str, Any], offset: float | None
) -> dict[str, Any]:
    """Move both edges by the same amount; None tests clearing just this seam."""
    out = copy.deepcopy(patch)
    for rid, mid, side in seam["edges"]:
        fields = out["dev"]["receivers"][str(rid)]["ldms"][str(mid)]["seams"]
        fields[side] = 0.0 if offset is None else round(fields[side] + offset, 5)
        if offset is None:
            fields[side + "d"] = 0.0
    return out


def changed_endpoint_violations(
    patch: dict[str, Any], current: dict[str, Any], bound: float,
    restore: dict[str, Any] | None = None,
) -> list[tuple[str, str, str, float, float]]:
    """Preserve existing endpoints and permit an exact rollback of a journaled trial."""
    requested = flatten_patch(patch)
    before = flatten_patch(current)
    original = flatten_patch(restore) if restore is not None else {}
    violations = []
    for rid, owner, side, start, end in check_endpoint_bounds(patch, bound):
        keys = ((rid, owner, side), (rid, owner, side + "d"))
        unchanged = all(requested[key] == before[key] for key in keys)
        restoring = all(requested[key] == original.get(key) for key in keys)
        if not unchanged and not restoring:
            violations.append((rid, owner, side, start, end))
    return violations
