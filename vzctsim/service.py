"""Isolated ``ctsim`` instrument service: JSON over HTTP on loopback TCP or a Unix socket.

The service owns the hidden world of one episode (phantom seed, geometric residual,
detector defects) in ``private_dir`` and publishes *only* acquired data to ``public_dir``:

``private_dir/``  (``0700``, service account only)
    ``gt.json``        seeds, hidden geometry/detector truth and per-ball ground truth
    ``ledger.jsonl``   the exposure-budget transaction ledger (:mod:`vzctsim.ledger`)
    ``staging/``       scans being rendered (moved atomically into ``public_dir`` on commit)
    ``service.log``    tracebacks of failed renders (never sent to clients)

``public_dir/<scan_id>/``  (``0755`` / files ``0644``)
    ``projections.npy``  raw detected counts ``(K, nv, nu)`` float32
    ``flat.npy``         open-beam (flat-field) counts per frame: ``(nv, nu)`` float32 when all frames
                         share kVp and time_s, else ``(K, nv, nu)`` (one flat per view)
    ``scan_meta.json``   nominal geometry, angles, per-frame R1 / R2 / stage / kVp / time_s, exposure,
                         transmission summary and conventions (whitelisted fields only)

Geometry: the source and detector stages are motorised.  ``sod_mm`` (R1, focal spot to rotation
axis, 35-160 mm) and ``odd_mm`` (R2, rotation axis to detector, 35-165 mm) give ``SDD = R1 + R2``
and the magnification at the axis ``(R1 + R2) / R1``, which the canonical parameters also carry
as ``zoom_m``.  Legacy requests may give only ``zoom_m`` (1.5-5.0x at the fixed SDD = 200 mm).

Tube settings: every exposure takes ``kvp`` (60-150 kV, default 115) and ``time_s`` (0.05-10 s per
frame, default 1.0).  ``acquire`` also takes an optional per-angle Variable-Zoom ``trajectory``
(2-120 frames of ``{angle_deg, sod_mm, odd_mm | zoom_m, stage_x, stage_y, stage_z, kvp, time_s}``)
instead of ``start_deg`` / ``end_deg`` / ``n_projections``.

API (all bodies JSON; chargeable calls need a client ``request_id``):

``GET  /health`` ``GET /status`` ``GET /preview?scan_id=..[&raw=1]`` ``GET /ledger``
``POST /quote {kind, ...}``  ``POST /single_shot``  ``POST /acquire``  ``POST /lock``
``POST /scout`` (legacy: two views at 0 and 90 deg)
``POST /start_task {task_id}`` (only when started with ``--tasks-json``)

``/single_shot`` acquires one projection at ``angle_deg`` (0.25 units) and returns, besides the
usual scan record, that frame's 8-bit ``preview``, its ``transmission`` summary and the raw
detected ``intensity`` min / max.

Collision guard: while the table turns, the sample's outer corner (board + fixture, XY half
extent ``sample_half_extent_xy_mm``) sweeps ``R = hypot(h + |stage_x|, h + |stage_y|)`` around
the axis.  ``/quote`` reports the minimum source (``R1 - R``) / detector (``R2 - R``) clearance
over all frames (``clearance_mm``, ``collision``, ``collision_reason``); every exposure is refused
when it leaves less than 22 mm to the source or 20 mm to the detector, with HTTP 400
``collision_risk`` (no charge).

With ``serve --ready-file F`` the service creates ``F`` (empty, 0644) once an episode is
initialised (at start-up if the private dir already holds one, otherwise after a successful
``/start_task``) and removes a stale ``F`` at start-up otherwise; ``vzct-start`` waits for it.

The client (:class:`vzctsim.client.InstrumentClient`) is re-exported here for convenience.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import socketserver
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .client import InstrumentClient, InstrumentError, new_request_id  # noqa: F401  (re-export)
from .ledger import Ledger, LedgerError, sha256_file
from .phantom import (
    Phantom,
    generate_cupillar_phantom,
    generate_mar_porosity_phantom,
    generate_pcb_bga_phantom,
    generate_qfn_phantom,
    generate_via_phantom,
    rasterize_materials,
)
from .physics import (
    DEFAULT_ODD_MM,
    DEFAULT_SDD_MM,
    DEFAULT_SOD_MM,
    KVP_REF,
    ODD_RANGE_MM,
    SOD_RANGE_MM,
    ClearanceReport,
    DetectorModel,
    FrameParams,
    ScannerConfig,
    check_scan_clearance,
    simulate_projections,
    starvation_warning,
)

# ---------------------------------------------------------------------------
# Pricing & limits (server-side; clients only ever see the quotes)
# ---------------------------------------------------------------------------
TOTAL_BUDGET = 120.0
COARSE_COST = 15.0
SCOUT_COST = 0.5  # legacy two-view /scout
SINGLE_SHOT_COST = 0.25  # one projection (per frame)
ACQ_BASE_COST = 2.0
ACQ_COST_PER_FRAME_UNIT = 0.35  # per frame-dose unit: (kvp / 115)^2 * time_s
DEFAULT_KVP = KVP_REF  # 115 kV
DEFAULT_TIME_S = 1.0
MAX_TRAJECTORY_FRAMES = 120
TRAJECTORY_KEYS = ("angle_deg", "zoom_m", "sod_mm", "odd_mm", "stage_x", "stage_y", "stage_z", "kvp", "time_s")

COARSE_PARAMS: dict[str, Any] = {
    "stage_mm": [0.0, 0.0, 0.0],
    "zoom_m": 1.8,
    "start_deg": 0.0,
    "end_deg": 360.0,
    "n_projections": 36,
    "kvp": 115.0,
    "time_s": 0.35,
}

LIMITS: dict[str, Any] = {
    "zoom_m": [1.5, 5.0],
    "stage_mm": [-10.0, 10.0],
    "n_projections": [2, 720],
    "kvp": [60.0, 150.0],
    "time_s": [0.05, 10.0],
    "angle_deg": [-720.0, 720.0],
    "max_span_deg": 360.0,
    "trajectory_frames": [2, MAX_TRAJECTORY_FRAMES],
}

# Motorised source / detector stages (kept out of LIMITS, which is frozen into the packaged gt.json).
GEOMETRY_LIMITS: dict[str, Any] = {
    "sod_mm": list(SOD_RANGE_MM),  # R1
    "odd_mm": list(ODD_RANGE_MM),  # R2
    "single_shot_angle_deg": [-360.0, 360.0],
}
_ALL_LIMITS: dict[str, Any] = {**LIMITS, **GEOMETRY_LIMITS}

# Keys that must never appear in anything written to public_dir or sent to a client.
FORBIDDEN_PUBLIC_KEYS = frozenset(
    {"hidden", "cor_offset_mm", "ring_cols", "detector_seed", "noise_seed", "noise_seed_base", "seed", "layout_seed",
     "balls", "void_fraction", "gt", "scanner_overrides"}
)

CONVENTIONS: dict[str, Any] = {
    "units": "mm, degrees",
    "world_frame": (
        "Object/world frame (x, y, z) in mm, identical to the ITK physical LPS frame (x->L, y->P, z->S). "
        "z is parallel to the scanner rotation axis."
    ),
    "lab_frame": (
        "Focal spot at (0, -SOD, 0); flat detector in the plane y = SDD - SOD; detector u == lab +x, v == lab +z. "
        "Pixel (row j, col i) sits at u = (i - (nu-1)/2) * pitch, v = (j - (nv-1)/2) * pitch; row index grows with +z."
    ),
    "stage": (
        "Stage translations ride on the rotary table: nominal projection maps p to Rz(theta) (p + stage). "
        "To centre object point c on the rotation axis set stage = -c."
    ),
    "zoom": (
        "R1 = sod_mm (focal spot to rotation axis) and R2 = odd_mm (rotation axis to detector) are set independently; "
        "SDD = R1 + R2 and the magnification at the axis is zoom_m = (R1 + R2) / R1 (FOV at the axis = det_cols * "
        "pitch * R1 / (R1 + R2))."
    ),
    "angles": "Views are equally spaced over [start_deg, end_deg) (endpoint excluded), counter-clockwise about +z.",
    "line_integrals": (
        "p = -ln(projections / flat) per frame (clamp counts at >= 0.5). flat.npy is (nv, nu) when every frame shares "
        "kvp and time_s and (K, nv, nu) otherwise; numpy broadcasting of projections / flat handles both."
    ),
    "exposure": (
        "kvp (60-150 kV) sets the tube voltage; time_s is the exposure time per frame."
    ),
    "trajectory": (
        "frames[k] lists the nominal angle_deg, sod_mm, odd_mm, sdd_mm, zoom_m, stage_offset_mm, kvp and time_s "
        "of view k (scan_meta.json -> frames)."
    ),
}


def frame_dose(kvp: float, time_s: float) -> float:
    """Dose units of one frame: ``(kvp / 115)^2 * time_s`` (1.0 at the defaults)."""
    return (float(kvp) / DEFAULT_KVP) ** 2 * float(time_s)


def acquire_cost(n_projections: int, time_s: float = DEFAULT_TIME_S, kvp: float = DEFAULT_KVP) -> float:
    """Circular scan: ``2.0 + 0.35 * n_projections * (kvp / 115)^2 * time_s``."""
    return round(ACQ_BASE_COST + ACQ_COST_PER_FRAME_UNIT * int(n_projections) * frame_dose(kvp, time_s), 6)


def trajectory_cost(trajectory: list[dict[str, Any]]) -> float:
    """Per-angle trajectory: ``2.0 + 0.35 * sum_k (kvp_k / 115)^2 * time_s_k``."""
    return round(ACQ_BASE_COST + ACQ_COST_PER_FRAME_UNIT * sum(frame_dose(f["kvp"], f["time_s"]) for f in trajectory), 6)


def assert_public(obj: Any, where: str = "response") -> None:
    """Defence in depth: refuse to publish anything carrying a forbidden (ground-truth) key."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_PUBLIC_KEYS:
                raise RuntimeError(f"refusing to publish forbidden key {k!r} in {where}")
            assert_public(v, where)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            assert_public(v, where)


def _hidden_params(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 101]))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return {
        "cor_offset_mm": float(sign * rng.uniform(0.02, 0.06)),
        "detector_seed": int(rng.integers(0, 2**31 - 1)),
        "noise_seed_base": int(rng.integers(0, 2**31 - 1)),
    }


def _chmod(path: Path, mode: int) -> None:
    if os.name == "posix":
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def _f(x: Any, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise LedgerError("bad_parameter", f"{name} must be a number", 400) from None
    if not math.isfinite(v):
        raise LedgerError("bad_parameter", f"{name} must be finite", 400)
    return v


def _in(v: float, lo: float, hi: float, name: str) -> float:
    if not (lo - 1e-12 <= v <= hi + 1e-12):
        raise LedgerError("bad_parameter", f"{name}={v} outside [{lo}, {hi}]", 400)
    return v


def _lim(x: Any, key: str, name: str | None = None) -> float:
    return round(_in(_f(x, name or key), *_ALL_LIMITS[key], name or key), 6)


def _given(src: dict[str, Any], key: str) -> bool:
    return src.get(key) is not None


def _geometry(src: dict[str, Any], inherit: dict[str, Any] | None = None, where: str = "") -> dict[str, Any]:
    """Canonical source/detector geometry of a request (or of one trajectory frame).

    ``sod_mm`` / ``odd_mm`` (R1 / R2; a missing one comes from ``inherit`` or the 100 mm default)
    -> ``{"sod_mm", "odd_mm", "zoom_m"}`` with the derived ``zoom_m = (R1 + R2) / R1`` (a given
    ``zoom_m`` must agree with it).  Only ``zoom_m`` -> ``{"zoom_m"}`` (legacy, SDD = 200 mm).
    Neither -> ``inherit`` (trajectory frames) or ``{"zoom_m": 2.0}``.
    """
    if _given(src, "sod_mm") or _given(src, "odd_mm"):
        base = inherit if inherit and "sod_mm" in inherit else {"sod_mm": DEFAULT_SOD_MM, "odd_mm": DEFAULT_ODD_MM}
        sod = _lim(src.get("sod_mm", base["sod_mm"]) if _given(src, "sod_mm") else base["sod_mm"], "sod_mm",
                   f"{where}sod_mm")
        odd = _lim(src.get("odd_mm") if _given(src, "odd_mm") else base["odd_mm"], "odd_mm", f"{where}odd_mm")
        zoom = round((sod + odd) / sod, 6)
        if _given(src, "zoom_m") and abs(_f(src["zoom_m"], f"{where}zoom_m") - zoom) > 1e-6:
            raise LedgerError("bad_parameter", f"{where}zoom_m is derived from sod_mm and odd_mm ((R1 + R2) / R1 = "
                                               f"{zoom:g}); give either the distances or zoom_m", 400)
        return {"sod_mm": sod, "odd_mm": odd, "zoom_m": zoom}
    if _given(src, "zoom_m"):
        return {"zoom_m": _lim(src["zoom_m"], "zoom_m", f"{where}zoom_m")}
    return dict(inherit) if inherit else {"zoom_m": 2.0}


def _validate_trajectory(traj: Any, stage: list[float], geo: dict[str, Any], kvp: float,
                         time_s: float) -> list[dict[str, Any]]:
    """Canonical per-angle trajectory: every frame carries ``angle_deg, zoom_m, stage_x/y/z, kvp, time_s`` and,
    when its geometry is given as distances, ``sod_mm`` and ``odd_mm``."""
    lo, hi = LIMITS["trajectory_frames"]
    if not isinstance(traj, (list, tuple)) or not (lo <= len(traj) <= hi):
        raise LedgerError("bad_parameter", f"trajectory must be a list of {lo}..{hi} frames", 400)
    out = []
    for k, f in enumerate(traj):
        if not isinstance(f, dict):
            raise LedgerError("bad_parameter", f"trajectory[{k}] must be an object", 400)
        extra = set(f) - set(TRAJECTORY_KEYS)
        if extra:
            raise LedgerError("bad_parameter", f"trajectory[{k}] has unknown keys {sorted(extra)}", 400)
        if "angle_deg" not in f:
            raise LedgerError("bad_parameter", f"trajectory[{k}] needs angle_deg", 400)
        out.append({
            "angle_deg": _lim(f["angle_deg"], "angle_deg", f"trajectory[{k}].angle_deg"),
            **_geometry(f, geo, f"trajectory[{k}]."),
            "stage_x": _lim(f.get("stage_x", stage[0]), "stage_mm", f"trajectory[{k}].stage_x"),
            "stage_y": _lim(f.get("stage_y", stage[1]), "stage_mm", f"trajectory[{k}].stage_y"),
            "stage_z": _lim(f.get("stage_z", stage[2]), "stage_mm", f"trajectory[{k}].stage_z"),
            "kvp": _lim(f.get("kvp", kvp), "kvp", f"trajectory[{k}].kvp"),
            "time_s": _lim(f.get("time_s", time_s), "time_s", f"trajectory[{k}].time_s"),
        })
    angles = [f["angle_deg"] for f in out]
    if max(angles) - min(angles) > LIMITS["max_span_deg"] + 1e-9:
        raise LedgerError("bad_parameter", "trajectory angles must span at most 360 deg", 400)
    return out


def validate_params(kind: str, body: dict[str, Any]) -> dict[str, Any]:
    """Canonical, validated parameter dict for ``kind`` (``single_shot`` | ``reference`` | ``acquire`` | legacy ``scout``).

    Geometry: ``sod_mm`` + ``odd_mm`` (R1, R2; canonical form adds the derived ``zoom_m``) or the
    legacy ``zoom_m`` alone (see :func:`_geometry`).  ``time_s`` is per frame; the legacy key
    ``exposure_units`` (per frame) is accepted as an alias when ``time_s`` is absent.  An
    ``acquire`` with a ``trajectory`` canonicalises to ``{"trajectory": [...], "n_projections": K}``
    (top-level stage / geometry / kvp / time_s only fill in missing per-frame keys).
    """
    if kind not in ("single_shot", "reference", "scout", "acquire"):
        raise LedgerError("bad_parameter", f"unknown kind {kind!r}", 400)
    stage = body.get("stage_mm", [0.0, 0.0, 0.0])
    if not isinstance(stage, (list, tuple)) or len(stage) != 3:
        raise LedgerError("bad_parameter", "stage_mm must be [x, y, z]", 400)
    st = [_lim(s, "stage_mm") for s in stage]
    geo = _geometry(body)
    kvp = _lim(body.get("kvp", DEFAULT_KVP), "kvp")
    t_raw = body.get("time_s")
    if t_raw is None:
        t_raw = body.get("exposure_units", DEFAULT_TIME_S)
    time_s = _lim(t_raw, "time_s")
    if kind == "single_shot":
        angle = _lim(body.get("angle_deg", 0.0), "single_shot_angle_deg", "angle_deg")
        return {"angle_deg": angle, "stage_mm": st, **geo, "kvp": kvp, "time_s": time_s}
    if kind == "reference":
        return {"stage_mm": [0.0, 0.0, 0.0], **geo, "kvp": kvp, "time_s": time_s, "reference": True}
    if kind == "scout":
        return {"stage_mm": st, **geo, "kvp": kvp, "time_s": time_s}
    if body.get("trajectory") is not None:
        traj = _validate_trajectory(body["trajectory"], st, geo, kvp, time_s)
        return {"trajectory": traj, "n_projections": len(traj)}
    start = round(_in(_f(body.get("start_deg", 0.0), "start_deg"), *LIMITS["angle_deg"], "start_deg"), 6)
    end = round(_in(_f(body.get("end_deg", 360.0), "end_deg"), *LIMITS["angle_deg"], "end_deg"), 6)
    if not (0.0 < end - start <= LIMITS["max_span_deg"] + 1e-9):
        raise LedgerError("bad_parameter", "need start_deg < end_deg with a span of at most 360 deg", 400)
    n_raw = body.get("n_projections", 60)
    if isinstance(n_raw, bool) or not isinstance(n_raw, (int, float)) or int(n_raw) != n_raw:
        raise LedgerError("bad_parameter", "n_projections must be an integer", 400)
    n = int(_in(float(n_raw), *LIMITS["n_projections"], "n_projections"))
    return {"stage_mm": st, **geo, "start_deg": start, "end_deg": end, "n_projections": n, "kvp": kvp,
            "time_s": time_s}


def frame_params(kind: str, params: dict[str, Any], sdd_mm: float = DEFAULT_SDD_MM) -> FrameParams:
    """Per-frame nominal acquisition parameters of a validated request (``sdd_mm``: SDD of legacy zoom-only frames)."""
    if "trajectory" in params:
        return FrameParams.from_trajectory(params["trajectory"], sdd_mm=sdd_mm)
    if kind == "single_shot":
        angles = [params["angle_deg"]]
    elif kind == "reference":
        angles = [0.0]
    elif kind == "scout":
        angles = [0.0, 90.0]
    else:
        angles = np.linspace(params["start_deg"], params["end_deg"], params["n_projections"], endpoint=False)
    geo = ({"sod_mm": params["sod_mm"], "odd_mm": params["odd_mm"]} if "sod_mm" in params
           else {"zoom_m": params["zoom_m"], "sdd_mm": sdd_mm})
    return FrameParams.build(angles, stage_offset_mm=params["stage_mm"], kvp=params["kvp"], time_s=params["time_s"],
                             **geo)


def quote(kind: str, params: dict[str, Any]) -> float:
    if kind in ("single_shot", "reference"):
        return SINGLE_SHOT_COST
    if kind == "scout":
        return SCOUT_COST
    if kind == "acquire":
        if "trajectory" in params:
            return trajectory_cost(params["trajectory"])
        return acquire_cost(params["n_projections"], params["time_s"], params["kvp"])
    if kind == "coarse":
        return COARSE_COST
    raise LedgerError("bad_parameter", f"unknown kind {kind!r}", 400)


def scan_clearance(kind: str, params: dict[str, Any], scanner: ScannerConfig, half_extent_xy_mm) -> ClearanceReport:
    """Worst-frame source / detector clearance of a validated request (see :func:`check_scan_clearance`)."""
    fp = frame_params(kind, params, scanner.sdd_mm)
    return check_scan_clearance(scanner, half_extent_xy_mm, fp.zoom_m, fp.stage_offset_mm, fp.sod_mm, fp.odd_mm)


def phantom_half_extent_xy(phantom, scanner: ScannerConfig) -> list[float]:
    """Outer XY half extent of the mounted sample: the phantom's own extent, at least the fixture's."""
    if phantom is None:
        return [scanner.board_half_extent_xy_mm] * 2
    lo, hi = phantom.bounds()
    return [float(max(scanner.board_half_extent_xy_mm, abs(lo[i]), abs(hi[i]))) for i in (0, 1)]


# ---------------------------------------------------------------------------
# Preview rendering (public data only)
# ---------------------------------------------------------------------------
def _gray8(counts: np.ndarray, flat: np.ndarray) -> np.ndarray:
    t = (counts / np.maximum(flat, 1e-6))[::-1]  # flip rows: image top == +z
    lo, hi = np.percentile(t, [0.5, 99.5])
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    return np.ascontiguousarray((np.clip((t - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8))


def _f32_b64(a: np.ndarray) -> str:
    """Little-endian float32 bytes of ``a`` (row-major), base64."""
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def _frame_distances(frames: dict[str, Any], geo: dict[str, Any], k: int) -> tuple[float, float]:
    """(R1, R2) of frame ``k`` (older scan_meta files only carry zoom_m and a global SDD)."""
    if "sod_mm" in frames and "sdd_mm" in frames:
        sod, sdd = float(frames["sod_mm"][k]), float(frames["sdd_mm"][k])
    else:
        sdd = float(geo["sdd_mm"])
        sod = sdd / float(frames["zoom_m"][k]) if "zoom_m" in frames else float(geo["sod_mm"])
    return sod, sdd - sod


def build_preview(scan_dir: Path, raw: bool = False, frame_index: int | None = None) -> dict[str, Any]:
    """8-bit previews of a scan: ``frame_index`` if given, the single frame of a one-view scan, else 0° and 90°.

    With ``raw`` every view also carries ``counts_b64`` (detected counts) and ``transmission_b64``
    (``counts / flat``) as little-endian float32, in the same row order as the image (row 0 == +z).
    """
    meta = json.loads((scan_dir / "scan_meta.json").read_text(encoding="utf-8"))
    counts = np.load(scan_dir / "projections.npy", mmap_mode="r")
    flat = np.load(scan_dir / "flat.npy")
    angles = np.asarray(meta["angles_deg"], dtype=np.float64)
    geo = meta["geometry"]
    frames = meta.get("frames") or {}
    half = 0.5 * geo["det_cols"] * geo["det_pitch_mm"]
    tr = meta.get("transmission") or {}
    if frame_index is not None:
        k = max(0, min(int(angles.size) - 1, int(frame_index)))
        picks = [(k, f"θ = {angles[k]:g}°")]
    elif angles.size == 1:
        picks = [(0, f"θ = {angles[0]:g}°")]
    else:
        picks = []
        for target, label in ((0.0, "0° View"), (90.0, "90° View")):
            d = np.abs((angles - target + 180.0) % 360.0 - 180.0)
            picks.append((int(np.argmin(d)), label))
    views = []
    for k, label in picks:
        c = np.asarray(counts[k], dtype=np.float32)
        fl = np.asarray(flat[k] if flat.ndim == 3 else flat, dtype=np.float32)
        g = _gray8(c, fl)
        sod, odd = _frame_distances(frames, geo, k)
        v = {
            "label": label,
            "angle_deg": float(angles[k]),
            "frame_index": k,
            "width": int(g.shape[1]),
            "height": int(g.shape[0]),
            "format": "gray8",
            "data_b64": base64.b64encode(g.tobytes()).decode("ascii"),
            "sod_mm": sod,
            "odd_mm": odd,
            "counts_min": round(float(c.min()), 3),
            "counts_max": round(float(c.max()), 3),
        }
        for key in ("zoom_m", "kvp", "time_s", "stage_offset_mm"):
            if key in frames:
                v[key] = frames[key][k]
        if "per_frame_min_transmission" in tr:
            v["min_transmission"] = tr["per_frame_min_transmission"][k]
            v["mean_transmission"] = tr["per_frame_mean_transmission"][k]
        if raw:
            v["raw_format"] = "float32le"
            v["counts_b64"] = _f32_b64(c[::-1])
            v["transmission_b64"] = _f32_b64((c / np.maximum(fl, 1e-6))[::-1])
        views.append(v)
    k0 = views[0]["frame_index"]
    sod0, odd0 = views[0]["sod_mm"], views[0]["odd_mm"]
    sdd0 = sod0 + odd0
    zoom0 = sdd0 / sod0
    r_fov = sod0 * math.sin(math.atan(half / sdd0))  # radius always in view
    out = {
        "scan_id": meta["scan_id"],
        "kind": meta["kind"],
        "n_frames": int(angles.size),
        "views": views,
        "geometry": {
            "zoom_m": zoom0,
            "sod_mm": sod0,
            "odd_mm": odd0,
            "sdd_mm": sdd0,
            "fov_mm": geo["det_cols"] * geo["det_pitch_mm"] / zoom0,
            "stage_offset_mm": frames["stage_offset_mm"][k0] if "stage_offset_mm" in frames else geo["stage_offset_mm"],
            "det_rows": geo["det_rows"],
            "det_cols": geo["det_cols"],
            "det_pitch_mm": geo["det_pitch_mm"],
            "inscribed_fov_radius_mm": r_fov,
            "inscribed_fov_radius_px": r_fov * sdd0 / sod0 / geo["det_pitch_mm"],
            "per_frame_geometry": bool(geo.get("per_frame_geometry", False)),
        },
        "transmission": {k: v for k, v in tr.items() if not k.startswith("per_frame")},
    }
    assert_public(out, "preview")
    return out


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
class InstrumentService:
    """One episode's instrument.  Thread-safe; budget accounting lives in :class:`Ledger`."""

    def __init__(self, private_dir: str | os.PathLike, public_dir: str | os.PathLike, tasks_json: str | None = None,
                 n_threads: int | None = None, ready_file: str | os.PathLike | None = None):
        self.private_dir = Path(private_dir).resolve()
        self.ready_file = Path(ready_file) if ready_file else None
        self.public_dir = Path(public_dir).resolve()
        self.tasks_json = tasks_json
        self.n_threads = n_threads
        self.scanner = ScannerConfig()
        self._init_lock = threading.Lock()
        self._httpd: socketserver.BaseServer | None = None
        self._thread: threading.Thread | None = None
        self.url: str | None = None
        self.phantom = None
        self.gt: dict[str, Any] | None = None
        self.private_dir.mkdir(parents=True, exist_ok=True)
        _chmod(self.private_dir, 0o700)
        self.public_dir.mkdir(parents=True, exist_ok=True)
        _chmod(self.public_dir, 0o755)
        self.ledger = Ledger(self.private_dir / "ledger.jsonl")
        if (self.private_dir / "gt.json").exists():
            self._load_episode()
            self._recover()

    # ----------------------------------------------------------- episode
    @property
    def initialized(self) -> bool:
        return self.gt is not None and self.ledger.initialized

    def _build_phantom(self, seed: int, layout_seed: int, grid_n: int,
                       phantom_kwargs: dict[str, Any] | None = None) -> Phantom:
        pkw = dict(phantom_kwargs or {})
        sample_kind = pkw.pop("sample", "bga")
        if sample_kind == "qfn":
            return generate_qfn_phantom(int(seed), layout_seed=layout_seed, **pkw)
        if sample_kind == "cupillar":
            return generate_cupillar_phantom(int(seed), layout_seed=layout_seed, **pkw)
        if sample_kind == "via":
            return generate_via_phantom(int(seed), layout_seed=layout_seed, **pkw)
        if sample_kind == "mar_porosity":
            return generate_mar_porosity_phantom(int(seed), layout_seed=layout_seed, **pkw)
        return generate_pcb_bga_phantom(int(seed), grid_n=grid_n, layout_seed=layout_seed, **pkw)

    def _load_episode(self) -> None:
        gt = json.loads((self.private_dir / "gt.json").read_text(encoding="utf-8"))
        self.gt = gt
        sc_ov = gt.get("scanner_overrides")
        if sc_ov:
            from dataclasses import replace
            valid_fields = {f.name for f in ScannerConfig.__dataclass_fields__.values()}
            self._ep_scanner = replace(self.scanner, **{k: v for k, v in sc_ov.items() if k in valid_fields})
        else:
            self._ep_scanner = self.scanner
        self.phantom = self._build_phantom(
            int(gt["seed"]), int(gt["layout_seed"]), int(gt.get("grid_n", 4)), gt.get("phantom_kwargs")
        )

    def _recover(self) -> None:
        for t in self.ledger.recover():
            self._remove_tree(self.public_dir / t.scan_id)
        shutil.rmtree(self.private_dir / "staging", ignore_errors=True)

    def initialize(self, seed: int, layout_seed: int | None = None, total_budget: float = TOTAL_BUDGET,
                   grid_n: int = 4, phantom_kwargs: dict[str, Any] | None = None,
                   with_coarse: bool = True, scanner_overrides: dict[str, Any] | None = None) -> dict:
        """Create the hidden world, ``gt.json``, the ledger and optionally the initial coarse scan."""
        with self._init_lock:
            if self.initialized or self.ledger.initialized:
                raise LedgerError("already_initialized", "an episode is already initialised in this private_dir", 409)
            layout_seed = int(seed if layout_seed is None else layout_seed)
            ph = self._build_phantom(int(seed), layout_seed, grid_n, phantom_kwargs)
            pkw_store = dict(phantom_kwargs or {})
            hidden = _hidden_params(int(seed))
            sc_use = self.scanner
            if scanner_overrides:
                from dataclasses import replace
                valid_fields = {f.name for f in ScannerConfig.__dataclass_fields__.values()}
                sc_use = replace(self.scanner, **{k: v for k, v in scanner_overrides.items() if k in valid_fields})
                if "cor_range_mm" in scanner_overrides:
                    lo, hi = scanner_overrides["cor_range_mm"]
                    rng_h = np.random.default_rng(np.random.SeedSequence([int(seed), 101]))
                    sign = 1.0 if rng_h.integers(0, 2) else -1.0
                    hidden["cor_offset_mm"] = float(sign * rng_h.uniform(float(lo), float(hi)))
            hidden["ring_cols"] = list(DetectorModel.create(sc_use, hidden["detector_seed"]).ring_cols)
            gt = {
                "schema": "vzct.gt/1",
                "seed": int(seed),
                "layout_seed": layout_seed,
                "grid_n": grid_n,
                "total_budget": float(total_budget),
                "hidden": hidden,
                "phantom": ph.metadata,
                "balls": ph.ground_truth_metrics(),
            }
            if pkw_store:
                gt["phantom_kwargs"] = pkw_store
            if scanner_overrides:
                gt["scanner_overrides"] = dict(scanner_overrides)
            p = self.private_dir / "gt.json"
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(gt, indent=2, default=float), encoding="utf-8")
            _chmod(tmp, 0o600)
            os.replace(tmp, p)
            self.gt, self.phantom, self._ep_scanner = gt, ph, sc_use
            self.ledger.init(total_budget)
            if not with_coarse:
                return {"scan_id": None, "status": "initialized"}
            return self._transact("coarse", dict(COARSE_PARAMS), "init:scan_00_coarse")

    # ----------------------------------------------------------- rendering
    def _require_init(self) -> None:
        if not self.initialized:
            raise LedgerError("not_initialized", "no episode is running (start a task first)", 409)

    def _render(self, kind: str, params: dict[str, Any], scan_id: str, out_dir: Path, scan_index: int) -> dict[str, Any]:
        hidden = self.gt["hidden"]
        noise_seed = int(np.random.SeedSequence([hidden["noise_seed_base"], 3, scan_index]).generate_state(1)[0])
        fp = frame_params(kind, params, self.scanner.sdd_mm)
        fp_sim = fp
        if kind == "reference":
            # Move the sample completely out of the beam for an open-beam reference projection.
            geo_sim = ({"sod_mm": params["sod_mm"], "odd_mm": params["odd_mm"]} if "sod_mm" in params
                       else {"zoom_m": params["zoom_m"], "sdd_mm": self.scanner.sdd_mm})
            fp_sim = FrameParams.build([0.0], stage_offset_mm=[1000.0, 0.0, 0.0], kvp=params["kvp"],
                                       time_s=params["time_s"], **geo_sim)
        proj = simulate_projections(
            self.phantom,
            fp_sim.angles_deg,
            frames=fp_sim,
            cor_offset_mm=hidden["cor_offset_mm"],
            scanner=getattr(self, "_ep_scanner", self.scanner),
            detector_seed=hidden["detector_seed"],
            noise_seed=noise_seed,
            n_threads=self.n_threads,
        )
        g = proj.geometry  # whitelisted re-pack below; proj.hidden is never touched
        fr = g["frames"]
        uniform_exp = fp.uniform_exposure
        dose = [frame_dose(kv, t) for kv, t in zip(fr["kvp"], fr["time_s"])]
        ts = proj.transmission_stats
        meta = {
            "schema": "vzct.scan_meta/2",
            "scan_id": scan_id,
            "kind": kind,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "projections_file": "projections.npy",
            "projections_kind": "counts",
            "flat_file": "flat.npy",
            "flat_shape": [int(s) for s in proj.flat.shape],
            "shape": [int(s) for s in proj.counts.shape],
            "dtype": "float32",
            "axes": ["view", "v (row, +z)", "u (col, +x)"],
            "trajectory_mode": "explicit" if "trajectory" in params else "circular",
            "angles_deg": [float(a) for a in fp.angles_deg],
            "geometry": {
                "zoom_m": float(g["zoom_m"]),
                "sdd_mm": float(g["sdd_mm"]),
                "sod_mm": float(g["sod_mm"]),
                "odd_mm": float(g["odd_mm"]),
                "det_rows": int(g["det_rows"]),
                "det_cols": int(g["det_cols"]),
                "det_pitch_mm": float(g["det_pitch_mm"]),
                "pixel_at_axis_mm": float(g["det_pitch_mm"] * g["sod_mm"] / g["sdd_mm"]),
                "fov_mm": float(g["fov_mm"]),
                "stage_offset_mm": [float(v) for v in g["stage_offset_mm"]],
                "nominal_axis_offset_mm": 0.0,
                "per_frame_geometry": bool(g["per_frame_geometry"]),
            },
            "frames": {
                "angle_deg": [float(a) for a in fp.angles_deg],
                "zoom_m": [float(v) for v in fr["zoom_m"]],
                "sod_mm": [float(v) for v in fr["sod_mm"]],
                "odd_mm": [float(v) for v in fr["odd_mm"]],
                "sdd_mm": [float(v) for v in fr["sdd_mm"]],
                "stage_offset_mm": [[float(c) for c in row] for row in fr["stage_offset_mm"]],
                "kvp": [float(v) for v in fr["kvp"]],
                "time_s": [float(v) for v in fr["time_s"]],
            },
            "exposure": {
                "kvp": float(fr["kvp"][0]) if uniform_exp else None,
                "time_s": float(fr["time_s"][0]) if uniform_exp else None,
                "time_s_total": round(float(sum(fr["time_s"])), 6),
                "dose_units_total": round(float(sum(dose)), 6),
                "flat_per_frame": bool(g["flat_per_frame"]),
                "cost_units": quote(kind, params),
            },
            "transmission": {
                **ts,
                "warning": starvation_warning(ts),
            },
            "request": {k: params[k] for k in sorted(params)},
            "conventions": CONVENTIONS,
        }
        assert_public(meta, "scan_meta.json")
        out_dir.mkdir(parents=True, exist_ok=False)
        np.save(out_dir / "projections.npy", np.ascontiguousarray(proj.counts, dtype=np.float32))
        np.save(out_dir / "flat.npy", np.ascontiguousarray(proj.flat, dtype=np.float32))
        (out_dir / "scan_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    @staticmethod
    def _remove_tree(p: Path) -> None:
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

    def _publish(self, staged: Path, final: Path) -> None:
        for f in staged.iterdir():
            _chmod(f, 0o644)
        _chmod(staged, 0o755)
        self._remove_tree(final)  # orphan of a rolled-back transaction
        try:
            os.replace(staged, final)
        except OSError:
            shutil.move(str(staged), str(final))

    def _log_private(self, text: str) -> None:
        try:
            with open(self.private_dir / "service.log", "a", encoding="utf-8") as f:
                f.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + text + "\n")
        except OSError:
            pass

    def _transact(self, kind: str, params: dict[str, Any], request_id: str) -> dict[str, Any]:
        cost = quote(kind, params)
        txn, fresh = self.ledger.reserve(request_id, kind, params, cost, scan_id_fmt="scan_{n:02d}_" + kind)
        if not fresh:
            resp = dict(txn.response or {})
            resp["idempotent_replay"] = True
            resp["remaining_budget"] = self.ledger.remaining()
            resp["locked"] = self.ledger.locked
            return resp
        staged = self.private_dir / "staging" / txn.scan_id
        final = self.public_dir / txn.scan_id
        scan_index = int(txn.scan_id.split("_")[1])
        try:
            self._remove_tree(staged)
            staged.parent.mkdir(parents=True, exist_ok=True)
            _chmod(staged.parent, 0o700)
            meta = self._render(kind, params, txn.scan_id, staged, scan_index)
            files = {f.name: sha256_file(f) for f in sorted(staged.iterdir())}
            self._publish(staged, final)
            resp = {
                "scan_id": txn.scan_id,
                "kind": kind,
                "request_id": request_id,
                "cost": txn.cost,
                "path": str(final),
                "params": params,
                "files": files,
                "meta": meta,
            }
            assert_public(resp)
            self.ledger.commit(txn, resp, files)
        except BaseException as e:
            self._log_private(f"render failed for {txn.scan_id}: {e!r}\n{traceback.format_exc()}")
            self._remove_tree(staged)
            self._remove_tree(final)
            self.ledger.rollback(txn, f"{type(e).__name__}")
            if isinstance(e, LedgerError):
                raise
            raise LedgerError("render_failed", f"{kind} failed and was rolled back (no charge)", 500) from None
        out = dict(resp)
        out["idempotent_replay"] = False
        out["remaining_budget"] = self.ledger.remaining()
        out["locked"] = self.ledger.locked
        return out

    # --------------------------------------------------------------- API
    def status(self) -> dict[str, Any]:
        scans = [
            {
                "scan_id": t.scan_id,
                "kind": t.kind,
                "params": t.params,
                "cost": t.cost,
                "path": (t.response or {}).get("path", str(self.public_dir / t.scan_id)),
                "ts": t.ts,
            }
            for t in self.ledger.committed()
        ]
        out = {
            "initialized": self.initialized,
            "total_budget": self.ledger.total_budget,
            "spent": self.ledger.spent(),
            "reserved": self.ledger.reserved(),
            "remaining_budget": self.ledger.remaining(),
            "locked": self.ledger.locked,
            "public_dir": str(self.public_dir),
            "scans": scans,
            "conventions": CONVENTIONS,
        }
        assert_public(out, "status")
        return out

    def quote_request(self, body: dict[str, Any]) -> dict[str, Any]:
        kind = body.get("kind")
        params = validate_params(kind, body)
        cost = quote(kind, params)
        rem = self.ledger.remaining()
        cl = self.clearance(kind, params)
        return {"kind": kind, "params": params, "cost": cost, "remaining_budget": rem,
                "affordable": True if rem is None else (cost <= rem + 1e-9),
                "locked": self.ledger.locked, "clearance_mm": round(cl.clearance_mm, 3), "collision": not cl.ok,
                "collision_reason": cl.reason, "clearance": cl.to_dict()}

    @property
    def sample_half_extent_xy_mm(self) -> list[float]:
        cache = getattr(self, "_half_extent_cache", None)
        if cache is None or cache[0] is not self.phantom:
            cache = (self.phantom, phantom_half_extent_xy(self.phantom, self.scanner))
            self._half_extent_cache = cache
        return list(cache[1])

    def clearance(self, kind: str, params: dict[str, Any]) -> ClearanceReport:
        half = [0.0, 0.0] if kind == "reference" else self.sample_half_extent_xy_mm
        return scan_clearance(kind, params, self.scanner, half)

    def _guard(self, kind: str, params: dict[str, Any]) -> dict[str, Any]:
        """Refuse (400 ``collision_risk``, before any reservation or charge) a scan that would hit the source/detector."""
        cl = self.clearance(kind, params)
        if not cl.ok:
            raise LedgerError("collision_risk", cl.reason, 400)
        return params

    def single_shot(self, body: dict[str, Any]) -> dict[str, Any]:
        """One projection at ``angle_deg``: the scan record plus that frame's preview, transmission and raw intensity."""
        self._require_init()
        params = self._guard("single_shot", validate_params("single_shot", body))
        r = self._transact("single_shot", params, body.get("request_id"))
        pv = build_preview(self.public_dir / r["scan_id"])
        view = pv["views"][0]
        out = dict(r)
        out["preview"] = view
        out["transmission"] = pv["transmission"]
        out["intensity"] = {"min": view["counts_min"], "max": view["counts_max"], "unit": "detected counts"}
        return out

    def reference(self, body: dict[str, Any]) -> dict[str, Any]:
        """Open-beam reference projection with the object moved out of the beam (0.25 units)."""
        self._require_init()
        params = self._guard("reference", validate_params("reference", body))
        r = self._transact("reference", params, body.get("request_id"))
        pv = build_preview(self.public_dir / r["scan_id"])
        view = pv["views"][0]
        out = dict(r)
        out["preview"] = view
        out["transmission"] = pv["transmission"]
        out["intensity"] = {"min": view["counts_min"], "max": view["counts_max"], "unit": "detected counts"}
        return out

    def scout(self, body: dict[str, Any]) -> dict[str, Any]:
        """Legacy two-view (0 and 90 deg) positioning exposure."""
        self._require_init()
        return self._transact("scout", self._guard("scout", validate_params("scout", body)), body.get("request_id"))

    def acquire(self, body: dict[str, Any]) -> dict[str, Any]:
        self._require_init()
        return self._transact("acquire", self._guard("acquire", validate_params("acquire", body)), body.get("request_id"))

    def lock(self, body: dict[str, Any] | None = None) -> dict[str, Any]:
        self._require_init()
        changed = self.ledger.lock((body or {}).get("request_id"))
        return {"locked": True, "changed": changed, "remaining_budget": self.ledger.remaining()}

    def preview(self, scan_id: str, raw: bool = False, frame_index: int | None = None) -> dict[str, Any]:
        self._require_init()
        known = {t.scan_id for t in self.ledger.committed()}
        if scan_id not in known:
            raise LedgerError("unknown_scan", f"no committed scan {scan_id!r}", 404)
        return build_preview(self.public_dir / scan_id, raw=raw, frame_index=frame_index)

    def ledger_records(self) -> dict[str, Any]:
        """The raw ledger records, for the grader's post-episode collection.

        The ledger holds requests, costs, file hashes and the (already public) cached
        responses, never ground truth; :func:`assert_public` re-checks this before sending.
        """
        self._require_init()
        records = []
        with open(self.ledger.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        break  # torn final line (see Ledger._replay)
        return {"records": records}

    def start_task(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.tasks_json:
            raise LedgerError("not_supported", "service was not started with --tasks-json", 404)
        task_id = body.get("task_id")
        if not isinstance(task_id, str) or not task_id.replace("_", "").replace("-", "").isalnum():
            raise LedgerError("bad_parameter", "invalid task_id", 400)
        marker = self.private_dir / "task_id"
        if self.initialized:
            if marker.exists() and marker.read_text().strip() == task_id:
                return {"task_id": task_id, "started": False}
            raise LedgerError("already_initialized", "another task is already running", 409)
        tasks = json.loads(Path(self.tasks_json).read_text(encoding="utf-8"))
        if task_id not in tasks:
            raise LedgerError("unknown_task", f"unknown task {task_id!r}", 404)
        t = tasks[task_id]
        pkw = {k: t[k] for k in ("sample", "pitch_mm", "board_size_mm", "board_thickness_mm", "pad_thickness_mm",
                                 "micro_only", "crack_mode", "all_pass", "qfn_mode", "borderline_vf", "mar_pass",
                                 "interfacial_voids", "ball_truncation", "void_shape", "interfacial_cap_voids",
                                 "irregular_voids", "subres_micro_voids") if k in t}
        self.initialize(int(t["seed"]), t.get("layout_seed"), float(t.get("total_budget", TOTAL_BUDGET)),
                        int(t.get("grid_n", 4)), phantom_kwargs=pkw,
                        with_coarse=bool(t.get("with_coarse", False)),
                        scanner_overrides=t.get("scanner_overrides"))
        marker.write_text(task_id)
        self.mark_ready()
        return {"task_id": task_id, "started": True}

    def mark_ready(self) -> None:
        """Create (episode initialised) or remove (no episode) the ``--ready-file`` marker."""
        if self.ready_file is None:
            return
        if self.initialized:
            self.ready_file.parent.mkdir(parents=True, exist_ok=True)
            self.ready_file.write_text("")
            _chmod(self.ready_file, 0o644)
        else:
            self.ready_file.unlink(missing_ok=True)

    # -------------------------------------------------------------- HTTP
    def handle(self, method: str, raw_path: str, body: dict[str, Any] | None) -> tuple[int, dict[str, Any]]:
        u = urlsplit(raw_path)
        try:
            if method == "GET" and u.path == "/health":
                out = {"service": "ctsim", "initialized": self.initialized}
            elif method == "GET" and u.path == "/status":
                out = self.status()
            elif method == "GET" and u.path == "/preview":
                q = parse_qs(u.query)
                fi_raw = q.get("frame_index", [None])[0]
                fi = int(fi_raw) if fi_raw is not None else None
                out = self.preview(q.get("scan_id", [""])[0], raw=q.get("raw", ["0"])[0] in ("1", "true"),
                                   frame_index=fi)
            elif method == "GET" and u.path == "/ledger":
                out = self.ledger_records()
            elif method == "POST" and u.path == "/quote":
                out = self.quote_request(body or {})
            elif method == "POST" and u.path == "/single_shot":
                out = self.single_shot(body or {})
            elif method == "POST" and u.path == "/reference":
                out = self.reference(body or {})
            elif method == "POST" and u.path == "/scout":
                out = self.scout(body or {})
            elif method == "POST" and u.path == "/acquire":
                out = self.acquire(body or {})
            elif method == "POST" and u.path == "/lock":
                out = self.lock(body or {})
            elif method == "POST" and u.path == "/start_task":
                out = self.start_task(body or {})
            else:
                return 404, {"ok": False, "error": {"code": "not_found", "message": f"{method} {u.path}"}}
            assert_public(out)
            return 200, {"ok": True, **out}
        except LedgerError as e:
            return e.status, {"ok": False, "error": e.to_dict()}
        except Exception as e:  # never leak internals
            self._log_private(f"internal error on {method} {u.path}: {e!r}\n{traceback.format_exc()}")
            return 500, {"ok": False, "error": {"code": "internal_error", "message": "internal error"}}

    def _make_handler(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "ctsim/1"

            def address_string(self) -> str:  # Unix sockets have no (host, port)
                return self.client_address[0] if isinstance(self.client_address, tuple) and self.client_address else "unix"

            def log_message(self, fmt, *args):  # quiet
                pass

            def _reply(self, status: int, payload: dict[str, Any]) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.close_connection = True

            def do_GET(self):
                self._reply(*service.handle("GET", self.path, None))

            def do_POST(self):
                if getattr(service, "gui_only", False):
                    import socket
                    import struct
                    if hasattr(socket, "SO_PEERCRED"):
                        cred = self.connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
                        _, peer_uid, _ = struct.unpack("3i", cred)
                        if peer_uid != os.getuid():
                            return self._reply(403, {"ok": False, "error": {"code": "gui_only",
                                "message": "acquisitions must be performed via the VZCT Scan Console GUI"}})
                n = int(self.headers.get("Content-Length") or 0)
                if n > 65536:
                    return self._reply(413, {"ok": False, "error": {"code": "too_large", "message": "body too large"}})
                try:
                    body = json.loads(self.rfile.read(n).decode() or "{}") if n else {}
                    if not isinstance(body, dict):
                        raise ValueError
                except (ValueError, UnicodeDecodeError):
                    return self._reply(400, {"ok": False, "error": {"code": "bad_json", "message": "body must be a JSON object"}})
                self._reply(*service.handle("POST", self.path, body))

        return Handler

    def bind(self, host: str = "127.0.0.1", port: int = 0, unix_socket: str | None = None,
             socket_mode: int = 0o666):
        handler = self._make_handler()
        if unix_socket:
            if not hasattr(socketserver, "UnixStreamServer"):
                raise RuntimeError("Unix sockets are not available on this platform; use --port")

            class UnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
                daemon_threads = True

            if os.path.exists(unix_socket):
                os.unlink(unix_socket)
            self._httpd = UnixHTTPServer(unix_socket, handler)
            _chmod(Path(unix_socket), socket_mode)
            self.url = f"unix://{unix_socket}"
        else:
            if host not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("the instrument service binds to loopback only")
            self._httpd = ThreadingHTTPServer((host, port), handler)
            self._httpd.daemon_threads = True
            self.url = f"http://{host}:{self._httpd.server_address[1]}"
        return self

    def start(self, host: str = "127.0.0.1", port: int = 0, unix_socket: str | None = None) -> "InstrumentService":
        """Serve in a background thread (tests, embedding)."""
        self.bind(host, port, unix_socket)
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="ctsim-http", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def client(self, **kw) -> InstrumentClient:
        return InstrumentClient(self.url, **kw)


def init_episode(
    seed: int,
    layout_seed: int | None,
    private_dir: str | os.PathLike,
    public_dir: str | os.PathLike,
    total_budget: float = TOTAL_BUDGET,
    grid_n: int = 4,
    n_threads: int | None = None,
    phantom_kwargs: dict[str, Any] | None = None,
    scanner_overrides: dict[str, Any] | None = None,
) -> InstrumentService:
    """Initialise an episode (phantom, ``gt.json``, ledger, ``scan_00_coarse``) and return the loaded service."""
    svc = InstrumentService(private_dir, public_dir, n_threads=n_threads)
    svc.initialize(seed, layout_seed, total_budget, grid_n, phantom_kwargs=phantom_kwargs,
                   scanner_overrides=scanner_overrides)
    return svc


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vzctsim.service", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("init", help="initialise an episode (seed via --seed or one JSON line on stdin)")
    a.add_argument("--private-dir", required=True)
    a.add_argument("--public-dir", required=True)
    a.add_argument("--seed", type=int)
    a.add_argument("--layout-seed", type=int)
    a.add_argument("--total-budget", type=float, default=TOTAL_BUDGET)
    a.add_argument("--grid-n", type=int, default=4)

    s = sub.add_parser("serve", help="serve the instrument API")
    s.add_argument("--private-dir", required=True)
    s.add_argument("--public-dir", required=True)
    g = s.add_mutually_exclusive_group()
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--unix-socket")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--tasks-json", help="private {task_id: {seed, layout_seed}} map enabling POST /start_task")
    s.add_argument("--seed-stdin", action="store_true",
                   help="read {seed, layout_seed[, total_budget]} as one JSON line on stdin and initialise if needed")
    s.add_argument("--url-file", help="write the bound URL here (useful with --port 0)")
    s.add_argument("--threads", type=int)
    s.add_argument("--ready-file", help="created once an episode is initialised (e.g. /run/ctsim/ready)")
    s.add_argument("--socket-mode", type=lambda v: int(v, 8), default=0o666,
                   help="octal permissions for --unix-socket (default 0666)")
    s.add_argument("--gui-only", action="store_true",
                   help="reject POST mutations on the Unix socket unless peer UID matches the service user")
    s.add_argument("--start-fifo", help="FIFO path where vzct-start writes <task_id> to start task & GUI console")
    args = ap.parse_args(argv)

    if args.cmd == "init":
        if args.seed is None:
            cfg = json.loads(sys.stdin.readline())
            seed, layout = int(cfg["seed"]), cfg.get("layout_seed")
        else:
            seed, layout = args.seed, args.layout_seed
        svc = init_episode(seed, layout, args.private_dir, args.public_dir, args.total_budget, args.grid_n)
        st = svc.status()
        print(json.dumps({"remaining_budget": st["remaining_budget"], "scans": [x["scan_id"] for x in st["scans"]]}))
        return 0

    svc = InstrumentService(args.private_dir, args.public_dir, tasks_json=args.tasks_json, n_threads=args.threads,
                           ready_file=args.ready_file)
    svc.gui_only = bool(args.gui_only)
    if args.seed_stdin and not svc.initialized:
        cfg = json.loads(sys.stdin.readline())
        svc.initialize(int(cfg["seed"]), cfg.get("layout_seed"), float(cfg.get("total_budget", TOTAL_BUDGET)))
    svc.bind(args.host, args.port if not args.unix_socket else 0, args.unix_socket, socket_mode=args.socket_mode)
    svc.mark_ready()  # after bind: a present marker implies a listening socket
    if args.start_fifo:
        import subprocess
        fifo = Path(args.start_fifo)
        if fifo.exists():
            fifo.unlink()
        os.mkfifo(fifo, 0o622)
        _chmod(fifo, 0o622)
        gui_proc: list[subprocess.Popen | None] = [None]

        def _watch_start() -> None:
            while True:
                try:
                    with fifo.open("r", encoding="utf-8", errors="replace") as fh:
                        for raw in fh:
                            tid = raw.strip()
                            if not tid:
                                continue
                            try:
                                svc.start_task({"task_id": tid})
                            except (LedgerError, ValueError, KeyError) as e:
                                if not (isinstance(e, LedgerError) and e.status == 409):
                                    print(f"start_fifo {tid!r} error: {e}", file=sys.stderr, flush=True)
                                    continue
                            p = gui_proc[0]
                            if p is None or p.poll() is not None:
                                default_atspi = (
                                    "unix:path=/run/vzct-atspi/bus_0"
                                    if Path("/run/vzct-atspi/bus_0").exists()
                                    else "unix:path=/run/user/1000/at-spi/bus_0"
                                )
                                env = dict(
                                    os.environ,
                                    DISPLAY=os.environ.get("DISPLAY", ":0"),
                                    QT_LINUX_ACCESSIBILITY_ALWAYS_ON="1",
                                    AT_SPI_BUS_ADDRESS=os.environ.get("AT_SPI_BUS_ADDRESS", default_atspi),
                                )
                                logf = open(Path(args.private_dir) / "console.log", "ab")
                                gui_cmd = ["/usr/local/bin/vzct-console", "--url", svc.url,
                                           "--public-dir", str(args.public_dir), "--maximized"]
                                if args.gui_only:
                                    gui_cmd.append("--no-trajectory")
                                gui_proc[0] = subprocess.Popen(
                                    gui_cmd,
                                    env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                                )
                except Exception as e:  # noqa: BLE001
                    print(f"start_fifo watcher error: {e}", file=sys.stderr, flush=True)

        threading.Thread(target=_watch_start, name="ctsim-start-fifo", daemon=True).start()
    if args.url_file:
        Path(args.url_file).write_text(svc.url)
    print(f"ctsim serving on {svc.url}", flush=True)
    try:
        svc.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        svc.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
