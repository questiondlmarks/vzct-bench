"""Reconstruction CLI scaffolding: one public scan directory -> metric ``.nii.gz``.

    python -m vzctsim.recon_cli --scan-dir /var/lib/ctsim/public/scan_00_coarse \
        --out ~/work/initial_recon.nii.gz --cor-u 0.0 --cor-v 0.0 \
        --roi-center 0 0 0 --shape 128 128 128 [--voxel-size 0.055]

Reads only ``scan_meta.json`` + ``projections.npy`` (+ ``flat.npy``) of the scan and calls
:func:`vzctsim.recon.reconstruct_fdk_cpu`.  It does **not** estimate the rotation-axis
offset, correct artifacts or read any ground truth: ``--cor-u`` / ``--cor-v`` are the
calibration values *you* supply, and ``--projections`` lets you substitute your own
corrected line integrals.

Conventions (see ``scan_meta.json`` -> ``conventions``):

* ``--cor-u MM``: lab-x position of the rotation axis, i.e. where the axis projects along
  ``u`` expressed at the axis (iso-centre) plane.  The nominal value is ``0``.
* ``--cor-v MM``: vertical detector (principal point) offset expressed at the axis plane;
  the projections are resampled by ``-cor_v / pixel_at_axis`` rows before FDK.
* ``--roi-center X Y Z`` (mm, object/LPS frame) — default: the point on the rotation axis,
  ``-stage_offset_mm``.  ``--shape NZ NY NX`` — voxel counts in array order ``[z, y, x]``.
* Per-angle Variable-Zoom scans: the per-frame nominal ``sod_mm`` (R1), ``sdd_mm`` (R1 + R2) /
  ``zoom_m`` and ``stage_offset_mm`` in ``scan_meta.json -> frames`` are used automatically (true per-view FDK, NumPy backend);
  ``flat.npy`` may be one flat ``(nv, nu)`` or one per view ``(K, nv, nu)``.
* Output: float32 linear attenuation (mm^-1) with spacing/origin in mm, identity direction
  (object frame == ITK LPS).  A ``<out>.json`` provenance sidecar is written next to it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .recon import reconstruct_fdk_cpu, save_recon_nifti


def load_scan(scan_dir: Path) -> tuple[dict, np.ndarray]:
    meta = json.loads((scan_dir / "scan_meta.json").read_text(encoding="utf-8"))
    counts = np.load(scan_dir / meta.get("projections_file", "projections.npy"))
    kind = meta.get("projections_kind", "counts")
    if kind == "counts":
        flat = np.load(scan_dir / meta.get("flat_file", "flat.npy"))
        li = -np.log(np.maximum(counts, 0.5) / (flat[None] if flat.ndim == 2 else flat))
    elif kind == "line_integrals":
        li = counts
    else:
        raise ValueError(f"unsupported projections_kind {kind!r}")
    return meta, np.ascontiguousarray(li, dtype=np.float32)


def scan_geometry(meta: dict) -> dict:
    """Per-view nominal geometry of a scan: ``sod_mm (K,)`` (R1), ``sdd_mm (K,)`` (R1 + R2), ``zoom_m (K,)``,
    ``stage_offset_mm (K, 3)``, ``tau_mm (K,)`` (pixel at the axis) and ``per_frame`` (whether the geometry
    varies between views).

    Uses ``scan_meta.json -> frames`` when present, else the scalar ``geometry`` (older scans)."""
    g = meta["geometry"]
    k = len(meta["angles_deg"])
    fr = meta.get("frames") or {}
    sdd = np.asarray(fr["sdd_mm"], dtype=np.float64) if "sdd_mm" in fr else np.full(k, float(g["sdd_mm"]))
    if "sod_mm" in fr and "sdd_mm" in fr:
        sod = np.asarray(fr["sod_mm"], dtype=np.float64)
        zoom = sdd / sod
    else:
        zoom = np.asarray(fr["zoom_m"], dtype=np.float64) if "zoom_m" in fr else np.full(k, float(g["zoom_m"]))
        sod = sdd / zoom if "zoom_m" in fr else np.full(k, float(g["sod_mm"]))
    stage = (np.asarray(fr["stage_offset_mm"], dtype=np.float64) if "stage_offset_mm" in fr
             else np.tile(np.asarray(g["stage_offset_mm"], dtype=np.float64), (k, 1)))
    if zoom.shape != (k,) or sdd.shape != (k,) or stage.shape != (k, 3):
        raise ValueError("scan_meta.json frames do not match angles_deg")
    per_frame = not (np.all(sod == sod[0]) and np.all(sdd == sdd[0]) and np.all(stage == stage[:1]))
    return {"sod_mm": sod, "sdd_mm": sdd, "zoom_m": zoom, "stage_offset_mm": stage,
            "tau_mm": g["det_pitch_mm"] * sod / sdd, "per_frame": bool(per_frame)}


def shift_rows(li: np.ndarray, shift_px) -> np.ndarray:
    """Sub-pixel shift of every projection along ``v`` (rows) by ``shift_px`` (scalar or per view; linear,
    edge-padded)."""
    shifts = np.broadcast_to(np.asarray(shift_px, dtype=np.float64), (li.shape[0],))
    if np.all(np.abs(shifts) < 1e-9):
        return li
    from scipy.ndimage import shift as nd_shift

    if np.all(shifts == shifts[0]):
        return np.ascontiguousarray(nd_shift(li, (0.0, float(shifts[0]), 0.0), order=1, mode="nearest"), dtype=np.float32)
    out = np.empty_like(li, dtype=np.float32)
    for v in np.unique(shifts):
        idx = np.flatnonzero(shifts == v)
        out[idx] = nd_shift(li[idx], (0.0, float(v), 0.0), order=1, mode="nearest")
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m vzctsim.recon_cli", description="FDK reconstruction of one scan to NIfTI.")
    ap.add_argument("--scan-dir", required=True, type=Path, help="public scan directory (scan_meta.json, projections.npy)")
    ap.add_argument("--out", required=True, type=Path, help="output .nii.gz")
    ap.add_argument("--cor-u", type=float, default=0.0, help="optional horizontal geometry override (mm)")
    ap.add_argument("--cor-v", type=float, default=0.0, help="optional vertical geometry override (mm)")
    ap.add_argument("--roi-center", type=float, nargs=3, metavar=("X", "Y", "Z"), help="ROI centre in mm (default: on axis)")
    ap.add_argument("--shape", type=int, nargs=3, metavar=("NZ", "NY", "NX"), default=[128, 128, 128])
    ap.add_argument("--voxel-size", type=float, nargs="+", metavar="MM",
                    help="isotropic size or SX SY SZ in mm (default: detector pixel at the axis)")
    ap.add_argument("--window", default="shepp-logan", choices=["ram-lak", "shepp-logan", "cosine", "hann"])
    ap.add_argument("--backend", default="auto", choices=["auto", "numpy", "rtk"])
    ap.add_argument("--threads", type=int)
    ap.add_argument("--projections", type=Path,
                    help="optional .npy of custom line integrals (K, nv, nu)")
    ap.add_argument("--frame-offsets", type=Path,
                    help="optional .npy of shape (K, 2) geometry override")
    ap.add_argument("--detector-tilt-deg", type=float, default=0.0,
                    help="optional in-plane angle override (deg)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()
    meta, li = load_scan(args.scan_dir)
    if args.projections is not None:
        li = np.ascontiguousarray(np.load(args.projections), dtype=np.float32)
        if li.shape != tuple(meta["shape"]):
            raise SystemExit(f"--projections shape {li.shape} != scan shape {tuple(meta['shape'])}")
    g = meta["geometry"]
    sg = scan_geometry(meta)
    tau = sg["tau_mm"]
    li = shift_rows(li, -args.cor_v / tau)

    if args.voxel_size is None:
        vs: float | list[float] = float(tau.min())
    elif len(args.voxel_size) in (1, 3):
        vs = args.voxel_size[0] if len(args.voxel_size) == 1 else list(args.voxel_size)
    else:
        raise SystemExit("--voxel-size takes 1 or 3 values")
    per_frame = sg["per_frame"]
    stage = sg["stage_offset_mm"] if per_frame else sg["stage_offset_mm"][0]
    center = args.roi_center if args.roi_center is not None else [float(-s) for s in sg["stage_offset_mm"].mean(axis=0)]
    frame_offsets = None
    if args.frame_offsets is not None:
        frame_offsets = np.asarray(np.load(args.frame_offsets), dtype=np.float64)
        if frame_offsets.shape != (int(meta["shape"][0]), 2):
            raise SystemExit(f"--frame-offsets shape {frame_offsets.shape} != ({meta['shape'][0]}, 2)")
    needs_numpy = per_frame or frame_offsets is not None or abs(args.detector_tilt_deg) > 1e-9
    backend = "numpy" if needs_numpy and args.backend == "auto" else args.backend
    if needs_numpy and backend == "rtk":
        raise SystemExit("per-frame geometry / frame-offsets / detector-tilt need --backend numpy (or auto)")

    res = reconstruct_fdk_cpu(
        li,
        meta["angles_deg"],
        sg["sod_mm"] if per_frame else float(sg["sod_mm"][0]),
        sg["sdd_mm"] if per_frame else float(sg["sdd_mm"][0]),
        g["det_pitch_mm"],
        shape=tuple(args.shape),
        voxel_size_mm=vs,
        center_mm=center,
        stage_offset_mm=stage,
        cor_offset_mm=args.cor_u,
        window=args.window,
        backend=backend,
        n_threads=args.threads,
        truncation_taper=True,
        frame_offsets_mm=frame_offsets,
        detector_tilt_deg=args.detector_tilt_deg,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_recon_nifti(args.out, res)
    dt = time.perf_counter() - t0
    prov = {
        "tool": "vzctsim.recon_cli",
        "scan_dir": str(args.scan_dir),
        "scan_id": meta.get("scan_id"),
        "out": str(args.out),
        "cor_u_mm": args.cor_u,
        "cor_v_mm": args.cor_v,
        "roi_center_mm": [float(c) for c in center],
        "shape_zyx": list(args.shape),
        "spacing_mm_xyz": list(res.spacing_mm),
        "origin_mm_xyz": list(res.origin_mm),
        "window": args.window,
        "backend": res.backend,
        "per_frame_geometry": per_frame,
        "n_views": int(li.shape[0]),
        "zoom_m_range": [float(sg["zoom_m"].min()), float(sg["zoom_m"].max())],
        "sod_mm_range": [float(sg["sod_mm"].min()), float(sg["sod_mm"].max())],
        "odd_mm_range": [float((sg["sdd_mm"] - sg["sod_mm"]).min()), float((sg["sdd_mm"] - sg["sod_mm"]).max())],
        "custom_projections": str(args.projections) if args.projections else None,
        "seconds": round(dt, 3),
    }
    name = args.out.name
    stem = name[: -len(".nii.gz")] if name.endswith(".nii.gz") else args.out.stem
    (args.out.parent / f"{stem}.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps(prov))
    return 0


if __name__ == "__main__":
    sys.exit(main())
