"""Pure-CPU FDK cone-beam reconstruction (NumPy backend, optional ITK/RTK backend).

Geometry follows :mod:`vzctsim.physics` (rotation axis ``z``, focal spot at ``(0,-SOD,0)``,
detector rows grow with ``+z``).  The reconstruction grid is defined in *object*
coordinates: ``shape = (nz, ny, nx)``, ``origin_mm = (x, y, z)`` centre of voxel
``[0,0,0]``.  ``cor_offset_mm`` is the assumed axis offset; ``stage_offset_mm`` is the stage
position reported by the scanner for that acquisition.

Variable-Zoom trajectories: ``zoom_m`` / ``sod_mm``, ``sdd_mm`` (``R1 + R2``) and ``stage_offset_mm``
may be per-frame arrays (``(K,)`` / ``(K, 3)``).  The NumPy backend filters every view at its own iso-centre
pixel size and back-projects it with its own magnification and stage position, so each view
contributes in absolute (mm^-1) units; scalar inputs behave exactly as before.

Only full circular scans (>= 360 deg, equally spaced) are weighted correctly; no Parker
short-scan weights are applied.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Filtering
# ---------------------------------------------------------------------------
def _ramp_kernel_freq(n_pad: int, tau: float, window: str) -> np.ndarray:
    """Discrete (spatially band-limited) Ram-Lak kernel response with optional apodisation."""
    n = np.concatenate([np.arange(0, n_pad // 2 + 1), np.arange(-(n_pad // 2) + 1, 0)])
    h = np.zeros(n_pad)
    h[0] = 1.0 / (4.0 * tau * tau)
    odd = (n % 2) == 1
    h[odd] = -1.0 / (np.pi * n[odd] * tau) ** 2
    H = np.real(np.fft.rfft(h)) * tau  # includes the du integration weight
    f = np.fft.rfftfreq(n_pad)  # cycles/sample in [0, 0.5]
    if window in ("ram-lak", "ramlak", "none"):
        pass
    elif window == "shepp-logan":
        x = np.pi * f
        H *= np.where(f == 0, 1.0, np.sin(x) / np.where(x == 0, 1.0, x))
    elif window == "cosine":
        H *= np.cos(np.pi * f)
    elif window == "hann":
        H *= 0.5 * (1.0 + np.cos(2.0 * np.pi * f))
    else:
        raise ValueError(f"unknown filter window {window!r}")
    return H


def _pad_truncated(rows: np.ndarray, n_pad: int, taper: int) -> np.ndarray:
    """Pad detector rows to ``n_pad`` columns using edge values with a cosine taper (truncation correction)."""
    k, nv, nu = rows.shape
    out = np.zeros((k, nv, n_pad), dtype=np.float32)
    out[..., :nu] = rows
    taper = min(taper, (n_pad - nu) // 2)
    if taper > 0:
        w = 0.5 * (1.0 + np.cos(np.pi * (np.arange(1, taper + 1) / taper)))  # 1 -> 0
        out[..., nu : nu + taper] = rows[..., -1:] * w
        out[..., n_pad - taper :] = rows[..., :1] * w[::-1]
    return out


def filter_projections(
    proj: np.ndarray, sod_mm: float, sdd_mm: float, pitch_mm: float, window: str = "shepp-logan", truncation_taper: bool = True
) -> np.ndarray:
    """Cosine pre-weighting + row-wise ramp filtering (detector scaled to the isocentre)."""
    k, nv, nu = proj.shape
    tau = pitch_mm * sod_mm / sdd_mm
    u = (np.arange(nu) - (nu - 1) / 2.0) * tau
    v = (np.arange(nv) - (nv - 1) / 2.0) * tau
    V, U = np.meshgrid(v, u, indexing="ij")
    cosw = (sod_mm / np.sqrt(sod_mm**2 + U**2 + V**2)).astype(np.float32)
    p = proj.astype(np.float32) * cosw[None]
    n_pad = int(2 ** math.ceil(math.log2(max(64, 2 * nu + (nu if truncation_taper else 0)))))
    p = _pad_truncated(p, n_pad, taper=nu // 2 if truncation_taper else 0)
    H = _ramp_kernel_freq(n_pad, tau, window).astype(np.float32)
    q = np.fft.irfft(np.fft.rfft(p, axis=-1) * H, n=n_pad, axis=-1)[..., :nu]
    return np.ascontiguousarray(q, dtype=np.float32)


# ---------------------------------------------------------------------------
# Back-projection
# ---------------------------------------------------------------------------
@dataclass
class ReconResult:
    volume: np.ndarray  # (nz, ny, nx) float32, linear attenuation [mm^-1]
    spacing_mm: tuple[float, float, float]  # (sx, sy, sz)
    origin_mm: tuple[float, float, float]  # (x, y, z) of voxel [0,0,0]
    backend: str


def roi_grid(center_mm: Sequence[float], shape: Sequence[int], voxel_size_mm: float | Sequence[float]):
    """Return ``(origin_mm, spacing)`` of a grid with ``shape=(nz,ny,nx)`` centred on ``center_mm=(x,y,z)``."""
    vs = np.broadcast_to(np.asarray(voxel_size_mm, dtype=np.float64), (3,))
    nz, ny, nx = shape
    n_xyz = np.array([nx, ny, nz], dtype=np.float64)
    origin = np.asarray(center_mm, dtype=np.float64) - 0.5 * (n_xyz - 1) * vs
    return tuple(float(o) for o in origin), tuple(float(s) for s in vs)


def _backproject_numpy(
    q: np.ndarray,
    angles_rad: np.ndarray,
    sod,
    sdd,
    pitch: float,
    shape,
    spacing,
    origin,
    stage,
    cor: float,
    n_threads: int,
    frame_offsets_mm: np.ndarray | None = None,
) -> np.ndarray:
    """Voxel-driven FDK back-projection; ``sod`` / ``sdd`` may be ``(K,)`` and ``stage`` ``(K, 3)`` (per view)."""
    k, nv, nu = q.shape
    nz, ny, nx = shape
    sods = np.broadcast_to(np.asarray(sod, dtype=np.float64), (k,))
    sdds = np.broadcast_to(np.asarray(sdd, dtype=np.float64), (k,))
    stages = np.broadcast_to(np.asarray(stage, dtype=np.float64), (k, 3)) if np.ndim(stage) == 1 \
        else np.asarray(stage, dtype=np.float64)
    fo = np.zeros((k, 2), dtype=np.float64) if frame_offsets_mm is None \
        else np.broadcast_to(np.asarray(frame_offsets_mm, dtype=np.float64), (k, 2))
    xs0 = origin[0] + spacing[0] * np.arange(nx)
    ys0 = origin[1] + spacing[1] * np.arange(ny)
    zs0 = origin[2] + spacing[2] * np.arange(nz)
    Y0, X0 = np.meshgrid(ys0, xs0, indexing="ij")
    X0 = X0.ravel()
    Y0 = Y0.ravel()
    n2 = X0.size
    cu, cv = (nu - 1) / 2.0, (nv - 1) / 2.0
    uniform_stage = bool(np.all(stages == stages[:1]))
    if uniform_stage:  # hoisted (bit-identical to the scalar-stage implementation)
        Xu, Yu = X0 + stages[0, 0], Y0 + stages[0, 1]

    def work(view_ids) -> np.ndarray:
        acc = np.zeros((n2, nz), dtype=np.float32)
        qpad = np.zeros((nv + 2, nu + 2), dtype=np.float32)
        for i in view_ids:
            st = stages[i]
            sod_i = float(sods[i])
            tau = pitch * sod_i / float(sdds[i])
            if uniform_stage:
                X, Y = Xu, Yu
            else:
                X, Y = X0 + st[0], Y0 + st[1]
            zz = (zs0 + st[2]).astype(np.float32)[None, :] / np.float32(tau)
            th = angles_rad[i]
            c, s = math.cos(th), math.sin(th)
            lx = c * X - s * Y + cor
            depth = s * X + c * Y + sod_i
            mag = sod_i / depth
            fu = lx * mag / tau + float(fo[i, 0]) / pitch + cu + 1.0  # +1: zero guard column
            ok_u = (fu >= 0.0) & (fu <= nu + 1.0 - 1e-6)
            fu = np.clip(fu, 0.0, nu + 1.0 - 1e-6)
            iu = fu.astype(np.int64)
            wu = (fu - iu).astype(np.float32)
            qpad[1:-1, 1:-1] = q[i]
            # Column (u) interpolation for every (x, y) column of voxels -> (n2, nv + 2)
            col = qpad[:, iu] * (1.0 - wu) + qpad[:, iu + 1] * wu
            col = np.ascontiguousarray(col.T)
            col[~ok_u] = 0.0
            w2 = (mag * mag).astype(np.float32)
            fv = mag.astype(np.float32)[:, None] * zz + np.float32(cv + 1.0 + float(fo[i, 1]) / pitch)
            np.clip(fv, 0.0, nv + 1.0 - 1e-4, out=fv)
            iv = fv.astype(np.int64)
            wv = fv - iv
            lo = np.take_along_axis(col, iv, axis=1)
            hi = np.take_along_axis(col, iv + 1, axis=1)
            acc += (lo + (hi - lo) * wv) * w2[:, None]
        return acc

    chunks = [list(range(t, k, n_threads)) for t in range(n_threads)] if n_threads > 1 else [list(range(k))]
    if len(chunks) > 1:
        with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
            parts = list(ex.map(work, chunks))
        acc = np.sum(parts, axis=0)
    else:
        acc = work(chunks[0])
    vol = acc.reshape(ny, nx, nz).transpose(2, 0, 1)
    return np.ascontiguousarray(vol)


def _angular_weight(angles_rad: np.ndarray) -> float:
    span = 2.0 * np.pi
    return 0.5 * span / len(angles_rad)


def rtk_available() -> bool:
    try:
        from itk import RTK  # noqa: F401

        return True
    except Exception:
        return False


def _reconstruct_rtk(proj, angles_deg, sod, sdd, pitch, shape, spacing, origin, stage, cor, window):
    """ITK/RTK ``FDKConeBeamReconstructionFilter`` path (CPU).

    Mapping to RTK: RTK rotates about its ``y`` axis with source at ``+z`` for angle 0.
    We map object ``(x, y, z)`` -> RTK ``(x, z, -y)``.  The stage offset and the assumed
    COR are folded into the volume origin (stage) and the projection offset (COR).
    """
    import itk
    from itk import RTK as rtk

    nz, ny, nx = shape
    k, nv, nu = proj.shape
    geo = rtk.ThreeDCircularProjectionGeometry.New()
    for a in angles_deg:
        # In the object frame the source sits at Rz(-theta)(0,-SOD,0) = SOD(-sin, -cos, 0) and
        # the detector u axis is (cos, -sin, 0).  Mapped to RTK (x, z, -y) this is the RTK
        # source R_y(phi)(0,0,SID) with phi = -theta.  The rotation axis sits at lab
        # x = +cor, i.e. source and detector origin are both offset by -cor along u.
        geo.AddProjection(sod, sdd, float(-a), float(-cor), 0.0, 0.0, 0.0, float(-cor), 0.0)
    img = itk.image_from_array(np.ascontiguousarray(proj.astype(np.float32)))
    img.SetSpacing([pitch, pitch, 1.0])
    img.SetOrigin([-(nu - 1) / 2.0 * pitch, -(nv - 1) / 2.0 * pitch, 0.0])

    # RTK volume indexed [y_obj... ] -> build RTK grid (X=x, Y=z, Z=-y) then flip back.
    ImageType = itk.Image[itk.F, 3]
    vol0 = itk.image_from_array(np.zeros((ny, nz, nx), dtype=np.float32))
    xo = origin[0] + stage[0]
    zo = origin[2] + stage[2]
    yo_max = origin[1] + stage[1] + spacing[1] * (ny - 1)
    vol0.SetOrigin([xo, zo, -yo_max])
    vol0.SetSpacing([spacing[0], spacing[2], spacing[1]])
    fdk = rtk.FDKConeBeamReconstructionFilter[ImageType, ImageType, itk.F].New()
    fdk.SetInput(0, vol0)
    fdk.SetInput(1, img)
    fdk.SetGeometry(geo)
    fdk.GetRampFilter().SetTruncationCorrection(0.5)
    if window == "hann":
        fdk.GetRampFilter().SetHannCutFrequency(1.0)
    fdk.Update()
    arr = itk.array_from_image(fdk.GetOutput())  # (ny', nz, nx) with ny' along -y
    vol = arr[::-1].transpose(1, 0, 2)  # -> (nz, ny, nx)
    return np.ascontiguousarray(vol, dtype=np.float32)


def _per_view(value, k: int, name: str, width: int | None = None) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if width is None:
        if a.ndim == 0:
            return np.full(k, float(a))
        if a.shape != (k,):
            raise ValueError(f"{name}: expected a scalar or shape ({k},), got {a.shape}")
        return a
    if a.shape == (width,):
        return np.tile(a, (k, 1))
    if a.shape != (k, width):
        raise ValueError(f"{name}: expected shape ({width},) or ({k}, {width}), got {a.shape}")
    return a


def filter_projections_per_view(proj: np.ndarray, sods: np.ndarray, sdd_mm, pitch_mm: float,
                                window: str = "shepp-logan", truncation_taper: bool = True) -> np.ndarray:
    """:func:`filter_projections` with a per-view source-axis (and source-detector) distance (views grouped by
    ``(SOD, SDD)``)."""
    k = proj.shape[0]
    sods = np.broadcast_to(np.asarray(sods, dtype=np.float64), (k,))
    sdds = np.broadcast_to(np.asarray(sdd_mm, dtype=np.float64), (k,))
    pairs = np.stack([sods, sdds], axis=1)
    uniq = np.unique(pairs, axis=0)
    if uniq.shape[0] == 1:
        return filter_projections(proj, float(uniq[0, 0]), float(uniq[0, 1]), pitch_mm, window, truncation_taper)
    q = np.empty(proj.shape, dtype=np.float32)
    for sod, sdd in uniq:
        idx = np.flatnonzero((sods == sod) & (sdds == sdd))
        q[idx] = filter_projections(proj[idx], float(sod), float(sdd), pitch_mm, window, truncation_taper)
    return q


def reconstruct_fdk_cpu(
    line_integrals: np.ndarray,
    angles_deg: Sequence[float],
    sod_mm,
    sdd_mm,
    det_pitch_mm: float,
    shape: Sequence[int] = (128, 128, 128),
    voxel_size_mm: float | Sequence[float] = 0.02,
    center_mm: Sequence[float] | None = None,
    origin_mm: Sequence[float] | None = None,
    stage_offset_mm=(0.0, 0.0, 0.0),
    cor_offset_mm: float = 0.0,
    window: str = "shepp-logan",
    backend: str = "numpy",
    n_threads: int | None = None,
    zoom_m=None,
    truncation_taper: bool = True,
    frame_offsets_mm=None,
    detector_tilt_deg: float = 0.0,
) -> ReconResult:
    """FDK reconstruction of a (local ROI) volume in object coordinates.

    Either ``center_mm`` (ROI centre, ``(x,y,z)``) or ``origin_mm`` (voxel ``[0,0,0]``
    centre) defines the grid; by default the ROI is centred on the rotation axis
    (``center = -stage_offset``, averaged over views for a per-frame stage).  ``backend`` is
    ``"numpy"``, ``"rtk"`` or ``"auto"`` (RTK if importable, else NumPy).

    Per-angle Variable-Zoom: ``sod_mm`` (or ``zoom_m``, which takes precedence and means
    ``sod = sdd / zoom``) and ``sdd_mm`` (``R1 + R2``) may be ``(K,)`` arrays and ``stage_offset_mm``
    a ``(K, 3)`` array.  Per-frame geometry needs the NumPy backend (``"auto"`` selects it).
    """
    shape = tuple(int(s) for s in shape)
    angles_deg = np.asarray(angles_deg, dtype=np.float64).ravel()
    k = angles_deg.size
    if line_integrals.shape[0] != k:
        raise ValueError(f"{line_integrals.shape[0]} projections but {k} angles")
    sdds = _per_view(sdd_mm, k, "sdd_mm")
    sods = _per_view(sdds / np.asarray(zoom_m, dtype=np.float64) if zoom_m is not None else sod_mm, k, "sod_mm/zoom_m")
    stages = _per_view(stage_offset_mm, k, "stage_offset_mm", 3)
    per_frame = not (np.all(sods == sods[0]) and np.all(sdds == sdds[0]) and np.all(stages == stages[:1]))
    stage = stages.mean(axis=0) if per_frame else stages[0]
    if origin_mm is None:
        c = -stage if center_mm is None else np.asarray(center_mm, dtype=np.float64)
        origin, spacing = roi_grid(c, shape, voxel_size_mm)
    else:
        origin = tuple(float(o) for o in origin_mm)
        spacing = tuple(float(s) for s in np.broadcast_to(np.asarray(voxel_size_mm, float), (3,)))

    use = backend
    if backend == "auto":
        use = "rtk" if (not per_frame and rtk_available()) else "numpy"
    if use == "rtk":
        if per_frame:
            raise ValueError("per-frame zoom/stage geometry needs backend='numpy' (or 'auto')")
        vol = _reconstruct_rtk(
            line_integrals, angles_deg, float(sods[0]), float(sdds[0]), det_pitch_mm, shape, spacing, origin, stage,
            cor_offset_mm, window
        )
        return ReconResult(vol, spacing, origin, "rtk")
    if use != "numpy":
        raise ValueError(f"unknown backend {backend!r}")

    li = line_integrals
    if detector_tilt_deg != 0.0:
        from scipy.ndimage import rotate
        li = rotate(li, angle=-float(detector_tilt_deg), axes=(1, 2), reshape=False, order=1, mode="nearest")
    fo = None if frame_offsets_mm is None else _per_view(frame_offsets_mm, k, "frame_offsets_mm", 2)
    angles = np.deg2rad(angles_deg)
    q = filter_projections_per_view(li, sods, sdds, det_pitch_mm, window, truncation_taper)
    threads = n_threads or min(4, os.cpu_count() or 1)
    vol = _backproject_numpy(q, angles, sods if per_frame else float(sods[0]), sdds if per_frame else float(sdds[0]),
                             det_pitch_mm, shape, spacing, origin, stages if per_frame else stage, cor_offset_mm, threads,
                             frame_offsets_mm=fo)
    vol *= np.float32(_angular_weight(angles))
    return ReconResult(vol, spacing, origin, "numpy")


def reconstruct_projections(proj, shape=(128, 128, 128), voxel_size_mm=0.02, center_mm=None, cor_offset_mm=0.0, **kw) -> ReconResult:
    """Convenience wrapper taking a :class:`vzctsim.physics.Projections` (per-frame geometry aware)."""
    g = proj.geometry
    fr = g.get("frames") or {}
    return reconstruct_fdk_cpu(
        proj.line_integrals(),
        proj.angles_deg,
        np.asarray(fr["sod_mm"]) if "sod_mm" in fr else g["sod_mm"],
        np.asarray(fr["sdd_mm"]) if "sdd_mm" in fr else g["sdd_mm"],
        g["det_pitch_mm"],
        shape=shape,
        voxel_size_mm=voxel_size_mm,
        center_mm=center_mm,
        stage_offset_mm=np.asarray(fr["stage_offset_mm"]) if "stage_offset_mm" in fr else g["stage_offset_mm"],
        cor_offset_mm=cor_offset_mm,
        **kw,
    )


# ---------------------------------------------------------------------------
# NIfTI export
# ---------------------------------------------------------------------------
def to_sitk_image(volume: np.ndarray, spacing_mm, origin_mm):
    """SimpleITK image with object ``(x, y, z)`` interpreted as ITK physical (LPS) axes."""
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(np.asarray(volume))  # array index [z, y, x]
    img.SetSpacing([float(s) for s in spacing_mm])
    img.SetOrigin([float(o) for o in origin_mm])
    img.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return img


def save_nifti(path, volume: np.ndarray, spacing_mm, origin_mm) -> None:
    import SimpleITK as sitk

    sitk.WriteImage(to_sitk_image(volume.astype(np.float32) if volume.dtype == np.float64 else volume, spacing_mm, origin_mm),
                    str(path), useCompression=True)


def save_recon_nifti(path, result: ReconResult) -> None:
    save_nifti(path, result.volume, result.spacing_mm, result.origin_mm)
