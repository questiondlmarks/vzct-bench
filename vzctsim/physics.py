"""Pure-CPU analytical cone-beam forward projector with a 12-bin polychromatic model.

Lab frame (mm)
--------------
* X-ray focal spot at ``(0, -SOD, 0)``; flat detector plane at ``y = SDD - SOD``.
* Detector ``u`` axis == lab ``+x``, ``v`` axis == lab ``+z``. Pixel ``(row j, col i)``
  sits at ``u = (i - (nu-1)/2) p``, ``v = (j - (nv-1)/2) p`` (row index grows with ``+z``).
* The rotation axis is parallel to ``z`` and passes through lab ``(cor_offset_mm, 0)``.
  ``cor_offset_mm`` is the *unknown* geometric residual: reconstruction nominally assumes 0.
* Stage translations ride on the rotary table: an object point ``p`` maps to
  ``lab = Rz(theta) (p + stage_offset) + (cor_offset, 0, 0)``.  To centre an ROI at object
  point ``c`` on the axis, use ``stage_offset = -c``.
* Source / detector distances: ``R1 = SOD`` (``sod_mm``, focal spot to rotation axis) and
  ``R2 = ODD`` (``odd_mm``, rotation axis to detector), so ``SDD = R1 + R2`` and the
  magnification at the axis is ``zoom_m = (R1 + R2) / R1``.  Legacy form: only ``zoom_m`` is
  given and ``SDD = ScannerConfig.sdd_mm`` (``SOD = SDD / zoom_m``).

Variable-Zoom trajectories
--------------------------
``zoom_m`` (or ``sod_mm`` / ``odd_mm``), ``stage_offset_mm``, ``kvp`` and ``time_s`` are either
scalars (broadcast over all views) or per-frame sequences of length ``len(angles_deg)``
(``stage_offset_mm``: ``(K, 3)``), so one acquisition may change the source / detector
distances, stage position and tube settings from view to view.

X-ray source
------------
``kvp`` (tube voltage, 60-150 kV) shapes the 12-bin spectrum (Kramers bremsstrahlung
``(kVp - E) E``, zero above ``kVp``; W K-alpha line at 59.3 keV only when ``kVp > 69.5``) and
the photon flux, which scales as ``kVp^2 * time_s``.  The calibration is such that
``kvp = 115, time_s = 1`` reproduces the legacy "1 exposure unit per frame" photon count:
``I0 = photons_per_unit_ref * (kvp / 100)^2 * time_s`` with
``photons_per_unit_ref = photons_per_unit / 1.15^2``.

Physics
-------
Per ray the analytical path lengths ``L_m`` of each material are computed exactly once
(children such as voids / vias are subtracted from their parent's material), then the
12-bin Beer-Lambert sum ``I/I0 = sum_e Phi_e eta_e exp(-sum_m mu_{m,e} L_m) / sum_e Phi_e eta_e``
is evaluated in vectorised NumPy.  Detector model: multiplicative gain with a CMOS
2-tile centre seam + sub-panel step and PRNU ring columns (both *not* removed by the
provided flat field), fine pixel PRNU (removed by the flat), and Poisson photon noise.
"""

from __future__ import annotations

import functools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .phantom import Phantom

# ---------------------------------------------------------------------------
# Spectrum & attenuation (mirrors astra_vzct.physics_config, 12 bins, Sn K-edge)
# ---------------------------------------------------------------------------
SN_K_EDGE_KEV: float = 29.2001
E_REF_KEV: float = 52.0
ENERGY_BINS_KEV = np.array([18.0, 23.0, 27.5, 31.0, 36.0, 42.0, 49.0, 57.0, 66.0, 77.0, 90.0, 105.0])
KVP_REF: float = 115.0  # calibration tube voltage (the legacy fixed spectrum)
KVP_RANGE: tuple[float, float] = (60.0, 150.0)
W_KALPHA_KEV: float = 59.3  # tungsten K-alpha (characteristic) line
W_K_EDGE_KEV: float = 69.5  # tungsten K-shell binding energy: lines only excite above it
W_LINE_AMPLITUDE_REF: float = 0.35  # relative line strength at KVP_REF


@dataclass(frozen=True)
class Spectrum:
    energies_kev: np.ndarray  # (12,)
    source_weights: np.ndarray  # Phi_e (normalised)
    scintillator_efficiency: np.ndarray  # eta_e
    effective_weights: np.ndarray  # Phi_e eta_e / sum(Phi eta)
    mu_mm_inv: np.ndarray  # (n_materials, 12) in MATERIALS order: fr4, cu, sn
    materials: tuple[str, ...] = ("fr4", "cu", "sn")
    kvp: float = KVP_REF

    def mu_ref(self) -> dict[str, float]:
        """Spectrum-weighted mean attenuation per material (thin-object effective mu)."""
        return {m: float(self.mu_mm_inv[i] @ self.effective_weights) for i, m in enumerate(self.materials)}

    def mean_energy_kev(self) -> float:
        """Detected (effective-weight) mean photon energy."""
        return float(self.energies_kev @ self.effective_weights)


def check_kvp(kvp: float) -> float:
    kvp = float(kvp)
    if not (math.isfinite(kvp) and KVP_RANGE[0] - 1e-9 <= kvp <= KVP_RANGE[1] + 1e-9):
        raise ValueError(f"kvp={kvp} outside [{KVP_RANGE[0]}, {KVP_RANGE[1]}] kV")
    return kvp


def _attenuation_table(energies: np.ndarray) -> np.ndarray:
    sn_k_jump = np.where(energies >= SN_K_EDGE_KEV, 3.8, 1.0)
    mu_sn = 2.25 * (sn_k_jump / 3.8) * (E_REF_KEV / energies) ** 2.05 + 0.52 * (E_REF_KEV / energies) ** 0.30
    mu_cu = 1.48 * (E_REF_KEV / energies) ** 2.15 + 0.32 * (E_REF_KEV / energies) ** 0.25
    mu_fr4 = 0.23 * (E_REF_KEV / energies) ** 1.75 + 0.16 * (E_REF_KEV / energies) ** 0.20
    return np.stack([mu_fr4, mu_cu, mu_sn])


def characteristic_line_amplitude(kvp: float) -> float:
    """Relative W K-alpha strength: 0 below the K edge, ``~ (U - 1)^1.63`` above it (``U = kVp / 69.5``),
    normalised to :data:`W_LINE_AMPLITUDE_REF` at :data:`KVP_REF`."""
    if kvp <= W_K_EDGE_KEV:
        return 0.0
    u = kvp / W_K_EDGE_KEV - 1.0
    u_ref = KVP_REF / W_K_EDGE_KEV - 1.0
    return W_LINE_AMPLITUDE_REF * (u / u_ref) ** 1.63


def build_spectrum(kvp: float = KVP_REF) -> Spectrum:
    """12-bin detected spectrum of a W-anode tube at ``kvp`` (60-150 kV).

    Kramers bremsstrahlung ``max(kVp - E, 0) E`` (bins above ``kVp`` get zero weight), an
    intrinsic (window/self) filtration, the W K-alpha line at 59.3 keV (only when
    ``kVp > 69.5``) and a CsI scintillator efficiency with its K edge.
    """
    kvp = check_kvp(kvp)
    energies = ENERGY_BINS_KEV.copy()
    kramers = np.maximum(kvp - energies, 0.0) * energies
    intrinsic_filter = np.exp(-0.7 * (25.0 / energies) ** 2.8)
    char_lines = 1.0 + characteristic_line_amplitude(kvp) * np.exp(-0.5 * ((energies - W_KALPHA_KEV) / 3.5) ** 2)
    phi = kramers * intrinsic_filter * char_lines
    phi = phi / phi.sum()

    csi_k_edge = np.where(energies >= 34.5, 3.2, 1.0)
    mu_csi = 14.0 * csi_k_edge * (35.0 / energies) ** 2.6
    eta = 1.0 - np.exp(-0.15 * mu_csi)
    w = phi * eta
    w = w / w.sum()
    return Spectrum(
        energies_kev=energies,
        source_weights=phi,
        scintillator_efficiency=eta,
        effective_weights=w,
        mu_mm_inv=_attenuation_table(energies),
        kvp=kvp,
    )


@functools.lru_cache(maxsize=64)
def _cached_spectrum(kvp_key: float) -> Spectrum:
    return build_spectrum(kvp_key)


def spectrum_for_kvp(kvp: float) -> Spectrum:
    """Cached :func:`build_spectrum` (keyed on ``kvp`` rounded to 1e-6 kV)."""
    return _cached_spectrum(round(check_kvp(kvp), 6))


def build_default_spectrum() -> Spectrum:
    """The calibration spectrum (``kvp = 115``)."""
    return build_spectrum(KVP_REF)


DEFAULT_SPECTRUM = build_default_spectrum()


# ---------------------------------------------------------------------------
# Scanner / detector
# ---------------------------------------------------------------------------
DEFAULT_SDD_MM: float = 200.0  # source-detector distance of the legacy zoom_m-only geometry
SOD_RANGE_MM: tuple[float, float] = (35.0, 160.0)  # R1: focal spot -> rotation axis (motorised source stage)
ODD_RANGE_MM: tuple[float, float] = (35.0, 165.0)  # R2: rotation axis -> detector (motorised detector stage)
DEFAULT_SOD_MM: float = 100.0
DEFAULT_ODD_MM: float = 100.0


def zoom_from_distances(sod_mm, odd_mm):
    """Magnification at the rotation axis, ``(R1 + R2) / R1``."""
    return (np.asarray(sod_mm, dtype=np.float64) + np.asarray(odd_mm, dtype=np.float64)) / np.asarray(sod_mm, dtype=np.float64)


@dataclass(frozen=True)
class ScannerConfig:
    sdd_mm: float = DEFAULT_SDD_MM
    det_rows: int = 160
    det_cols: int = 160
    det_pitch_mm: float = 0.1
    # Mean open-beam photons per pixel per frame at kvp = 115 kV, time_s = 1 s
    # (== the legacy "1 exposure unit spread over 1 frame").
    photons_per_unit: float = 3.0e4
    # Mechanical clearance (source-detector collision guard).  The sample (PCB on its clamp /
    # fixture) spins on the rotary table, so its outer corner sweeps a circle around the axis
    # that must stay clear of the tube window (source side) and the detector cover.
    min_source_clearance_mm: float = 22.0
    min_detector_clearance_mm: float = 20.0
    # Outer XY half extent of the sample *including its fixture* (the 7 mm board sits in a
    # ~20 mm clamp); the service uses max(this, the phantom's own outer XY extent).
    board_half_extent_xy_mm: float = 10.0
    # Physical forward-model & noise parameters (applied when artifacts=True / noise=True)
    focal_spot_sigma_mm: float = 0.006  # base X-ray focal spot (6 um sigma)
    focal_spot_power_coeff_mm: float = 0.008  # power-dependent focal spot growth (mm per (kVp/115)^2 * s)
    detector_psf_sigma_px: float = 0.45  # scintillator optical crosstalk (px)
    scatter_fraction: float = 0.15  # mid-frequency object scatter floor
    scatter_sigma_px: float = 5.0
    dark_offset_counts: float = 12.0  # electronic bias pedestal (counts)
    dark_current_per_s: float = 8.0  # dark current (counts / px / s)
    readout_noise_std: float = 6.0  # Gaussian electronic readout noise (counts)
    stage_jitter_mm: float = 0.008  # stage translation repeatability jitter (mm)
    angle_jitter_deg: float = 0.08  # rotary stage angular jitter (deg)
    rotary_backlash_deg: float = 0.05  # periodic rotary stage backlash (deg)
    rotary_runout_mm: float = 0.045  # repeatable rotary table radial runout (mm)
    axis_drift_mm: float = 0.030  # linear/thermal axis drift across a scan (mm)
    source_offset_u_mm: float = 0.035  # lateral source offset (makes effective COR depend on R1/R2)
    detector_tilt_deg: float = 0.35  # in-plane detector rotation (deg)
    # Opt-in exponential tube/stage warm-up drift A * (1 - exp(-t / tau)), tau = 0.5 * scan duration
    # (t = exposure-time midpoint of each frame): u = lateral (COR) drift, z = axial (stage) drift.
    thermal_drift_u_mm: float = 0.0
    thermal_drift_z_mm: float = 0.0

    @property
    def photons_per_unit_ref(self) -> float:
        """Photons / pixel / frame per ``(kvp / 100 kV)^2 * s``: ``I0 = ref * (kvp / 100)^2 * time_s``."""
        return self.photons_per_unit / (KVP_REF / 100.0) ** 2

    def photons_per_frame(self, kvp, time_s) -> np.ndarray | float:
        """Open-beam photons per pixel per frame, ``photons_per_unit_ref (kvp/100)^2 time_s``.

        Evaluated as ``photons_per_unit (kvp/115)^2 time_s`` (identical, but exact at 115 kV).
        """
        return self.photons_per_unit * (np.asarray(kvp, dtype=np.float64) / KVP_REF) ** 2 * np.asarray(time_s, dtype=np.float64)

    def sod_mm(self, zoom_m: float) -> float:
        return self.sdd_mm / float(zoom_m)

    def fov_mm(self, zoom_m: float) -> float:
        return self.det_cols * self.det_pitch_mm / float(zoom_m)


# ---------------------------------------------------------------------------
# Source-detector collision guard
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ClearanceReport:
    """Worst-case mechanical clearance of a (circular or per-angle) scan, in mm."""

    ok: bool
    source_clearance_mm: float  # min over frames of R1_k - R_sweep_k   (R1 = SOD)
    detector_clearance_mm: float  # min over frames of R2_k - R_sweep_k (R2 = ODD = SDD - SOD)
    clearance_mm: float  # min of the two
    sweep_radius_mm: float  # max over frames of R_sweep_k
    worst_frame: int  # frame with the smallest margin over its minimum
    min_source_clearance_mm: float
    min_detector_clearance_mm: float
    reason: str | None = None  # None when ok, else a human-readable collision_risk explanation

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "clearance_mm": round(self.clearance_mm, 3),
            "source_clearance_mm": round(self.source_clearance_mm, 3),
            "detector_clearance_mm": round(self.detector_clearance_mm, 3),
            "sweep_radius_mm": round(self.sweep_radius_mm, 3),
            "worst_frame": self.worst_frame,
            "min_source_clearance_mm": self.min_source_clearance_mm,
            "min_detector_clearance_mm": self.min_detector_clearance_mm,
            "reason": self.reason,
        }


def sweep_radius_mm(half_extent_xy_mm, stage_offset_mm) -> np.ndarray:
    """Radius swept around the rotation axis by the sample's outer corner, per frame.

    The sample is an axis-aligned ``[-hx, hx] x [-hy, hy]`` rectangle that rides on the rotary
    table shifted by the stage ``(sx, sy)``; its farthest point from the axis is the corner
    ``(hx + |sx|, hy + |sy|)``, which over a full turn sweeps exactly that radius.
    """
    h = np.broadcast_to(np.asarray(half_extent_xy_mm, dtype=np.float64), (2,))
    st = np.asarray(stage_offset_mm, dtype=np.float64)
    st = st.reshape(1, -1) if st.ndim == 1 else st
    return np.hypot(h[0] + np.abs(st[:, 0]), h[1] + np.abs(st[:, 1]))


def check_scan_clearance(scanner: ScannerConfig, phantom_half_extent_xy_mm, zoom_m, stage_offset_mm, sod_mm=None,
                         odd_mm=None) -> ClearanceReport:
    """Source/detector clearance of a scan.

    Geometry per frame: ``sod_mm`` (R1) and ``odd_mm`` (R2) when given (scalars or ``(K,)``),
    else the legacy ``zoom_m`` with ``R1 = SDD / zoom_m`` and ``R2 = SDD - R1`` (``SDD =
    scanner.sdd_mm``).  ``stage_offset_mm``: ``(3,)`` or ``(K, 3)``.

    For every frame ``k`` the sample corner sweeps ``R_k = hypot(hx + |sx_k|, hy + |sy_k|)`` while
    the table turns, so ``source_clearance = R1_k - R_k`` and ``detector_clearance = R2_k - R_k``.
    The report is ``ok=False`` (``reason`` says why) when any frame comes closer than
    ``scanner.min_source_clearance_mm`` / ``scanner.min_detector_clearance_mm``.
    """
    st = np.asarray(stage_offset_mm, dtype=np.float64)
    if sod_mm is not None or odd_mm is not None:
        if sod_mm is None or odd_mm is None:
            raise ValueError("give both sod_mm and odd_mm")
        sod0 = np.atleast_1d(np.asarray(sod_mm, dtype=np.float64)).ravel()
        odd0 = np.atleast_1d(np.asarray(odd_mm, dtype=np.float64)).ravel()
        n = max(sod0.size, odd0.size, 1 if st.ndim == 1 else st.shape[0])
        sod = per_frame(sod0 if sod0.size > 1 else float(sod0[0]), n, "sod_mm")
        odd = per_frame(odd0 if odd0.size > 1 else float(odd0[0]), n, "odd_mm")
        if np.any(~np.isfinite(sod)) or np.any(sod <= 0) or np.any(~np.isfinite(odd)) or np.any(odd <= 0):
            raise ValueError("sod_mm and odd_mm must be finite and > 0")
    else:
        zoom = np.atleast_1d(np.asarray(zoom_m, dtype=np.float64)).ravel()
        n = max(zoom.size, 1 if st.ndim == 1 else st.shape[0])
        zoom = per_frame(zoom if zoom.size > 1 else float(zoom[0]), n, "zoom_m")
        if np.any(~np.isfinite(zoom)) or np.any(zoom <= 0):
            raise ValueError("zoom_m must be finite and > 0")
        sod = scanner.sdd_mm / zoom
        odd = scanner.sdd_mm - sod
    st = per_frame(st, n, "stage_offset_mm", 3)
    r = sweep_radius_mm(phantom_half_extent_xy_mm, st)
    src = sod - r
    det = odd - r
    smin, dmin = scanner.min_source_clearance_mm, scanner.min_detector_clearance_mm
    margin = np.minimum(src - smin, det - dmin)
    k = int(np.argmin(margin))
    reason = None
    if margin[k] < 0.0:
        reason = "collision_risk: pose refused"
    return ClearanceReport(
        ok=reason is None,
        source_clearance_mm=float(src.min()),
        detector_clearance_mm=float(det.min()),
        clearance_mm=float(min(src.min(), det.min())),
        sweep_radius_mm=float(r.max()),
        worst_frame=k,
        min_source_clearance_mm=smin,
        min_detector_clearance_mm=dmin,
        reason=reason,
    )


@dataclass(frozen=True)
class DetectorModel:
    """Fixed-pattern detector gain (instrument property, seeded by ``detector_seed``)."""

    gain_true: np.ndarray  # (nv, nu) actual gain during acquisition
    gain_flat: np.ndarray  # (nv, nu) gain captured by the provided flat field
    seam_cols: tuple[int, int]
    ring_cols: tuple[int, ...]
    dead_mask: np.ndarray  # (nv, nu) bool
    hot_mask: np.ndarray  # (nv, nu) bool
    hot_dark_counts: np.ndarray  # (nv, nu) float32 extra dark counts on hot pixels

    @classmethod
    def create(cls, scanner: ScannerConfig, detector_seed: int = 0, artifacts: bool = True) -> "DetectorModel":
        nv, nu = scanner.det_rows, scanner.det_cols
        rng = np.random.default_rng(np.random.SeedSequence([int(detector_seed), 77]))
        g_pix = (1.0 + 0.004 * rng.standard_normal((nv, nu))).astype(np.float64)
        resid = np.ones((nv, nu))
        s0, s1 = nu // 2 - 1, nu // 2
        ring_cols: list[int] = []
        dead_mask = np.zeros((nv, nu), dtype=bool)
        hot_mask = np.zeros((nv, nu), dtype=bool)
        hot_dark = np.zeros((nv, nu), dtype=np.float32)
        if artifacts:
            pol = 1.0 if rng.random() >= 0.5 else -1.0
            resid[:, s0] *= 1.0 + pol * rng.uniform(0.10, 0.15)
            resid[:, s1] *= 1.0 + pol * rng.uniform(0.08, 0.13)
            resid[:, s1:] *= 1.0 + pol * 0.01  # sub-panel gain step
            cand = np.setdiff1d(np.arange(int(0.15 * nu), int(0.85 * nu)), [s0 - 1, s0, s1, s1 + 1])
            ring_cols = sorted(int(c) for c in rng.choice(cand, size=6, replace=False))
            for c in ring_cols:
                resid[:, c] *= 1.0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.02, 0.04)
            # Sparse dead and hot pixels (outside the central 20% and seam columns)
            n_def = max(8, (nv * nu) // 1600)
            valid = np.ones((nv, nu), dtype=bool)
            valid[:, max(0, s0 - 1):min(nu, s1 + 2)] = False
            valid[nv // 2 - nv // 10:nv // 2 + nv // 10, nu // 2 - nu // 10:nu // 2 + nu // 10] = False
            pool = np.flatnonzero(valid)
            picks = rng.choice(pool, size=min(2 * n_def, pool.size), replace=False)
            dead_idx, hot_idx = picks[:n_def], picks[n_def:]
            dead_mask.ravel()[dead_idx] = True
            hot_mask.ravel()[hot_idx] = True
            # Add 2x2 dead-pixel clusters (3x3 median alone leaves cluster centers corrupted)
            for _ in range(2):
                r0 = int(rng.integers(nv // 4, 3 * nv // 4 - 2))
                c0 = int(rng.integers(nu // 4, 3 * nu // 4 - 2))
                if not (s0 - 2 <= c0 <= s1 + 1):
                    dead_mask[r0:r0 + 2, c0:c0 + 2] = True
            resid[dead_mask] *= 0.02
            hot_dark.ravel()[hot_idx] = rng.uniform(250.0, 650.0, size=hot_idx.size).astype(np.float32)
        return cls(gain_true=g_pix * resid, gain_flat=g_pix, seam_cols=(s0, s1), ring_cols=tuple(ring_cols),
                   dead_mask=dead_mask, hot_mask=hot_mask, hot_dark_counts=hot_dark)


@dataclass
class Projections:
    counts: np.ndarray  # (K, nv, nu) float32 detected counts
    flat: np.ndarray  # (nv, nu) float32 open-beam reference counts per frame
    angles_deg: np.ndarray
    geometry: dict[str, Any]
    transmission: np.ndarray | None = None  # noise/artifact-free I/I0 (K, nv, nu), optional
    hidden: dict[str, Any] = field(default_factory=dict)  # server-side truth (never expose to agents)
    transmission_stats: dict[str, Any] = field(default_factory=dict)  # public summary of counts / flat

    def line_integrals(self, eps: float = 0.5) -> np.ndarray:
        """``-log(counts / flat)`` with photon-starvation clamp (``flat`` is ``(nv, nu)`` or ``(K, nv, nu)``)."""
        return -np.log(np.maximum(self.counts, eps) / _flat_for(self.flat)).astype(np.float32)


def _flat_for(flat: np.ndarray) -> np.ndarray:
    """Broadcastable flat field: ``(1, nv, nu)`` for a shared flat, ``(K, nv, nu)`` for per-frame flats."""
    flat = np.asarray(flat)
    return flat[None] if flat.ndim == 2 else flat


# ---------------------------------------------------------------------------
# Per-frame (Variable-Zoom trajectory) parameters
# ---------------------------------------------------------------------------
def per_frame(value, n: int, name: str, width: int | None = None) -> np.ndarray:
    """Broadcast a scalar (or one ``width``-vector) to ``n`` frames, or check a per-frame sequence.

    Returns ``(n,)`` (``width is None``) or ``(n, width)`` float64.
    """
    a = np.asarray(value, dtype=np.float64)
    if width is None:
        if a.ndim == 0:
            return np.full(n, float(a))
        a = a.ravel()
        if a.size != n:
            raise ValueError(f"{name}: expected a scalar or {n} per-frame values, got {a.size}")
        return a.copy()
    if a.shape == (width,):
        return np.tile(a, (n, 1))
    if a.shape != (n, width):
        raise ValueError(f"{name}: expected shape ({width},) or ({n}, {width}), got {a.shape}")
    return a.copy()


def is_uniform(a: np.ndarray) -> bool:
    a = np.asarray(a)
    return bool(a.shape[0] == 0 or np.all(a == a[:1]))


@dataclass(frozen=True)
class FrameParams:
    """Per-frame acquisition parameters of one scan (all arrays have ``K`` rows)."""

    angles_deg: np.ndarray  # (K,)
    zoom_m: np.ndarray  # (K,) magnification at the axis, == sdd_mm / sod_mm
    stage_offset_mm: np.ndarray  # (K, 3)
    kvp: np.ndarray  # (K,)
    time_s: np.ndarray  # (K,)
    sod_mm: np.ndarray | None = None  # (K,) R1
    sdd_mm: np.ndarray | None = None  # (K,) R1 + R2

    @property
    def odd_mm(self) -> np.ndarray:
        """R2 per frame (``SDD - SOD``)."""
        return self.sdd_mm - self.sod_mm

    @classmethod
    def build(cls, angles_deg, zoom_m=2.0, stage_offset_mm=(0.0, 0.0, 0.0), kvp=KVP_REF, time_s=1.0, sod_mm=None,
              odd_mm=None, sdd_mm=None) -> "FrameParams":
        """``sod_mm`` + ``odd_mm`` (R1, R2) or ``sod_mm`` + ``sdd_mm`` define the geometry when given (``zoom_m`` is
        then derived); otherwise ``zoom_m`` with ``sdd_mm`` (default :data:`DEFAULT_SDD_MM`) and ``SOD = SDD / zoom``."""
        ang = np.asarray(angles_deg, dtype=np.float64).ravel()
        n = ang.size
        if n == 0:
            raise ValueError("need at least one view")
        if sod_mm is not None:
            sod = per_frame(sod_mm, n, "sod_mm")
            if odd_mm is not None:
                sdd = sod + per_frame(odd_mm, n, "odd_mm")
            else:
                sdd = per_frame(DEFAULT_SDD_MM if sdd_mm is None else sdd_mm, n, "sdd_mm")
            if np.any(~np.isfinite(sod)) or np.any(sod <= 0) or np.any(~np.isfinite(sdd)) or np.any(sdd <= sod):
                raise ValueError("sod_mm must be > 0 and odd_mm (= sdd - sod) > 0")
            zoom = sdd / sod
        else:
            if odd_mm is not None:
                raise ValueError("odd_mm needs sod_mm")
            zoom = per_frame(zoom_m, n, "zoom_m")
            if np.any(~np.isfinite(zoom)) or np.any(zoom <= 0):
                raise ValueError("zoom_m must be finite and > 0")
            sdd = per_frame(DEFAULT_SDD_MM if sdd_mm is None else sdd_mm, n, "sdd_mm")
            sod = sdd / zoom
        kv = per_frame(kvp, n, "kvp")
        for v in np.unique(kv):
            check_kvp(v)
        t = per_frame(time_s, n, "time_s")
        if np.any(~np.isfinite(t)) or np.any(t <= 0):
            raise ValueError("time_s must be finite and > 0")
        return cls(ang, zoom, per_frame(stage_offset_mm, n, "stage_offset_mm", 3), kv, t, sod, sdd)

    @classmethod
    def from_trajectory(cls, trajectory: Sequence[Mapping[str, Any]], zoom_m=2.0, stage_offset_mm=(0.0, 0.0, 0.0),
                        kvp=KVP_REF, time_s=1.0, sdd_mm: float = DEFAULT_SDD_MM) -> "FrameParams":
        """From ``[{angle_deg, zoom_m | sod_mm + odd_mm, stage_x, stage_y, stage_z, kvp, time_s}, ...]``.

        A frame with ``sod_mm`` / ``odd_mm`` uses ``SDD = sod + odd``; a frame with only ``zoom_m`` (or
        nothing: the ``zoom_m`` default) uses ``SDD = sdd_mm``.  Missing keys use the defaults."""
        st = np.asarray(stage_offset_mm, dtype=np.float64)
        rows = list(trajectory)
        sods, sdds = [], []
        for f in rows:
            if "sod_mm" in f or "odd_mm" in f:
                sod = float(f.get("sod_mm", DEFAULT_SOD_MM))
                sods.append(sod)
                sdds.append(sod + float(f.get("odd_mm", DEFAULT_ODD_MM)))
            else:
                sods.append(float(sdd_mm) / float(f.get("zoom_m", zoom_m)))
                sdds.append(float(sdd_mm))
        return cls.build(
            [float(f["angle_deg"]) for f in rows],
            None,
            [[float(f.get("stage_x", st[0])), float(f.get("stage_y", st[1])), float(f.get("stage_z", st[2]))] for f in rows],
            [float(f.get("kvp", kvp)) for f in rows],
            [float(f.get("time_s", time_s)) for f in rows],
            sod_mm=sods,
            sdd_mm=sdds,
        )

    @property
    def n(self) -> int:
        return int(self.angles_deg.size)

    @property
    def uniform_geometry(self) -> bool:
        return is_uniform(self.sod_mm) and is_uniform(self.sdd_mm) and is_uniform(self.stage_offset_mm)

    @property
    def uniform_exposure(self) -> bool:
        return is_uniform(self.kvp) and is_uniform(self.time_s)


# ---------------------------------------------------------------------------
# Public transmission summary (photon starvation vs. low contrast)
# ---------------------------------------------------------------------------
LOW_TRANSMISSION_WARN: float = 0.05  # min_transmission below this -> warn about photon starvation
STARVED_COUNTS: float = 25.0  # detected counts below this are "photon starved" (> 20 % Poisson noise)


def transmission_stats(counts: np.ndarray, flat: np.ndarray) -> dict[str, Any]:
    """JSON-safe summary of the *measured* flat-normalised transmission ``T = counts / flat``.

    Computed from public data only (what an operator sees on the console).  ``min_transmission``
    tells photon starvation (very dark paths, few counts) apart from merely low contrast;
    ``starved_pixel_fraction`` is the fraction of pixels with fewer than ``STARVED_COUNTS``
    detected photons.
    """
    c = np.asarray(counts, dtype=np.float32)
    t = c / np.maximum(_flat_for(flat), 1e-6).astype(np.float32)
    k = t.shape[0]
    flat_t = t.reshape(k, -1)
    per_min = flat_t.min(axis=1)
    per_mean = flat_t.mean(axis=1)
    starved = c.reshape(k, -1) < STARVED_COUNTS
    out = {
        "min_transmission": round(float(per_min.min()), 6),
        "p01_transmission": round(float(np.percentile(t, 1.0)), 6),
        "mean_transmission": round(float(per_mean.mean()), 6),
        "min_counts": round(float(c.min()), 3),
        "starved_pixel_fraction": round(float(starved.mean()), 6),
        "starved_counts_threshold": STARVED_COUNTS,
        "low_transmission_threshold": LOW_TRANSMISSION_WARN,
        "per_frame_min_transmission": [round(float(v), 6) for v in per_min],
        "per_frame_mean_transmission": [round(float(v), 6) for v in per_mean],
    }
    out["warning"] = starvation_warning(out)
    return out


def starvation_warning(stats: Mapping[str, Any]) -> str | None:
    """Human-readable warning for a :func:`transmission_stats` dict, or ``None``."""
    tmin = stats.get("min_transmission")
    if tmin is None or tmin >= LOW_TRANSMISSION_WARN:
        return None
    frac = float(stats.get("starved_pixel_fraction", 0.0))
    if frac > 0.0:
        return (f"photon starvation: min transmission {tmin:.3f} < {LOW_TRANSMISSION_WARN}, "
                f"{100.0 * frac:.2f}% of pixels below {STARVED_COUNTS:g} counts; raise kVp and/or time_s")
    return (f"low transmission: min {tmin:.3f} < {LOW_TRANSMISSION_WARN} (counts still adequate); "
            "dark paths are noisy and beam-hardened, consider a higher kVp")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _rotz(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def detector_coords(scanner: ScannerConfig) -> tuple[np.ndarray, np.ndarray]:
    p = scanner.det_pitch_mm
    u = (np.arange(scanner.det_cols) - (scanner.det_cols - 1) / 2.0) * p
    v = (np.arange(scanner.det_rows) - (scanner.det_rows - 1) / 2.0) * p
    return u, v


def object_to_lab(p_obj: np.ndarray, theta_rad: float, stage_offset_mm, cor_offset_mm: float) -> np.ndarray:
    return (np.asarray(p_obj) + np.asarray(stage_offset_mm)) @ _rotz(theta_rad).T + np.array([cor_offset_mm, 0.0, 0.0])


def lab_to_object(p_lab: np.ndarray, theta_rad: float, stage_offset_mm, cor_offset_mm: float) -> np.ndarray:
    return (np.asarray(p_lab) - np.array([cor_offset_mm, 0.0, 0.0])) @ _rotz(theta_rad) - np.asarray(stage_offset_mm)


def frame_rays(scanner: ScannerConfig, zoom_m: float, theta_rad: float, stage_offset_mm, cor_offset_mm: float,
               sdd_mm: float | None = None, sod_mm: float | None = None, detector_tilt_deg: float = 0.0):
    """Return ``(src_obj (3,), dirs (nv,nu,3) unit, t_max (nv,nu))`` in object coordinates.

    ``SDD = sdd_mm`` (default ``scanner.sdd_mm``); ``SOD = sod_mm`` if given, else ``SDD / zoom_m``."""
    sdd = scanner.sdd_mm if sdd_mm is None else float(sdd_mm)
    sod = sdd / float(zoom_m) if sod_mm is None else float(sod_mm)
    u, v = detector_coords(scanner)
    V, U = np.meshgrid(v, u, indexing="ij")
    if detector_tilt_deg != 0.0:
        al = math.radians(float(detector_tilt_deg))
        ca, sa = math.cos(al), math.sin(al)
        U, V = U * ca - V * sa, U * sa + V * ca
    pix_lab = np.stack([U, np.full_like(U, sdd - sod), V], axis=-1)
    src_lab = np.array([0.0, -sod, 0.0])
    src = lab_to_object(src_lab, theta_rad, stage_offset_mm, cor_offset_mm)
    pix = lab_to_object(pix_lab, theta_rad, stage_offset_mm, cor_offset_mm)
    d = pix - src
    t_max = np.linalg.norm(d, axis=-1)
    return src, d / t_max[..., None], t_max


def _pixel_rects(
    corners: np.ndarray, scanner: ScannerConfig, zoom_m: float, theta_rad: float, stage_offset_mm, cor_offset_mm: float,
    sdd_mm: float | None = None, sod_mm: float | None = None,
) -> np.ndarray:
    """Conservative detector pixel rectangles ``(P, 4) = [v0, v1, u0, u1)`` for primitive AABB corners ``(P, 8, 3)``."""
    sdd = scanner.sdd_mm if sdd_mm is None else float(sdd_mm)
    sod = sdd / float(zoom_m) if sod_mm is None else float(sod_mm)
    lab = object_to_lab(corners, theta_rad, stage_offset_mm, cor_offset_mm)
    depth = lab[..., 1] + sod
    nv, nu = scanner.det_rows, scanner.det_cols
    rects = np.empty((corners.shape[0], 4), dtype=np.int64)
    good = np.all(depth > 1e-6, axis=1)
    dsafe = np.where(depth > 1e-6, depth, 1.0)
    fu = lab[..., 0] * sdd / dsafe / scanner.det_pitch_mm + (nu - 1) / 2.0
    fv = lab[..., 2] * sdd / dsafe / scanner.det_pitch_mm + (nv - 1) / 2.0
    rects[:, 0] = np.clip(np.floor(fv.min(1)) - 1, 0, nv)
    rects[:, 1] = np.clip(np.ceil(fv.max(1)) + 2, 0, nv)
    rects[:, 2] = np.clip(np.floor(fu.min(1)) - 1, 0, nu)
    rects[:, 3] = np.clip(np.ceil(fu.max(1)) + 2, 0, nu)
    rects[~good] = (0, nv, 0, nu)
    return rects


# ---------------------------------------------------------------------------
# Path lengths
# ---------------------------------------------------------------------------
def path_lengths_rays(phantom: Phantom, origins: np.ndarray, dirs: np.ndarray, t_max: np.ndarray) -> np.ndarray:
    """Reference (unculled) per-material path lengths ``(..., n_materials)`` for arbitrary rays."""
    dirs = dirs / np.linalg.norm(dirs, axis=-1, keepdims=True)
    L = np.zeros(np.broadcast_shapes(origins.shape[:-1], dirs.shape[:-1]) + (len(phantom.materials),))
    for p in phantom.primitives:
        ln = p.chord(origins, dirs, t_max)
        if p.material is not None:
            L[..., phantom.material_index(p.material)] += ln
        if p.parent is not None:
            pm = phantom.primitives[p.parent].material
            if pm is not None:
                L[..., phantom.material_index(pm)] -= ln
    return np.maximum(L, 0.0)


def frame_path_lengths(
    phantom: Phantom,
    scanner: ScannerConfig,
    zoom_m: float,
    theta_rad: float,
    stage_offset_mm=(0.0, 0.0, 0.0),
    cor_offset_mm: float = 0.0,
    corners: np.ndarray | None = None,
    sdd_mm: float | None = None,
    sod_mm: float | None = None,
    detector_tilt_deg: float = 0.0,
) -> np.ndarray:
    """Analytical per-material path lengths ``(nv, nu, n_materials)`` for one view (with AABB culling)."""
    src, dirs, t_max = frame_rays(scanner, zoom_m, theta_rad, stage_offset_mm, cor_offset_mm, sdd_mm, sod_mm, detector_tilt_deg)
    if corners is None:
        corners = np.stack([p.corners() for p in phantom.primitives])
    rects = _pixel_rects(corners, scanner, zoom_m, theta_rad, stage_offset_mm, cor_offset_mm, sdd_mm, sod_mm)
    L = np.zeros(t_max.shape + (len(phantom.materials),))
    mat_idx = [phantom.material_index(p.material) for p in phantom.primitives]
    par_idx = [
        -1 if p.parent is None else phantom.material_index(phantom.primitives[p.parent].material) for p in phantom.primitives
    ]
    for k, p in enumerate(phantom.primitives):
        v0, v1, u0, u1 = rects[k]
        if v0 >= v1 or u0 >= u1:
            continue
        ln = p.chord(src, dirs[v0:v1, u0:u1], t_max[v0:v1, u0:u1])
        if mat_idx[k] >= 0:
            L[v0:v1, u0:u1, mat_idx[k]] += ln
        if par_idx[k] >= 0:
            L[v0:v1, u0:u1, par_idx[k]] -= ln
    np.maximum(L, 0.0, out=L)
    return L


def polychromatic_transmission(L: np.ndarray, spectrum: Spectrum = DEFAULT_SPECTRUM) -> np.ndarray:
    """``sum_e w_e exp(-sum_m mu_{m,e} L_m)`` with normalised effective weights ``w_e``."""
    tau = L.astype(np.float32) @ spectrum.mu_mm_inv.astype(np.float32)  # (..., 12)
    np.negative(tau, out=tau)
    np.exp(tau, out=tau)
    return tau @ spectrum.effective_weights.astype(np.float32)


# ---------------------------------------------------------------------------
# Forward simulation
# ---------------------------------------------------------------------------
def project_cone_beam(
    phantom: Phantom,
    angles_deg: Sequence[float],
    zoom_m=2.0,
    stage_offset_mm=(0.0, 0.0, 0.0),
    kvp=KVP_REF,
    cor_offset_mm: float = 0.0,
    scanner: ScannerConfig | None = None,
    spectrum: Spectrum | None = None,
    n_threads: int | None = None,
    sod_mm=None,
    odd_mm=None,
    sdd_mm=None,
    frames: FrameParams | None = None,
    detector_tilt_deg: float = 0.0,
) -> np.ndarray:
    """Noise-free polychromatic transmission ``I/I0`` ``(K, nv, nu)`` float32.

    ``zoom_m`` (or ``sod_mm`` + ``odd_mm``: R1, R2), ``stage_offset_mm`` and ``kvp`` may be scalars
    (``stage``: one 3-vector) or per-frame sequences (Variable-Zoom trajectory).  An explicit
    ``spectrum`` overrides the ``kvp``-derived spectra for every frame.  ``frames`` (a prebuilt
    :class:`FrameParams`) replaces all the per-frame arguments.
    """
    scanner = scanner or ScannerConfig()
    fp = frames if frames is not None else FrameParams.build(
        angles_deg, zoom_m, stage_offset_mm, kvp, 1.0, sod_mm, odd_mm, scanner.sdd_mm if sdd_mm is None else sdd_mm)
    corners = np.stack([p.corners() for p in phantom.primitives])
    cor_arr = np.broadcast_to(np.asarray(cor_offset_mm, dtype=np.float64), (fp.n,))

    def _one(k: int) -> np.ndarray:
        L = frame_path_lengths(phantom, scanner, float(fp.zoom_m[k]), math.radians(float(fp.angles_deg[k])),
                               fp.stage_offset_mm[k], float(cor_arr[k]), corners, float(fp.sdd_mm[k]),
                               float(fp.sod_mm[k]), detector_tilt_deg=detector_tilt_deg)
        return polychromatic_transmission(L, spectrum if spectrum is not None else spectrum_for_kvp(fp.kvp[k]))

    workers = n_threads or min(4, os.cpu_count() or 1)
    if workers > 1 and fp.n > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            return np.stack(list(ex.map(_one, range(fp.n))))
    return np.stack([_one(k) for k in range(fp.n)])


def simulate_projections(
    phantom: Phantom,
    angles_deg: Sequence[float],
    zoom_m=2.0,
    stage_offset_mm=(0.0, 0.0, 0.0),
    exposure_units: float | None = None,
    cor_offset_mm: float = 0.0,
    scanner: ScannerConfig | None = None,
    spectrum: Spectrum | None = None,
    detector_seed: int = 0,
    noise_seed: int | None = None,
    noise: bool = True,
    artifacts: bool = True,
    keep_transmission: bool = False,
    n_threads: int | None = None,
    kvp=KVP_REF,
    time_s=None,
    sod_mm=None,
    odd_mm=None,
    sdd_mm=None,
    frames: FrameParams | None = None,
) -> Projections:
    """Simulate a cone-beam acquisition (circular or per-angle Variable-Zoom trajectory).

    Geometry: ``sod_mm`` (R1) + ``odd_mm`` (R2) per frame or scalar when given, else ``zoom_m``
    with ``SDD = scanner.sdd_mm`` (``sdd_mm`` overrides it per frame, with ``sod_mm``).
    ``frames`` (a prebuilt :class:`FrameParams`, e.g. from a trajectory) replaces ``angles_deg``,
    the geometry, ``kvp`` and ``time_s``.

    Photon budget: ``time_s`` (scalar or per frame) is the exposure time of each frame, giving
    ``I0_k = photons_per_unit_ref * (kvp_k / 100)^2 * time_s_k`` open-beam photons per pixel.
    Legacy form: with ``time_s=None``, ``exposure_units`` (default 1.0) is the total budget
    spread evenly over the frames, i.e. ``time_s = exposure_units / K`` at the given ``kvp``.

    The flat field is ``(nv, nu)`` when every frame has the same ``I0`` and ``(K, nv, nu)``
    otherwise; ``Projections.line_integrals`` handles both.
    """
    scanner = scanner or ScannerConfig()
    if frames is not None:
        if exposure_units is not None:
            raise ValueError("frames carry time_s; do not give exposure_units")
        fp = frames
    else:
        n = np.asarray(angles_deg).size
        if time_s is None:
            time_s = (1.0 if exposure_units is None else float(exposure_units)) / max(n, 1)
        elif exposure_units is not None:
            raise ValueError("give either time_s (per frame) or the legacy exposure_units (total), not both")
        fp = FrameParams.build(angles_deg, zoom_m, stage_offset_mm, kvp, time_s, sod_mm, odd_mm,
                               scanner.sdd_mm if sdd_mm is None else sdd_mm)

    fp_actual = fp
    cor_per_frame = np.full(fp.n, float(cor_offset_mm), dtype=np.float64)
    tilt_deg = 0.0
    if artifacts:
        mech_rng = np.random.default_rng(np.random.SeedSequence([int(detector_seed), int(noise_seed or 0), 313]))
        runout_rng = np.random.default_rng(np.random.SeedSequence([int(detector_seed), 919]))
        phi0 = float(runout_rng.uniform(0.0, 2.0 * math.pi))
        th = np.deg2rad(fp.angles_deg)
        d_stage = mech_rng.normal(0.0, scanner.stage_jitter_mm, size=(fp.n, 3))
        d_stage[:, 0] += scanner.rotary_runout_mm * np.cos(th + phi0)
        d_stage[:, 1] += scanner.rotary_runout_mm * np.sin(th + phi0)
        d_ang = mech_rng.normal(0.0, scanner.angle_jitter_deg, size=(fp.n,)) + scanner.rotary_backlash_deg * np.sin(2.0 * th + phi0)
        warmup = None
        if scanner.thermal_drift_u_mm != 0.0 or scanner.thermal_drift_z_mm != 0.0:
            # Smooth (non-linear) warm-up: a 0/180 deg static COR fit cannot cancel it at intermediate angles.
            t_end = np.cumsum(np.asarray(fp.time_s, dtype=np.float64))
            tau = 0.5 * float(t_end[-1])
            warmup = 1.0 - np.exp(-(t_end - 0.5 * np.asarray(fp.time_s, dtype=np.float64)) / tau) if tau > 0 else np.zeros(fp.n)
            d_stage[:, 2] += scanner.thermal_drift_z_mm * warmup
        fp_actual = FrameParams(
            angles_deg=fp.angles_deg + d_ang,
            zoom_m=fp.zoom_m,
            stage_offset_mm=fp.stage_offset_mm + d_stage,
            kvp=fp.kvp,
            time_s=fp.time_s,
            sod_mm=fp.sod_mm,
            sdd_mm=fp.sdd_mm,
        )
        # COR depends on R1/R2 (via lateral source offset) and drifts linearly across a scan.
        cor_per_frame += scanner.source_offset_u_mm * (fp.odd_mm / fp.sdd_mm)
        if fp.n > 1:
            cor_per_frame += scanner.axis_drift_mm * np.linspace(-0.5, 0.5, fp.n)
        if warmup is not None:
            cor_per_frame += scanner.thermal_drift_u_mm * warmup
        tilt_deg = scanner.detector_tilt_deg * (1.0 if (int(detector_seed) % 2 == 0) else -1.0)

    trans = project_cone_beam(phantom, fp_actual.angles_deg, scanner=scanner, cor_offset_mm=cor_per_frame,
                              spectrum=spectrum, n_threads=n_threads, frames=fp_actual,
                              detector_tilt_deg=tilt_deg)

    det = DetectorModel.create(scanner, detector_seed, artifacts)
    i0 = np.asarray(scanner.photons_per_frame(fp.kvp, fp.time_s), dtype=np.float64)  # (K,)
    uniform_i0 = is_uniform(i0)
    trans_eff = trans
    if artifacts:
        from scipy.ndimage import gaussian_filter

        trans_eff = np.empty_like(trans)
        scatter = np.zeros_like(trans)
        for k in range(fp.n):
            kvp_fac = (float(fp.kvp[k]) / KVP_REF) ** 2
            spot_mm = scanner.focal_spot_sigma_mm + scanner.focal_spot_power_coeff_mm * kvp_fac
            sig_spot = max(0.0, (float(fp.zoom_m[k]) - 1.0) * spot_mm / scanner.det_pitch_mm)
            sig_tot = math.hypot(sig_spot, scanner.detector_psf_sigma_px)
            t_k = gaussian_filter(trans[k], sigma=sig_tot, mode="nearest") if sig_tot > 1e-3 else trans[k]
            trans_eff[k] = t_k
            if scanner.scatter_fraction > 0.0:
                obj_att = np.maximum(0.0, 1.0 - t_k) * float(i0[k])
                scatter[k] = scanner.scatter_fraction * gaussian_filter(obj_att, sigma=scanner.scatter_sigma_px,
                                                                        mode="nearest")
        expected = trans_eff * (i0[:, None, None] * det.gain_true[None]).astype(np.float32) + scatter
    else:
        expected = trans_eff * (i0[:, None, None] * det.gain_true[None]).astype(np.float32)

    if noise:
        rng = np.random.default_rng(noise_seed)
        dark_mean = (scanner.dark_offset_counts
                     + scanner.dark_current_per_s * fp.time_s[:, None, None].astype(np.float32))
        if artifacts:
            dark_mean = dark_mean + det.hot_dark_counts[None]
        counts = rng.poisson(np.maximum(0.0, expected)).astype(np.float32) + dark_mean
        if scanner.readout_noise_std > 0.0:
            counts = counts + rng.normal(0.0, scanner.readout_noise_std, size=counts.shape).astype(np.float32)
        np.maximum(counts, 0.0, out=counts)
    else:
        counts = expected.astype(np.float32)
    if uniform_i0:
        flat = (float(i0[0]) * det.gain_flat).astype(np.float32)
    else:
        flat = (i0[:, None, None] * det.gain_flat[None]).astype(np.float32)

    z0 = float(fp.zoom_m[0])
    geometry = {
        "zoom_m": z0,
        "sdd_mm": float(fp.sdd_mm[0]),
        "sod_mm": float(fp.sod_mm[0]),
        "odd_mm": float(fp.sdd_mm[0] - fp.sod_mm[0]),
        "det_rows": scanner.det_rows,
        "det_cols": scanner.det_cols,
        "det_pitch_mm": scanner.det_pitch_mm,
        "stage_offset_mm": fp.stage_offset_mm[0].tolist(),
        "exposure_units": float(i0.sum() / scanner.photons_per_unit),
        "i0_per_frame": float(i0[0]) if uniform_i0 else [float(v) for v in i0],
        "fov_mm": scanner.det_cols * scanner.det_pitch_mm / z0,
        "nominal_cor_offset_mm": 0.0,
        "kvp": float(fp.kvp[0]) if is_uniform(fp.kvp) else None,
        "time_s": float(fp.time_s[0]) if is_uniform(fp.time_s) else None,
        "per_frame_geometry": not fp.uniform_geometry,
        "flat_per_frame": not uniform_i0,
        "frames": {
            "zoom_m": [float(v) for v in fp.zoom_m],
            "sod_mm": [float(v) for v in fp.sod_mm],
            "odd_mm": [float(v) for v in fp.odd_mm],
            "sdd_mm": [float(v) for v in fp.sdd_mm],
            "stage_offset_mm": [[float(c) for c in row] for row in fp.stage_offset_mm],
            "kvp": [float(v) for v in fp.kvp],
            "time_s": [float(v) for v in fp.time_s],
            "i0_per_frame": [float(v) for v in i0],
        },
    }
    return Projections(
        counts=counts,
        flat=flat,
        angles_deg=fp.angles_deg,
        geometry=geometry,
        transmission=trans if keep_transmission else None,
        hidden={"cor_offset_mm": float(cor_offset_mm), "ring_cols": list(det.ring_cols), "detector_seed": detector_seed},
        transmission_stats=transmission_stats(counts, flat),
    )


def simulate_scan(
    phantom: Phantom,
    angles_deg: Sequence[float] | None = None,
    zoom_m=2.0,
    stage_offset_mm=(0.0, 0.0, 0.0),
    kvp=KVP_REF,
    time_s=1.0,
    trajectory: Sequence[Mapping[str, Any]] | None = None,
    sod_mm=None,
    odd_mm=None,
    **kw,
) -> Projections:
    """Per-frame-exposure front end: ``time_s`` is *per frame*; either ``angles_deg`` (+ scalar or
    per-frame ``zoom_m`` / ``stage_offset_mm`` / ``kvp`` / ``time_s``) or a ``trajectory`` list of
    ``{angle_deg, zoom_m | sod_mm + odd_mm, stage_x, stage_y, stage_z, kvp, time_s}`` (missing keys use the
    other arguments)."""
    scanner = kw.get("scanner") or ScannerConfig()
    if trajectory is not None:
        if angles_deg is not None:
            raise ValueError("give either angles_deg or trajectory")
        if sod_mm is not None or odd_mm is not None:  # top-level R1/R2 fill frames without their own geometry
            sod_d = DEFAULT_SOD_MM if sod_mm is None else float(sod_mm)
            odd_d = DEFAULT_ODD_MM if odd_mm is None else float(odd_mm)
            trajectory = [f if ({"zoom_m", "sod_mm", "odd_mm"} & set(f)) else {**f, "sod_mm": sod_d, "odd_mm": odd_d}
                          for f in trajectory]
        fp = FrameParams.from_trajectory(trajectory, zoom_m, stage_offset_mm, kvp, time_s, scanner.sdd_mm)
    else:
        if angles_deg is None:
            raise ValueError("angles_deg or trajectory is required")
        fp = FrameParams.build(angles_deg, zoom_m, stage_offset_mm, kvp, time_s, sod_mm, odd_mm, scanner.sdd_mm)
    return simulate_projections(phantom, fp.angles_deg, frames=fp, **kw)


def scout(phantom: Phantom, zoom_m: float, stage_offset_mm=(0.0, 0.0, 0.0), exposure_units: float | None = None,
          **kw) -> Projections:
    """Two orthogonal positioning projections at 0 deg and 90 deg (legacy default: 0.5 exposure units)."""
    if exposure_units is None and kw.get("time_s") is None:
        exposure_units = 0.5
    return simulate_projections(phantom, [0.0, 90.0], zoom_m, stage_offset_mm, exposure_units, **kw)


def acquire_scan(
    phantom: Phantom,
    zoom_m,
    stage_offset_mm=(0.0, 0.0, 0.0),
    n_projections: int = 60,
    start_deg: float = 0.0,
    end_deg: float = 360.0,
    exposure_units: float | None = None,
    **kw,
) -> Projections:
    """Circular scan with ``n_projections`` equally spaced views over ``[start, end)`` (legacy default: 10 units)."""
    if exposure_units is None and kw.get("time_s") is None:
        exposure_units = 10.0
    angles = np.linspace(start_deg, end_deg, n_projections, endpoint=False)
    return simulate_projections(phantom, angles, zoom_m, stage_offset_mm, exposure_units, **kw)
