"""Standard-library-only client of the ``ctsim`` instrument service.

Deliberately free of NumPy and of :mod:`vzctsim.phantom` / :mod:`vzctsim.physics`, so that
the agent-side console can talk to the instrument without ever loading the simulator.

URLs: ``http://127.0.0.1:<port>`` (TCP, loopback) or ``unix:///run/ctsim/ctsim.sock``
(Unix domain socket, Linux guest).

Geometry keywords: ``sod_mm`` (R1, source to rotation axis, 35-160 mm) and ``odd_mm`` (R2, rotation
axis to detector, 35-165 mm); the legacy ``zoom_m`` (fixed SDD = 200 mm) is still accepted.
"""

from __future__ import annotations

import base64
import http.client
import json
import socket
import sys
import uuid
from array import array
from typing import Any
from urllib.parse import urlencode, urlsplit

DEFAULT_URL = "http://127.0.0.1:8765"
DEFAULT_KVP = 115.0
DEFAULT_TIME_S = 1.0
DEFAULT_SOD_MM = 100.0
DEFAULT_ODD_MM = 100.0
TRAJECTORY_KEYS = ("angle_deg", "zoom_m", "sod_mm", "odd_mm", "stage_x", "stage_y", "stage_z", "kvp", "time_s")


def _geometry_body(zoom_m: float | None = None, sod_mm: float | None = None, odd_mm: float | None = None) -> dict:
    """Request keys of the source/detector geometry (``None`` values are omitted: the server fills defaults)."""
    out: dict[str, Any] = {}
    if sod_mm is not None:
        out["sod_mm"] = sod_mm
    if odd_mm is not None:
        out["odd_mm"] = odd_mm
    if zoom_m is not None:
        out["zoom_m"] = zoom_m
    return out


class InstrumentError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"[{status} {code}] {message}")
        self.status = status
        self.code = code
        self.message = message


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float):
        super().__init__("localhost", timeout=timeout)
        self._unix_path = path

    def connect(self) -> None:  # pragma: no cover - exercised on Linux only
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._unix_path)
        self.sock = s


def new_request_id(prefix: str = "req") -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


class InstrumentClient:
    """JSON-over-HTTP client.  Every method returns the decoded JSON body or raises :class:`InstrumentError`."""

    def __init__(self, url: str = DEFAULT_URL, timeout: float = 120.0):
        self.url = url
        self.timeout = timeout
        u = urlsplit(url)
        if u.scheme == "unix":
            self._unix = u.path or u.netloc
            self._host = None
        elif u.scheme == "http":
            if u.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError("the instrument service is loopback-only")
            self._unix = None
            self._host, self._port = u.hostname, u.port or 80
        else:
            raise ValueError(f"unsupported URL scheme {u.scheme!r} (use http:// or unix://)")

    # ---------------------------------------------------------------- transport
    def _conn(self) -> http.client.HTTPConnection:
        if self._unix is not None:
            return _UnixHTTPConnection(self._unix, self.timeout)
        return http.client.HTTPConnection(self._host, self._port, timeout=self.timeout)

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        conn = self._conn()
        try:
            data = None if body is None else json.dumps(body).encode()
            headers = {"Content-Type": "application/json"} if data is not None else {}
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
        finally:
            conn.close()
        try:
            out = json.loads(raw.decode() or "{}")
        except json.JSONDecodeError as e:
            raise InstrumentError(resp.status, "bad_response", raw[:200].decode(errors="replace")) from e
        if resp.status >= 400 or not out.get("ok", False):
            err = out.get("error", {})
            raise InstrumentError(resp.status, err.get("code", "error"), err.get("message", "request failed"))
        return out

    # --------------------------------------------------------------------- API
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def status(self) -> dict[str, Any]:
        return self._request("GET", "/status")

    def quote(self, kind: str, **params: Any) -> dict[str, Any]:
        return self._request("POST", "/quote", {"kind": kind, **params})

    def preview(self, scan_id: str, raw: bool = False, frame_index: int | None = None) -> dict[str, Any]:
        """8-bit previews of a scan; ``raw=True`` adds per-pixel ``counts_b64`` / ``transmission_b64`` (float32)."""
        q = {"scan_id": scan_id, **({"raw": "1"} if raw else {}),
             **({"frame_index": str(int(frame_index))} if frame_index is not None else {})}
        return self._request("GET", "/preview?" + urlencode(q))

    def ledger(self) -> dict[str, Any]:
        """Raw ledger records ``{"records": [...]}`` (read-only; used by the grader's collection step)."""
        return self._request("GET", "/ledger")

    def single_shot(self, angle_deg: float = 0.0, stage_mm=(0.0, 0.0, 0.0), sod_mm: float | None = None,
                    odd_mm: float | None = None, kvp: float = DEFAULT_KVP, time_s: float = DEFAULT_TIME_S,
                    request_id: str | None = None, zoom_m: float | None = None) -> dict[str, Any]:
        """One projection at ``angle_deg`` with the given stage, R1 / R2 and tube settings (0.25 units).

        The reply carries the scan record plus ``preview`` (8-bit view), ``transmission`` and
        ``intensity`` (raw detected-count min / max).  Without ``sod_mm`` / ``odd_mm`` / ``zoom_m``
        the server uses R1 = R2 = 100 mm."""
        body = {"request_id": request_id or new_request_id("shot"), "angle_deg": angle_deg, "stage_mm": list(stage_mm),
                **_geometry_body(zoom_m, sod_mm, odd_mm), "kvp": kvp, "time_s": time_s}
        return self._request("POST", "/single_shot", body)

    def reference(self, sod_mm: float | None = None, odd_mm: float | None = None, kvp: float = DEFAULT_KVP,
                  time_s: float = DEFAULT_TIME_S, request_id: str | None = None,
                  zoom_m: float | None = None) -> dict[str, Any]:
        """Open-beam reference projection with the sample moved out of the beam (0.25 units)."""
        body = {"request_id": request_id or new_request_id("ref"), **_geometry_body(zoom_m, sod_mm, odd_mm),
                "kvp": kvp, "time_s": time_s}
        return self._request("POST", "/reference", body)

    def scout(self, stage_mm, zoom_m: float | None = None, request_id: str | None = None, kvp: float = DEFAULT_KVP,
              time_s: float = DEFAULT_TIME_S, sod_mm: float | None = None, odd_mm: float | None = None
              ) -> dict[str, Any]:
        """Legacy: two positioning views (0 and 90 deg) at the given stage, geometry and tube settings (0.5 units)."""
        return self._request(
            "POST",
            "/scout",
            {"request_id": request_id or new_request_id("scout"), "stage_mm": list(stage_mm),
             **_geometry_body(zoom_m, sod_mm, odd_mm), "kvp": kvp, "time_s": time_s},
        )

    def acquire(
        self,
        stage_mm=(0.0, 0.0, 0.0),
        zoom_m: float | None = None,
        start_deg: float = 0.0,
        end_deg: float = 360.0,
        n_projections: int = 60,
        time_s: float | None = None,
        request_id: str | None = None,
        kvp: float = DEFAULT_KVP,
        trajectory: list[dict[str, Any]] | None = None,
        exposure_units: float | None = None,
        sod_mm: float | None = None,
        odd_mm: float | None = None,
    ) -> dict[str, Any]:
        """Circular scan, or (``trajectory=[{angle_deg, sod_mm, odd_mm, stage_x, stage_y, stage_z, kvp, time_s}, ...]``)
        a per-angle Variable-Zoom scan.  Geometry: ``sod_mm`` / ``odd_mm`` (R1 / R2) or the legacy ``zoom_m``.
        ``time_s`` is per frame (``exposure_units`` is its legacy alias); with a trajectory, ``stage_mm`` /
        geometry / ``kvp`` / ``time_s`` only fill in missing per-frame keys."""
        body = _acquire_body(stage_mm, zoom_m, start_deg, end_deg, n_projections, time_s, kvp, trajectory,
                             exposure_units, sod_mm, odd_mm)
        body["request_id"] = request_id or new_request_id("acq")
        return self._request("POST", "/acquire", body)

    def acquire_trajectory(self, trajectory: list[dict[str, Any]], request_id: str | None = None, **defaults: Any
                           ) -> dict[str, Any]:
        """Per-angle Variable-Zoom scan (see :meth:`acquire`)."""
        return self.acquire(trajectory=trajectory, request_id=request_id, **defaults)

    def quote_acquire(self, **kw: Any) -> dict[str, Any]:
        """Quote an :meth:`acquire` call (same keyword arguments, no charge)."""
        kw.pop("request_id", None)
        return self._request("POST", "/quote", {"kind": "acquire", **_acquire_body(**kw)})

    def lock(self, request_id: str | None = None) -> dict[str, Any]:
        return self._request("POST", "/lock", {"request_id": request_id or new_request_id("lock")})

    def start_task(self, task_id: str) -> dict[str, Any]:
        return self._request("POST", "/start_task", {"task_id": task_id})


def decode_preview_image(view: dict[str, Any]) -> tuple[bytes, int, int]:
    """``(gray8 bytes, width, height)`` of one preview view (row 0 is the *top* of the image, i.e. ``+z``)."""
    return base64.b64decode(view["data_b64"]), int(view["width"]), int(view["height"])


def decode_float_plane(view: dict[str, Any], key: str) -> array | None:
    """Row-major float32 plane ``key`` (``counts_b64`` / ``transmission_b64``) of a raw preview view, or ``None``."""
    if key not in view:
        return None
    a = array("f")
    a.frombytes(base64.b64decode(view[key]))
    if sys.byteorder != "little":
        a.byteswap()
    return a


def _acquire_body(stage_mm=(0.0, 0.0, 0.0), zoom_m: float | None = None, start_deg: float = 0.0,
                  end_deg: float = 360.0, n_projections: int = 60, time_s: float | None = None,
                  kvp: float = DEFAULT_KVP, trajectory: list[dict[str, Any]] | None = None,
                  exposure_units: float | None = None, sod_mm: float | None = None,
                  odd_mm: float | None = None) -> dict[str, Any]:
    if time_s is None:
        time_s = DEFAULT_TIME_S if exposure_units is None else exposure_units
    body: dict[str, Any] = {"stage_mm": list(stage_mm), **_geometry_body(zoom_m, sod_mm, odd_mm), "kvp": kvp,
                            "time_s": time_s}
    if trajectory is not None:
        body["trajectory"] = [dict(f) for f in trajectory]
    else:
        body.update(start_deg=start_deg, end_deg=end_deg, n_projections=n_projections)
    return body


def parse_trajectory(obj: Any) -> list[dict[str, Any]]:
    """Normalise a trajectory document: a list of frames or ``{"trajectory": [...]}``.

    Each frame is ``{angle_deg, sod_mm?, odd_mm?, zoom_m?, stage_x?, stage_y?, stage_z?, kvp?, time_s?}`` (numbers);
    ``stage_mm: [x, y, z]`` is accepted as shorthand for the three stage keys.  Range checks
    are left to the instrument (``quote`` reports them without charging).
    """
    frames = obj.get("trajectory") if isinstance(obj, dict) else obj
    if not isinstance(frames, list) or not frames:
        raise ValueError("trajectory must be a non-empty list of frames (or {\"trajectory\": [...]})")
    out = []
    for k, f in enumerate(frames):
        if not isinstance(f, dict):
            raise ValueError(f"trajectory[{k}] must be an object")
        f = dict(f)
        if "stage_mm" in f:
            st = f.pop("stage_mm")
            if not isinstance(st, (list, tuple)) or len(st) != 3:
                raise ValueError(f"trajectory[{k}].stage_mm must be [x, y, z]")
            f.setdefault("stage_x", st[0])
            f.setdefault("stage_y", st[1])
            f.setdefault("stage_z", st[2])
        extra = set(f) - set(TRAJECTORY_KEYS)
        if extra:
            raise ValueError(f"trajectory[{k}] has unknown keys {sorted(extra)}")
        if "angle_deg" not in f:
            raise ValueError(f"trajectory[{k}] needs angle_deg")
        for key, v in f.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"trajectory[{k}].{key} must be a number")
        out.append({key: float(v) for key, v in f.items()})
    return out


def load_trajectory_file(path: str) -> list[dict[str, Any]]:
    """Read and normalise a ``trajectory.json`` file (see :func:`parse_trajectory`)."""
    with open(path, encoding="utf-8") as f:
        return parse_trajectory(json.load(f))
