"""Append-only, crash-recoverable exposure-budget ledger (``ledger.jsonl``).

The ledger lives in the service account's private directory and is the single source of
truth for the exposure budget.  Every state change is one JSON line, written and
``fsync``-ed before the change takes effect, so the state can always be rebuilt by
replaying the file:

``init``      ``total_budget``
``reserve``   ``txn``, ``request_id``, ``scan_id``, ``kind``, ``params``, ``params_hash``, ``cost``
``commit``    ``txn``, ``scan_id``, ``cost``, ``files`` (sha256), ``response`` (public, cached)
``rollback``  ``txn``, ``reason``
``lock``      ``request_id``

``params`` is the service's canonical, validated request (:func:`vzctsim.service.validate_params`):
every exposure carries ``stage_mm, kvp, time_s`` and its geometry (``sod_mm, odd_mm`` = R1, R2 plus the
derived ``zoom_m``, or the legacy ``zoom_m`` alone); single shots add ``angle_deg``; circular
acquisitions add ``start_deg, end_deg, n_projections``; per-angle acquisitions carry ``trajectory``
(every frame with ``angle_deg, zoom_m[, sod_mm, odd_mm], stage_x/y/z, kvp, time_s``) and
``n_projections``.  ``cost`` is always server-derived from
``params`` (acquire: ``2.0 + 0.35 * sum_k (kvp_k / 115)^2 * time_s_k``), never client-supplied.

Budget arithmetic: ``remaining = total - committed - reserved``.  A reservation is taken
before rendering (so concurrent requests can never jointly overdraw), converted into a
charge on ``commit`` and released on ``rollback``.  A reservation that has neither (the
service died mid-render) is rolled back by :meth:`Ledger.recover` on the next start.

Idempotency: every chargeable request carries a client ``request_id``.  A repeated
``request_id`` with identical parameters returns the cached committed response without a
second charge (waiting for an in-flight transaction if necessary); with different
parameters it is refused.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EPS = 1e-9


class LedgerError(Exception):
    """Refusal with a machine-readable ``code`` and an HTTP-like ``status``."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message}


def params_hash(kind: str, params: dict[str, Any]) -> str:
    blob = json.dumps({"kind": kind, "params": params}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Txn:
    txn: str
    request_id: str
    scan_id: str
    kind: str
    params: dict[str, Any]
    params_hash: str
    cost: float
    state: str = "pending"  # pending | committed | rolled_back
    response: dict[str, Any] | None = None
    files: dict[str, str] = field(default_factory=dict)
    ts: float = 0.0


class Ledger:
    """Thread-safe JSONL ledger.  All public methods are atomic w.r.t. each other."""

    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)
        self._cv = threading.Condition(threading.RLock())
        self.total_budget: float | None = None
        self.locked = False
        self.txns: dict[str, Txn] = {}
        self.by_request: dict[str, str] = {}
        self.n_reserved = 0  # number of scan ids handed out (monotonic, includes rollbacks)
        self._seq = 0
        if self.path.exists():
            self._replay()

    # ------------------------------------------------------------------ io
    def _replay(self) -> None:
        with open(self.path, encoding="utf-8") as f:
            for ln, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # A torn final line (crash during write) is ignored; anything else is corruption.
                    rest = f.read().strip()
                    if rest:
                        raise LedgerError("ledger_corrupt", f"unparseable ledger line {ln + 1}", 500)
                    break
                self._apply(rec)
                self._seq = max(self._seq, int(rec.get("seq", -1)) + 1)

    def _append(self, rec: dict[str, Any]) -> dict[str, Any]:
        rec = {"seq": self._seq, "ts": time.time(), **rec}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        self._seq += 1
        self._apply(rec)
        return rec

    def _apply(self, rec: dict[str, Any]) -> None:
        ev = rec["event"]
        if ev == "init":
            self.total_budget = float(rec["total_budget"])
        elif ev == "reserve":
            t = Txn(
                txn=rec["txn"],
                request_id=rec["request_id"],
                scan_id=rec["scan_id"],
                kind=rec["kind"],
                params=rec["params"],
                params_hash=rec["params_hash"],
                cost=float(rec["cost"]),
                ts=float(rec.get("ts", 0.0)),
            )
            self.txns[t.txn] = t
            self.by_request[t.request_id] = t.txn
            self.n_reserved += 1
        elif ev == "commit":
            t = self.txns[rec["txn"]]
            t.state = "committed"
            t.response = rec.get("response")
            t.files = rec.get("files", {})
        elif ev == "rollback":
            t = self.txns[rec["txn"]]
            t.state = "rolled_back"
            # A rolled-back request may be retried under the same request_id.
            if self.by_request.get(t.request_id) == t.txn:
                del self.by_request[t.request_id]
        elif ev == "lock":
            self.locked = True

    # ------------------------------------------------------------- queries
    @property
    def initialized(self) -> bool:
        return self.total_budget is not None

    def _sum(self, state: str) -> float:
        return float(sum(t.cost for t in self.txns.values() if t.state == state))

    def spent(self) -> float:
        with self._cv:
            return round(self._sum("committed"), 6)

    def reserved(self) -> float:
        with self._cv:
            return round(self._sum("pending"), 6)

    def remaining(self) -> float | None:
        with self._cv:
            if self.total_budget is None:
                return 0.0
            if self.total_budget <= 0:
                return None
            return round(self.total_budget - self._sum("committed") - self._sum("pending"), 6)

    def committed(self) -> list[Txn]:
        with self._cv:
            return sorted((t for t in self.txns.values() if t.state == "committed"), key=lambda t: t.ts)

    def pending(self) -> list[Txn]:
        with self._cv:
            return [t for t in self.txns.values() if t.state == "pending"]

    # ----------------------------------------------------------- mutations
    def init(self, total_budget: float) -> None:
        with self._cv:
            if self.initialized:
                raise LedgerError("already_initialized", "ledger already initialised", 409)
            self._append({"event": "init", "total_budget": float(total_budget)})

    def reserve(self, request_id: str, kind: str, params: dict[str, Any], cost: float, scan_id_fmt: str) -> tuple[Txn, bool]:
        """Reserve ``cost`` units.

        Returns ``(txn, fresh)``.  ``fresh == False`` means ``request_id`` was already
        committed with identical parameters: the caller must return ``txn.response``
        without rendering.  ``scan_id_fmt`` is formatted with ``n`` (scan counter).
        """
        if not isinstance(request_id, str) or not (1 <= len(request_id) <= 128):
            raise LedgerError("bad_request_id", "request_id must be a non-empty string (<= 128 chars)", 400)
        ph = params_hash(kind, params)
        with self._cv:
            if not self.initialized:
                raise LedgerError("not_initialized", "no episode has been initialised", 409)
            while True:
                tid = self.by_request.get(request_id)
                if tid is None:
                    break
                t = self.txns[tid]
                if t.params_hash != ph:
                    raise LedgerError(
                        "request_id_conflict", f"request_id {request_id!r} was already used with different parameters", 409
                    )
                if t.state == "committed":
                    return t, False
                # In flight under the same request_id (double click / client retry): wait for it.
                self._cv.wait(timeout=1.0)
            if self.locked:
                raise LedgerError("locked", "acquisition is locked (Finish Acquisition); no further exposures", 409)
            cost = round(float(cost), 6)
            rem = self.remaining()
            if rem is not None and cost > rem + EPS:
                raise LedgerError(
                    "insufficient_budget", f"{kind} costs {cost:.2f} units but only {rem:.2f} remain", 402
                )
            scan_id = scan_id_fmt.format(n=self.n_reserved)
            rec = self._append(
                {
                    "event": "reserve",
                    "txn": uuid.uuid4().hex,
                    "request_id": request_id,
                    "scan_id": scan_id,
                    "kind": kind,
                    "params": params,
                    "params_hash": ph,
                    "cost": cost,
                }
            )
            return self.txns[rec["txn"]], True

    def commit(self, txn: Txn, response: dict[str, Any], files: dict[str, str]) -> None:
        with self._cv:
            if txn.state != "pending":
                raise LedgerError("bad_txn_state", f"cannot commit a {txn.state} transaction", 500)
            self._append(
                {"event": "commit", "txn": txn.txn, "scan_id": txn.scan_id, "cost": txn.cost, "files": files, "response": response}
            )
            self._cv.notify_all()

    def rollback(self, txn: Txn, reason: str) -> None:
        with self._cv:
            if txn.state != "pending":
                return
            self._append({"event": "rollback", "txn": txn.txn, "scan_id": txn.scan_id, "reason": str(reason)[:500]})
            self._cv.notify_all()

    def lock(self, request_id: str | None = None) -> bool:
        """Lock acquisition.  Returns ``True`` if this call locked it, ``False`` if already locked."""
        with self._cv:
            if not self.initialized:
                raise LedgerError("not_initialized", "no episode has been initialised", 409)
            if self.locked:
                return False
            self._append({"event": "lock", "request_id": request_id})
            return True

    def recover(self) -> list[Txn]:
        """Roll back reservations left pending by a crash.  Returns the rolled-back transactions."""
        with self._cv:
            stale = self.pending()
            for t in stale:
                self.rollback(t, "recovered_after_restart")
            return stale
