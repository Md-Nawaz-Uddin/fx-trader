# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Persist lab scores so later hunts can prefer +EV setups."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from forex.config import (
    HUNT_SETUP_IDS,
    HUNT_TF_RULES,
    LAB_HISTORY_PATH,
    LAB_REPORT_PATH,
    LAB_TAPS_PATH,
    SESSIONS_UTC,
)


def session_for_hour(hour: int) -> str:
    for name, lo, hi in SESSIONS_UTC:
        if lo <= hour < hi:
            return name
    return "unknown"


def session_bucket(ts: str) -> str:
    """UTC session label for a lab tap timestamp ('YYYY-MM-DD HH:MM:SS+00:00')."""
    try:
        return session_for_hour(int(str(ts)[11:13]))
    except (TypeError, ValueError):
        return "unknown"


def session_for_epoch(ts: float | None = None) -> str:
    """UTC session label for an epoch (default: now) — what the live gate asks."""
    t = time.time() if ts is None else float(ts)
    return session_for_hour(datetime.fromtimestamp(t, tz=timezone.utc).hour)


def _summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "generated_at": payload.get("generated_at"),
        "pair_hours": payload.get("pair_hours"),
        "cache_pairs": payload.get("cache_pairs"),
        "overall": payload.get("overall"),
        "by_setup": payload.get("by_setup"),
        "by_tf": payload.get("by_tf"),
        "by_side": payload.get("by_side"),
        "best_positive": payload.get("best_positive"),
        "by_combo_ranked": (payload.get("by_combo_ranked") or [])[:20],
        "n_taps": payload.get("n_taps"),
    }


def persist_lab(
    payload: dict[str, Any],
    taps: list[dict[str, Any]],
    *,
    report_path: Path | None = None,
    taps_path: Path | None = None,
    history_path: Path | None = None,
) -> dict[str, Path]:
    """Write latest report, full tap tape, and append a history row."""
    report_path = report_path or LAB_REPORT_PATH
    taps_path = taps_path or LAB_TAPS_PATH
    history_path = history_path or LAB_HISTORY_PATH
    report_path.parent.mkdir(parents=True, exist_ok=True)

    stored = dict(payload)
    stored.pop("taps", None)
    stored["n_taps"] = len(taps)
    stored["score_files"] = {
        "report": report_path.name,
        "taps": taps_path.name,
        "history": history_path.name,
    }
    report_path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
    taps_path.write_text(json.dumps(taps), encoding="utf-8")
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_summary(stored), default=str) + "\n")
    return {"report": report_path, "taps": taps_path, "history": history_path}


def load_history(*, history_path: Path | None = None) -> list[dict[str, Any]]:
    path = history_path or LAB_HISTORY_PATH
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def last_report(*, report_path: Path | None = None) -> dict[str, Any] | None:
    path = report_path or LAB_REPORT_PATH
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


ALL_CLASSES = "*"


def _lab_cache_key(report_path: Path | None) -> tuple[str, float]:
    path = report_path or LAB_REPORT_PATH
    try:
        return (str(path), path.stat().st_mtime)
    except OSError:
        return (str(path), 0.0)


_PREF_CACHE: dict[tuple, list[dict[str, Any]]] = {}
_VETO_CACHE: dict[tuple, set[tuple[str, str, str]]] = {}
_GATE_CACHE: dict[tuple, dict[str, Any]] = {}


def gate_status(*, report_path: Path | None = None) -> dict[str, Any]:
    """Whether the lab's allowed rows may be traded at all.

    ``open`` is True only when the latest report carries a ``gate_check`` that
    passed: the rows held on trades that came after the ones they were picked
    from, and they beat the same pick on shuffled results. A missing report,
    a report without the check, or a failed check all keep the hunter idle.
    ``why`` is the sentence the lab and the runner show.
    """
    from forex.config import HUNT_REQUIRE_GATE_CHECK

    if not HUNT_REQUIRE_GATE_CHECK:
        return {"open": True, "why": "gate check not required"}
    key = _lab_cache_key(report_path)
    hit = _GATE_CACHE.get(key)
    if hit is not None:
        return dict(hit)
    data = last_report(report_path=report_path)
    chk = (data or {}).get("gate_check")
    if data is None:
        out: dict[str, Any] = {
            "open": False,
            "why": "no lab report yet — run python -m forex.test",
        }
    elif not isinstance(chk, dict):
        out = {
            "open": False,
            "why": "lab report carries no gate check — run python -m forex.test",
        }
    else:
        out = {
            "open": bool(chk.get("passes")),
            "why": str(chk.get("verdict") or "gate check failed"),
            "forward_n": chk.get("forward_n"),
            "forward_ev_r": chk.get("forward_ev_r"),
            "shuffle_p": chk.get("shuffle_p"),
            "generated_at": data.get("generated_at"),
        }
    _GATE_CACHE.clear()
    _GATE_CACHE[key] = dict(out)
    return out


def session_vetoes(
    *,
    min_n: int | None = None,
    min_ev: float | None = None,
    report_path: Path | None = None,
    session_rows: list[dict[str, Any]] | None = None,
) -> set[tuple[str, str, str]]:
    """(combo, asset_class, session) where the session itself has n≥min_n and EV<min_ev.

    stock macd_power@5min is +0.17R all-day because NY is +0.48R (n=28). The
    overlap is +0.03R on n=94, and both 28 Oct overlap shorts lost. When a
    session has its own full sample and does not clear the gate, the all-day
    class row must not carry it.
    """
    from forex.config import HUNT_MIN_EV_R, HUNT_MIN_SESSION_N

    need_n = int(HUNT_MIN_SESSION_N if min_n is None else min_n)
    need_ev = float(HUNT_MIN_EV_R if min_ev is None else min_ev)
    cache_key: tuple | None = None
    if session_rows is None:
        cache_key = (*_lab_cache_key(report_path), need_n, need_ev)
        hit = _VETO_CACHE.get(cache_key)
        if hit is not None:
            return set(hit)
        data = last_report(report_path=report_path)
        session_rows = (data or {}).get("by_combo_class_session_ranked") or []
    out: set[tuple[str, str, str]] = set()
    for row in session_rows or []:
        combo = str(row.get("combo") or "")
        klass = str(row.get("asset_class") or "").lower()
        sess = str(row.get("session") or "")
        if not combo or not klass or not sess or sess == "unknown":
            continue
        if int(row.get("n") or 0) < need_n:
            continue
        if float(row.get("expectancy_r") or 0.0) < need_ev:
            out.add((combo, klass, sess))
    if cache_key is not None:
        _VETO_CACHE.clear()
        _VETO_CACHE[cache_key] = set(out)
    return out


def preferred_combos(
    *,
    min_n: int | None = None,
    min_ev: float | None = None,
    report_path: Path | None = None,
    ranked_rows: list[dict[str, Any]] | None = None,
    class_rows: list[dict[str, Any]] | None = None,
    session_rows: list[dict[str, Any]] | None = None,
    ignore_gate_check: bool = False,
) -> list[dict[str, Any]]:
    """+EV setup@tf rows from the latest lab — used to gate the live hunter.

    Read from the report file, the list is empty while ``gate_status`` is
    closed. ``ignore_gate_check`` returns the candidate rows anyway (an open
    trade's flip exit, the lab's own display).

    Rows carry ``asset_class``: a concrete class (``"stock"``, ``"metal"`` …)
    when the per-class sample clears the gate, or ``"*"`` when the all-class
    aggregate does; and ``session`` (``"overlap 12-16"`` …) when only that
    class × UTC-session sample clears it. Live asks
    ``combo_is_live_allowed(setup, tf, asset_class, session=...)`` which
    accepts a class+session row, else a class row, else an all-class row.

    Pass ``ranked_rows`` / ``class_rows`` / ``session_rows`` (this run's
    ``by_combo_ranked`` / ``by_combo_class_ranked`` /
    ``by_combo_class_session_ranked``) so a lab hunt snapshot matches the
    report about to be written, not the previous file.
    """
    from forex.config import (
        HUNT_MIN_CLASS_N,
        HUNT_MIN_COMBO_N,
        HUNT_MIN_EV_R,
        HUNT_MIN_SESSION_N,
    )

    if min_n is None:
        min_n = HUNT_MIN_COMBO_N
    if min_ev is None:
        min_ev = HUNT_MIN_EV_R
    cache_key: tuple | None = None
    if ranked_rows is None and class_rows is None and session_rows is None:
        if not ignore_gate_check and not gate_status(report_path=report_path)["open"]:
            return []
        cache_key = (*_lab_cache_key(report_path), min_n, min_ev)
        hit = _PREF_CACHE.get(cache_key)
        if hit is not None:
            return list(hit)
        data = last_report(report_path=report_path)
        if not data:
            return []
        # Prefer by_combo_ranked (full book) so HUNT_MIN_COMBO_N can admit combos
        # that lab's best_positive list (hard-coded n≥20) still excludes.
        ranked_rows = data.get("by_combo_ranked") or data.get("best_positive") or []
        class_rows = data.get("by_combo_class_ranked") or []
        session_rows = data.get("by_combo_class_session_ranked") or []
    out: list[dict[str, Any]] = []

    def _admit(
        row: dict[str, Any], klass: str, need_n: int, session: str | None = None
    ) -> None:
        combo = str(row.get("combo") or "")
        if "@" not in combo:
            return
        if int(row.get("n") or 0) < need_n:
            return
        if float(row.get("expectancy_r") or 0) < float(min_ev):
            return
        sid, tf = combo.split("@", 1)
        if sid not in HUNT_SETUP_IDS or tf not in HUNT_TF_RULES:
            return
        out.append(
            {
                "combo": combo,
                "setup": sid,
                "tf": tf,
                "asset_class": klass,
                "session": session,
                "n": row.get("n"),
                "wr_pct": row.get("wr_pct"),
                "wilson90_lower_pct": row.get("wilson90_lower_pct"),
                "expectancy_r": row.get("expectancy_r"),
            }
        )

    for row in ranked_rows or []:
        _admit(row, ALL_CLASSES, int(min_n))
    for row in class_rows or []:
        klass = str(row.get("asset_class") or "").lower()
        if klass:
            _admit(row, klass, int(max(min_n, HUNT_MIN_CLASS_N)))
    for row in session_rows or []:
        klass = str(row.get("asset_class") or "").lower()
        sess = str(row.get("session") or "")
        if klass and sess and sess != "unknown":
            _admit(row, klass, int(max(min_n, HUNT_MIN_SESSION_N)), sess)
    out.sort(key=lambda r: -float(r.get("expectancy_r") or 0))
    if cache_key is not None:
        _PREF_CACHE.clear()
        _PREF_CACHE[cache_key] = list(out)
    return out


def lab_row_for(
    setup_id: str,
    tf: str,
    asset_class: str | None,
    memory: list[dict[str, Any]] | None = None,
    *,
    session: str | None = None,
    report_path: Path | None = None,
    ignore_gate_check: bool = False,
) -> dict[str, Any] | None:
    """The lab row that admits this setup@tf for this class.

    Most specific wins: class × ``session`` row, then the class row (all
    sessions), then the all-class ``"*"`` row. Pass ``session`` as the label
    for *now* (``session_for_epoch()``); ``None`` ignores session rows.
    """
    combos = (
        memory
        if memory is not None
        else preferred_combos(
            report_path=report_path, ignore_gate_check=ignore_gate_check
        )
    )
    want = f"{setup_id}@{tf}"
    klass = str(asset_class or "").lower()
    if session is not None and klass:
        if (want, klass, session) in session_vetoes(report_path=report_path):
            return None
    class_row = None
    fallback = None
    for row in combos:
        if row.get("combo") != want:
            continue
        rc = str(row.get("asset_class") or ALL_CLASSES)
        rs = row.get("session")
        if klass and rc == klass:
            if rs is None:
                if class_row is None:
                    class_row = row
            elif session is not None and rs == session:
                return row
        elif rc == ALL_CLASSES and rs is None and fallback is None:
            fallback = row
    return class_row or fallback


def preferred_setup_order(
    *,
    report_path: Path | None = None,
) -> tuple[str, ...]:
    """+EV setups first (by EV), then remaining hunt setups."""
    seen: list[str] = []
    for row in preferred_combos(report_path=report_path):
        sid = row["setup"]
        if sid in HUNT_SETUP_IDS and sid not in seen:
            seen.append(sid)
    rest = [s for s in HUNT_SETUP_IDS if s not in seen]
    return tuple(seen + rest)


def combo_is_live_allowed(
    setup_id: str,
    tf: str,
    asset_class: str | None = None,
    *,
    session: str | None = None,
    report_path: Path | None = None,
    ignore_gate_check: bool = False,
) -> bool:
    """True if this setup@tf may be taken live for this asset class (now).

    With HUNT_REQUIRE_LAB_PLUS_EV the gate is strict: a lab report that lists
    no +EV combo means *nothing* trades. (It used to fall back to "allow the
    whole hunt book" when the list was empty — i.e. the worse the tape, the
    more it traded.) With HUNT_REQUIRE_GATE_CHECK nothing trades either until
    the report's gate check has passed (see ``gate_status``); a missing report
    is closed too. ``ignore_gate_check`` asks only "is this a candidate row"
    — used by the flip exit of a trade that is already open.
    """
    from forex.config import HUNT_REQUIRE_LAB_PLUS_EV

    if setup_id not in HUNT_SETUP_IDS or tf not in HUNT_TF_RULES:
        return False
    if not HUNT_REQUIRE_LAB_PLUS_EV:
        return True
    if not ignore_gate_check and not gate_status(report_path=report_path)["open"]:
        return False
    if last_report(report_path=report_path) is None:
        return True  # no lab yet and no gate check required — configured book
    return (
        lab_row_for(
            setup_id,
            tf,
            asset_class,
            session=session,
            report_path=report_path,
            ignore_gate_check=ignore_gate_check,
        )
        is not None
    )
