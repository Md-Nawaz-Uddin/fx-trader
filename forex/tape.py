# AI-Generated Code - 2026-11-23 - Claude Fable 5.2
"""The lab tape: Olymp Trade's own closed 1m candles, months deep.

The live warm cache (``.ot_fx_cache``) is short and partly built by the runner
from sampled quotes. Measured 2026-11-23, about two of three of those bars
differ from the candle Olymp Trade publishes for the same minute, and the
cache covered 10–20% of the weeks it spanned. The lab reads this store
instead: official candles only, fetched by ``python -m forex.backfill``.

One ``.npz`` per pair (ts, Open, High, Low, Close, Volume). The runner never
loads it, so its size does not slow the live scan.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from forex.config import MIN_WARM_1M, TAPE_DIR

_COLS = ("Open", "High", "Low", "Close", "Volume")


def _path(ticker: str, tape_dir: Path | None = None) -> Path:
    return (tape_dir or TAPE_DIR) / f"{ticker}.npz"


def _meta_path(tape_dir: Path | None = None) -> Path:
    return (tape_dir or TAPE_DIR) / "_meta.json"


def read_arrays(ticker: str, *, tape_dir: Path | None = None) -> dict[str, np.ndarray] | None:
    path = _path(ticker, tape_dir)
    if not path.is_file():
        return None
    try:
        with np.load(path) as data:
            return {k: data[k] for k in ("ts", *_COLS)}
    except (OSError, ValueError, KeyError):
        return None


def arrays_to_df(arr: dict[str, np.ndarray]) -> pd.DataFrame:
    df = pd.DataFrame({c: arr[c] for c in _COLS})
    df.index = pd.to_datetime(arr["ts"], unit="s", utc=True)
    df.index.name = "Datetime"
    return df


def merge_rows(
    ticker: str,
    rows: list[dict],
    *,
    tape_dir: Path | None = None,
) -> tuple[int, int]:
    """Upsert official candles for one pair. Returns (bars stored, bars added).

    A row for a minute that is already stored replaces it: the newest answer
    from Olymp Trade is the candle of record.
    """
    tape_dir = tape_dir or TAPE_DIR
    tape_dir.mkdir(parents=True, exist_ok=True)
    merged: dict[int, tuple[float, float, float, float, float]] = {}
    old = read_arrays(ticker, tape_dir=tape_dir)
    if old is not None:
        for i, ts in enumerate(old["ts"]):
            merged[int(ts)] = tuple(float(old[c][i]) for c in _COLS)  # type: ignore[assignment]
    before = len(merged)
    for row in rows:
        ts = row.get("ts")
        if ts is None:
            continue
        try:
            merged[int(ts)] = (
                float(row["Open"]),
                float(row["High"]),
                float(row["Low"]),
                float(row["Close"]),
                float(row.get("Volume") or 0.0),
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not merged:
        return 0, 0
    keys = sorted(merged)
    vals = np.array([merged[k] for k in keys], dtype=np.float64)
    tmp = _path(ticker, tape_dir).with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ts=np.array(keys, dtype=np.int64),
        **{c: vals[:, i] for i, c in enumerate(_COLS)},
    )
    tmp.replace(_path(ticker, tape_dir))
    return len(keys), len(keys) - before


def span(ticker: str, *, tape_dir: Path | None = None) -> tuple[int, int, int] | None:
    """(oldest ts, newest ts, bars) stored for a pair."""
    arr = read_arrays(ticker, tape_dir=tape_dir)
    if arr is None or len(arr["ts"]) == 0:
        return None
    return int(arr["ts"][0]), int(arr["ts"][-1]), int(len(arr["ts"]))


def load_tape(
    *,
    tape_dir: Path | None = None,
    since_days: float | None = None,
    until_ts: float | None = None,
) -> dict[str, pd.DataFrame]:
    """Every stored pair as a 1m frame, the shape ``load_cache`` returns."""
    tape_dir = tape_dir or TAPE_DIR
    out: dict[str, pd.DataFrame] = {}
    if not tape_dir.is_dir():
        return out
    lo = None if since_days is None else time.time() - float(since_days) * 86400.0
    for path in sorted(tape_dir.glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        arr = read_arrays(path.stem, tape_dir=tape_dir)
        if arr is None:
            continue
        keep = np.ones(len(arr["ts"]), dtype=bool)
        if lo is not None:
            keep &= arr["ts"] >= lo
        if until_ts is not None:
            keep &= arr["ts"] <= until_ts
        if not keep.all():
            arr = {k: v[keep] for k, v in arr.items()}
        if len(arr["ts"]) >= MIN_WARM_1M + 2:
            out[path.stem] = arrays_to_df(arr)
    return out


def write_meta(info: dict, *, tape_dir: Path | None = None) -> None:
    tape_dir = tape_dir or TAPE_DIR
    tape_dir.mkdir(parents=True, exist_ok=True)
    _meta_path(tape_dir).write_text(json.dumps(info, indent=1), encoding="utf-8")


def read_meta(*, tape_dir: Path | None = None) -> dict:
    try:
        return json.loads(_meta_path(tape_dir).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def coverage(*, tape_dir: Path | None = None) -> dict:
    """Pairs, bars, pair-hours and the oldest / newest bar in the store."""
    tape_dir = tape_dir or TAPE_DIR
    pairs = 0
    bars = 0
    oldest: int | None = None
    newest: int | None = None
    if tape_dir.is_dir():
        for path in tape_dir.glob("*.npz"):
            if path.name.endswith(".tmp.npz"):
                continue
            got = span(path.stem, tape_dir=tape_dir)
            if got is None:
                continue
            pairs += 1
            bars += got[2]
            oldest = got[0] if oldest is None else min(oldest, got[0])
            newest = got[1] if newest is None else max(newest, got[1])
    return {
        "pairs": pairs,
        "bars": bars,
        "pair_hours": round(bars / 60.0, 1),
        "oldest_ts": oldest,
        "newest_ts": newest,
    }


def load_lab_histories() -> tuple[dict[str, pd.DataFrame], str]:
    """What the lab walks: the official tape when it exists, else the warm cache."""
    deep = load_tape()
    if deep:
        # An asset Olymp Trade no longer quotes still answers with its last
        # candles (CRM: 600 bars from March). Those are not part of the book.
        newest = max(df.index[-1] for df in deep.values())
        deep = {
            t: df for t, df in deep.items() if newest - df.index[-1] <= pd.Timedelta(days=14)
        }
        return deep, "official tape (forex/.ot_fx_tape)"
    from forex.cache import load_cache

    return load_cache(), "warm cache (forex/.ot_fx_cache) — run python -m forex.backfill"
