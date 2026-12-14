# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Book-level limits on top of the live rules and the 30-minute crash guard.

  1. No more than 3 tickets open in the same direction.
  2. No new tickets once the day is down $8.

Olymp's own feed, 21 Aug 2025 onward. The USD runner is not touched.

  nice -n 15 .venv/bin/python -u ft_sandbox_risk.py
"""

from __future__ import annotations

import heapq
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_risk.json"
PAY = 0.8
START = int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp())
SPLIT = int(datetime(2026, 5, 16, tzinfo=timezone.utc).timestamp())


def say(msg: str = "") -> None:
    print(msg, flush=True)


def crash_mask(close: np.ndarray) -> np.ndarray:
    r = np.zeros_like(close)
    r[30:] = close[30:] / close[:-30] - 1.0
    out = np.zeros(close.shape, np.int8)
    out[r <= -0.015] = 1
    out[r >= 0.015] = -1
    return out


def build(G) -> list[tuple]:
    """(bar, rule order, asset, direction, hold, pnl) for every tradable signal after the crash guard."""
    block = crash_mask(G["c"])
    rows = []
    for k, rule in enumerate(G["meta"]["rules"]):
        sigs, hold = rv.rule_signal(G, rule["id"])
        for j, s in sigs.items():
            ok, diff = rv.labels(G, j, hold)
            s = s.copy()
            b = block[:, j]
            s[(s > 0) & (b > 0)] = 0
            s[(s < 0) & (b < 0)] = 0
            idx = np.flatnonzero((s != 0) & ok & (G["ts"] >= START))
            for i in idx:
                move = diff[i] * int(s[i])
                pnl = PAY if move > 0 else (-1.0 if move < 0 else 0.0)
                rows.append((int(i), k, j, int(s[i]), hold, pnl))
    rows.sort()
    return rows


def run(events, day, ts, direction_cap: int | None, day_stop: float | None, dedup_bar: bool = False) -> dict:
    nxt = {}
    heap = []  # settle bar, seq, direction, pnl
    seq = 0
    realized = []
    skipped = {"direction": 0, "day": 0, "full": 0, "dup": 0}
    seen_bar = None
    taken_bar = set()
    stopped_days = set()
    day_pnl = 0.0
    cur = None
    stopped = False

    def roll(di: int) -> None:
        nonlocal cur, day_pnl, stopped
        if di != cur:
            cur, day_pnl, stopped = di, 0.0, False

    for i, k, j, sgn, hold, pnl in events:
        while heap and heap[0][0] <= i:
            sbar, _seq, _sgn, p = heapq.heappop(heap)
            roll(int(day[min(sbar, len(day) - 1)]))
            day_pnl += p
            if day_stop is not None and day_pnl <= -day_stop:
                stopped = True
                stopped_days.add(cur)
        roll(int(day[i]))
        if nxt.get((k, j), 0) > i:
            continue
        if dedup_bar:
            if i != seen_bar:
                seen_bar, taken_bar = i, set()
            if (j, sgn) in taken_bar:
                skipped["dup"] += 1
                continue
        if stopped:
            skipped["day"] += 1
            continue
        if direction_cap is not None and sum(item[2] == sgn for item in heap) >= direction_cap:
            skipped["direction"] += 1
            continue
        if len(heap) >= 10:
            nxt[(k, j)] = i + hold
            skipped["full"] += 1
            continue
        nxt[(k, j)] = i + hold
        if dedup_bar:
            taken_bar.add((j, sgn))
        heapq.heappush(heap, (i + hold, seq, sgn, pnl))
        seq += 1
        realized.append((int(ts[i]), pnl))
    pnls = np.array([p for _t, p in realized]) if realized else np.array([])
    n = len(pnls)
    wins = int((pnls > 0).sum()) if n else 0
    losses = int((pnls < 0).sum()) if n else 0
    by_day = {}
    for t, p in realized:
        d = int(datetime.fromtimestamp(t, timezone.utc).strftime("%Y%m%d"))
        by_day[d] = by_day.get(d, 0.0) + p
    vals = np.array(list(by_day.values())) if by_day else np.array([0.0])
    return {
        "n": n, "wins": wins, "losses": losses,
        "wr": None if n == 0 else round(100 * wins / n, 2),
        "dollars": round(float(pnls.sum()) if n else 0.0, 2),
        "loss_days": round(float(vals[vals < 0].sum()), 2),
        "worst_day": round(float(vals.min()), 2),
        "days_stopped": len(stopped_days),
        "skipped": skipped,
    }


def main() -> None:
    G = rv.load()
    say("building signals…")
    events = build(G)
    say(f"{len(events):,} candidate signals after the crash guard")
    ts, day = G["ts"], G["day"]
    setups = (
        ("live now", None, None),
        ("3 open in one direction", 3, None),
        ("stop after -$8 on the day", None, 8.0),
        ("both", 3, 8.0),
    )
    full = {}
    for name, cap, stop in setups:
        st = run(events, day, ts, cap, stop)
        full[name] = st
        sk = st["skipped"]
        say(
            f"{name:<28} {st['wr']}% / {st['n']:<7} {st['wins']}W {st['losses']}L"
            f"  ${st['dollars']:+.0f}  losing days ${st['loss_days']:.0f}  worst ${st['worst_day']:.0f}"
            f"  skipped dir {sk['direction']} day {sk['day']} full {sk['full']}"
            + (f"  days halted {st['days_stopped']}" if stop else "")
        )
    # Earlier and later, same events split by the signal's timestamp.
    parts = {}
    for label, lo, hi in (("earlier", START, SPLIT), ("later", SPLIT, int(ts[-1]) + 60)):
        sub = [e for e in events if lo <= int(ts[e[0]]) < hi]
        parts[label] = {}
        say(f"\n{label}")
        for name, cap, stop in setups:
            st = run(sub, day, ts, cap, stop)
            parts[label][name] = st
            say(f"  {name:<28} {st['wr']}% / {st['n']:<7} ${st['dollars']:+.0f}  losing days ${st['loss_days']:.0f}  worst ${st['worst_day']:.0f}")
    OUT.write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                               "full": full, "parts": parts}, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
