# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
What still helps after the direction cap and the daily stop failed.

Compared with the live book (rules, 30-minute crash guard, 10 open tickets):

  one bet per coin per direction on the same minute
  also skip a bet when the coin is already 2% or 3% from today's open
  also skip a bet when the last 2 hours have already moved 2%

  nice -n 15 .venv/bin/python -u ft_sandbox_whathelps.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_risk as risk
import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_whathelps.json"


def say(msg: str = "") -> None:
    print(msg, flush=True)


def day_base(G) -> np.ndarray:
    day = G["day"]
    change = np.r_[True, day[1:] != day[:-1]]
    first = np.flatnonzero(change)
    slot = np.zeros(int(day.max()) + 1, np.int32)
    slot[day[first]] = first
    return slot[day]


def keep_move(events, G, minutes: int, thr: float) -> list:
    c = G["c"]
    out = []
    for e in events:
        i, _k, j, sgn, _h, _p = e
        if i < minutes:
            out.append(e)
            continue
        r = c[i, j] / c[i - minutes, j] - 1.0
        if sgn > 0 and r <= -thr:
            continue
        if sgn < 0 and r >= thr:
            continue
        out.append(e)
    return out


def keep_day(events, G, base_i: np.ndarray, thr: float) -> list:
    c = G["c"]
    out = []
    for e in events:
        i, _k, j, sgn, _h, _p = e
        r = c[i, j] / c[base_i[i], j] - 1.0
        if sgn > 0 and r <= -thr:
            continue
        if sgn < 0 and r >= thr:
            continue
        out.append(e)
    return out


def line(name: str, st: dict, base: dict) -> str:
    dw = base["wins"] - st["wins"]
    dl = base["losses"] - st["losses"]
    return (
        f"{name:<42} {st['wr']}% / {st['n']:<7} ${st['dollars']:+.0f}"
        f"  losing days ${st['loss_days']:.0f}  worst ${st['worst_day']:.0f}"
        f"  cut {dl} losses, {dw} wins"
    )


def main() -> None:
    G = rv.load()
    say("building the live book…")
    events = risk.build(G)
    day, ts = G["day"], G["ts"]
    base_i = day_base(G)
    books = {
        "live now": events,
        "one bet per coin and direction each minute": events,
        "also skip a 2% move from today's open": keep_day(events, G, base_i, 0.02),
        "also skip a 3% move from today's open": keep_day(events, G, base_i, 0.03),
        "also skip a 2% move over the last 2 hours": keep_move(events, G, 120, 0.02),
    }
    say("\nFull Olymp feed since 21 Aug 2025")
    base = None
    full = {}
    for name, ev in books.items():
        st = risk.run(ev, day, ts, None, None, dedup_bar=("one bet" in name))
        full[name] = st
        if base is None:
            base = st
        say("  " + line(name, st, base))
    say("\nLater window, from 16 May 2026")
    later = {}
    base_l = None
    for name, ev in books.items():
        sub = [e for e in ev if int(ts[e[0]]) >= risk.SPLIT]
        st = risk.run(sub, day, ts, None, None, dedup_bar=("one bet" in name))
        later[name] = st
        if base_l is None:
            base_l = st
        say("  " + line(name, st, base_l))
    # Would today's USD session have been stopped by the day-open rule?
    rows = [json.loads(l) for l in open(ROOT / "ft_rule_runner_crypto.jsonl") if l.strip()]
    start = max(i for i, r in enumerate(rows) if r.get("event") == "start" and r.get("ts_utc") == "2026-12-05 08:30:43")
    stop = next(i for i, r in enumerate(rows) if i > start and r.get("event") == "stop")
    sess = rows[start:stop]
    sigs = {e["jid"]: e for e in sess if e.get("event") == "signal" and e.get("placed")}
    first = {}
    blocked = kept_w = kept_l = 0
    for e in sess:
        if e.get("event") != "result":
            continue
        s = sigs.get(e.get("jid"))
        if not s:
            continue
        pair = s.get("pair")
        o = float(e["curs_open"])
        first.setdefault(pair, o)
        down = o / first[pair] - 1.0
        up = s.get("action") == "UP"
        win = e.get("result") == "win"
        if up and down <= -0.02:
            blocked += 1
        elif win:
            kept_w += 1
        else:
            kept_l += 1
    say(f"\nToday's USD session, using each coin's first fill as the day's start:")
    say(f"  a 2% drop from that start would have blocked {blocked} later tickets")
    say(f"  tickets still taken: {kept_w} wins, {kept_l} losses")
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "full": full, "later": later,
        "today_blocked_by_2pct_from_first_fill": blocked,
        "today_kept_wins": kept_w, "today_kept_losses": kept_l,
    }, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
