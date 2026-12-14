# AI-Generated Code - 2026-12-02 - Claude Fable 5.2
"""
Does the lab's simulated ticket match what Olymp really settled?

Takes real DEMO tickets from ft_auto_trade.jsonl (open quote, close quote,
win/loss), pulls 1-second history around each one, and checks:

  1. the real open/close quotes exist in the history feed (same price source)
  2. replaying the ticket on history gives the same win/loss
  3. the lab's bar model (enter at the minute's open, settle at its close)
     gives the same win/loss for tickets placed in the first seconds of a minute

  .venv/bin/python ft_sim_fidelity.py --max 80

Read-only. Places no trades.
"""

from __future__ import annotations

import argparse
import asyncio
import calendar
import json
import time
from pathlib import Path

from ft_data_backfill import _connect, _fetch_page, pick_token

ROOT = Path(__file__).resolve().parent
JOURNAL = ROOT / "ft_auto_trade.jsonl"


def load_tickets(limit: int) -> list[dict]:
    placed: dict[str, dict] = {}
    out: list[dict] = []
    for line in JOURNAL.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        tid = str(e.get("trade_id") or "")
        if e.get("event") == "place_ok" and tid:
            placed[tid] = e
        elif e.get("event") == "result" and tid in placed:
            p = placed[tid]
            if e.get("curs_open") is None or e.get("curs_close") is None:
                continue
            out.append(
                {
                    "id": tid,
                    "pair": p["pair"],
                    "dir": 1 if str(p.get("action", "")).upper() == "UP" else -1,
                    "placed": calendar.timegm(time.strptime(p["ts_utc"], "%Y-%m-%d %H:%M:%S")),
                    "open": float(e["curs_open"]),
                    "close": float(e["curs_close"]),
                    "win": e.get("result") == "win",
                    "duration": int(p.get("duration_s") or 60),
                }
            )
    return out[-limit:]


async def check(tickets: list[dict]) -> dict:
    ws = await _connect(pick_token())
    stats = {"tickets": 0, "no_history": 0, "open_found": 0, "close_found": 0, "replay_same": 0,
             "bar_model_n": 0, "bar_model_same": 0, "open_lag_s": []}
    try:
        for t in tickets:
            rows = await _fetch_page(ws, t["pair"], 1, t["placed"] + t["duration"] + 20, wait_s=5.0)
            if not rows:
                stats["no_history"] += 1
                continue
            bars = dict(rows)  # ts → (o, h, l, c)
            stats["tickets"] += 1
            tol = 1e-9 + abs(t["open"]) * 1e-7
            hit = None
            for lag in range(-8, 4):  # the ticket opens shortly before we log it
                b = bars.get(t["placed"] + lag)
                if b and b[2] - tol <= t["open"] <= b[1] + tol:
                    hit = lag if hit is None or abs(lag) < abs(hit) else hit
            if hit is None:
                continue
            stats["open_found"] += 1
            stats["open_lag_s"].append(hit)
            end = bars.get(t["placed"] + hit + t["duration"])
            near = [bars.get(t["placed"] + hit + t["duration"] + k) for k in (-1, 0, 1)]
            if any(b and b[2] - tol <= t["close"] <= b[1] + tol for b in near):
                stats["close_found"] += 1
            if end:
                replay_win = (end[3] - t["open"]) * t["dir"] > 0
                stats["replay_same"] += int(replay_win == t["win"])
            # Lab bar model: ticket placed in the first 3s of a minute.
            sec = (t["placed"] + hit) % 60
            if sec <= 3 and t["duration"] == 60:
                m0 = (t["placed"] + hit) - sec
                first, last = bars.get(m0), bars.get(m0 + 59)
                if first and last:
                    stats["bar_model_n"] += 1
                    stats["bar_model_same"] += int(((last[3] - first[0]) * t["dir"] > 0) == t["win"])
            await asyncio.sleep(0.03)
    finally:
        await ws.close()
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=80)
    args = ap.parse_args()
    tickets = load_tickets(args.max)
    s = asyncio.run(check(tickets))
    lags = sorted(s.pop("open_lag_s"))
    n = max(s["tickets"], 1)
    print(f"real tickets checked: {s['tickets']} (no 1s history for {s['no_history']})")
    print(f"open quote found in history feed : {s['open_found']}/{n}")
    print(f"close quote found in history feed: {s['close_found']}/{max(s['open_found'], 1)}")
    print(f"replay gives the real win/loss   : {s['replay_same']}/{max(s['open_found'], 1)}")
    print(f"lab bar model gives real win/loss: {s['bar_model_same']}/{max(s['bar_model_n'], 1)} "
          f"(tickets placed in first 3s of a minute)")
    if lags:
        print(f"ticket opens {-lags[len(lags) // 2]}s before our log line (median); range {-lags[-1]}..{-lags[0]}s")
    (ROOT / "ft_sim_fidelity.json").write_text(json.dumps({**s, "open_lag_median_s": lags[len(lags) // 2] if lags else None}, indent=1))


if __name__ == "__main__":
    main()
