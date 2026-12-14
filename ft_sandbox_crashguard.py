# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Sandbox: do not buy a coin that has already fallen hard, and do not sell one
that has already risen hard. Precision over the number of trades.

The threshold is chosen only on 21 Aug 2025 – 16 May 2026. It is kept only
when the later window (16 May 2026 onward) also has a higher win rate and
smaller losing days than the live book. Fewer trades are allowed.

  nice -n 15 .venv/bin/python -u ft_sandbox_crashguard.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_crashguard.json"
PAY = 0.8
CHOOSE = (
    int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp()),
    int(datetime(2026, 5, 16, tzinfo=timezone.utc).timestamp()),
)
CONFIRM_START = CHOOSE[1]
# Tried as a set. Nothing here is picked because of today's crash alone.
CANDIDATES = (
    (30, 0.015),
    (60, 0.015),
    (60, 0.020),
    (60, 0.025),
    (120, 0.020),
    (120, 0.030),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def block_of(close: np.ndarray, minutes: int, thr: float) -> np.ndarray:
    """+1 means block UP, -1 means block DOWN."""
    r = np.zeros_like(close)
    r[minutes:] = close[minutes:] / close[:-minutes] - 1.0
    out = np.zeros(close.shape, np.int8)
    out[r <= -thr] = 1
    out[r >= thr] = -1
    return out


def masked(sigs: dict, block: np.ndarray) -> dict:
    out = {}
    for j, s in sigs.items():
        b = block[:, j]
        s2 = s.copy()
        s2[(s2 > 0) & (b > 0)] = 0
        s2[(s2 < 0) & (b < 0)] = 0
        out[j] = s2
    return out


def collect(G, rules, lo: int, hi: int, block: np.ndarray | None):
    ts, day = G["ts"], G["day"]
    n_days = int(day.max()) + 2
    pnl = np.zeros(n_days)
    wins = n = 0
    for _rid, sigs, hold in rules:
        use = sigs if block is None else masked(sigs, block)
        for j, s in use.items():
            idx, win = rv.tickets(G, s, j, hold)
            m = (ts[idx] >= lo) & (ts[idx] < hi)
            idx, win = idx[m], win[m]
            if len(idx) == 0:
                continue
            pnl += np.bincount(day[idx], weights=np.where(win, PAY, -1.0), minlength=n_days)
            wins += int(win.sum())
            n += int(len(idx))
    loss_days = float(pnl[pnl < 0].sum())
    worst = float(pnl.min()) if n else 0.0
    return {
        "n": n,
        "wins": wins,
        "wr": None if n == 0 else round(100 * wins / n, 2),
        "dollars": round(float(pnl.sum()), 2),
        "loss_days": round(loss_days, 2),
        "worst_day": round(worst, 2),
    }


def main() -> None:
    G = rv.load()
    rules = []
    for rule in G["meta"]["rules"]:
        sigs, hold = rv.rule_signal(G, rule["id"])
        rules.append((rule["id"], sigs, hold))
    end = int(G["ts"][-1]) + 60
    windows = {"choose": CHOOSE, "confirm": (CONFIRM_START, end)}
    plain = {name: collect(G, rules, lo, hi, None) for name, (lo, hi) in windows.items()}
    say("Live book, no guard")
    for name, st in plain.items():
        say(f"  {name:<8} {st['wr']}% / {st['n']}  ${st['dollars']:+.0f}  losing days ${st['loss_days']:.0f}  worst day ${st['worst_day']:.0f}")

    rows = []
    say("\nGuard: skip UP after a fall of this size, skip DOWN after a rise of this size")
    for minutes, thr in CANDIDATES:
        block = block_of(G["c"], minutes, thr)
        rec = {"minutes": minutes, "threshold_pct": round(100 * thr, 2), "windows": {}}
        ok = True
        line = f"  {minutes:>3}m / {100 * thr:4.1f}%"
        for name, (lo, hi) in windows.items():
            st = collect(G, rules, lo, hi, block)
            rec["windows"][name] = st
            base = plain[name]
            better_wr = st["wr"] is not None and st["wr"] >= base["wr"]
            smaller_losses = st["loss_days"] > base["loss_days"]  # less negative
            if not (better_wr and smaller_losses and st["n"] >= 3000):
                ok = False
            line += (
                f"   {name} {st['wr']}%/{st['n']} ${st['dollars']:+.0f}"
                f" losses ${st['loss_days']:.0f} (book ${base['loss_days']:.0f})"
            )
        rec["kept"] = ok
        rows.append(rec)
        say(line + ("   KEEP" if ok else ""))

    kept = [r for r in rows if r["kept"]]
    # Among guards that survived the later window, take the one that cut the
    # most losing-day dollars on the earlier window. The later window is not used to rank them.
    pick = None
    if kept:
        pick = max(kept, key=lambda r: r["windows"]["choose"]["loss_days"] - plain["choose"]["loss_days"])
    say("\nChosen: " + (
        f"{pick['minutes']}m / {pick['threshold_pct']}%" if pick else "none. The live book stays as it is."
    ))
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "Keep a guard only when both windows have a win rate at least as high and smaller losing days. Rank the survivors on the earlier window only.",
        "plain": plain,
        "candidates": rows,
        "chosen": pick,
    }, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
