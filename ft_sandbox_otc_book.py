# AI-Generated Code - 2026-12-09 - Grok 4.7
"""
Sandbox check of the live currency rules on the OTC feeds.

Does not read or write a live rule file and does not place an order.
The 28 OTC names are 7 feeds; crosses are products of the USD majors, so
the ranking that can change a conclusion is the 7 majors. A pair is kept
only when both halves of 3 Sep–2 Dec 2026 clear the payout that name
actually pays. The later half is not used to pick the top 3.

  nice -n 15 .venv/bin/python -u ft_sandbox_otc_book.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_fx_beat as beat
import ft_sandbox_fx_check as fx
import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_otc_book.json"
# Logged 6–9 Dec: these two paid 80% almost every open minute. The rest paid 85%.
PAYOUT = {"USDJPY": 80.0, "AUDUSD": 80.0}
BE = {80.0: 55.56, 85.0: 54.05}
MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD")


def pay_of(name: str) -> float:
    return PAYOUT.get(name.replace("_OTC", ""), 85.0)


def half_stats(day: np.ndarray, win: np.ndarray, mid: int, pay: float) -> dict:
    out = {}
    for label, mask in (("first", day <= mid), ("second", day > mid)):
        st = rv.rate(day[mask], win[mask]) if mask.any() else {"n": 0, "wr": None}
        if st.get("n"):
            p = st["wins"] / st["n"]
            st["ev_per_1"] = round(p * pay / 100 - (1 - p), 4)
            st["per_day"] = None
        st["be"] = BE[pay]
        st["clears"] = bool(st.get("lo") and st["lo"] > BE[pay] and st.get("n", 0) >= 300)
        out[label] = st
    return out


def pooled_tickets(g, j, signals):
    days, wins = [], []
    for s, hold in signals:
        idx, win = rv.tickets(g, s, j, hold)
        if len(idx):
            days.append(g["day"][idx])
            wins.append(win)
    if not days:
        return np.array([], np.int32), np.array([], bool)
    return np.concatenate(days), np.concatenate(wins)


def book_tickets(g, j, signals, agree, stack):
    return beat.book(g, j, signals, agree, stack, None)


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "otc")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({
        "D": int(g["day"].max()) + 1, "d1": 0, "d2": 0,
        "horizons": lab.HORIZONS_BY_SIZE[60],
        "xfeat": lab.cross_pair_features(g), "_lab": {},
    })
    pairs = list(g["pairs"])
    fx.say(f"{len(pairs)} OTC names · {len(g['ts'])} minutes")
    with mp.get_context("fork").Pool(2) as pool:
        got = list(pool.imap_unordered(beat._work, range(len(pairs))))
    by_pair = {pairs[j]: (fam, filters) for j, fam, filters in got}
    open_day = g["present"].any(1)
    days_u = np.unique(g["day"][open_day])
    mid = int(days_u[len(days_u) // 2])
    fx.say(f"days {len(days_u)} · first half through day-index {mid} · second half after it")

    rows = []
    signals_of = {}
    for name in pairs:
        fam, filters = by_pair[name]
        signals = [beat.prepare(fam, filters, spec) for spec in beat.PROD]
        signals_of[name] = signals
        d, w = pooled_tickets(g, pairs.index(name), signals)
        pay = pay_of(name)
        st = half_stats(d, w, mid, pay)
        short = name.replace("_OTC", "")
        st["name"] = short
        st["major"] = short in MAJORS
        st["payout"] = pay
        st["stays"] = bool(st["first"]["clears"] and st["second"]["clears"])
        rows.append(st)
        a, b = st["first"], st["second"]
        fx.say(
            f"  {'MAJOR' if st['major'] else 'cross'} {short:<8} {pay:.0f}%  "
            f"first {a.get('wr')}% [{a.get('lo')}–{a.get('hi')}] /{a.get('n')}  "
            f"second {b.get('wr')}% [{b.get('lo')}–{b.get('hi')}] /{b.get('n')}"
            f"{'  STAYS' if st['stays'] else ''}"
        )

    majors = [r for r in rows if r["major"]]
    ranked = sorted(majors, key=lambda r: (r["first"].get("wr") or 0), reverse=True)
    top3 = [r["name"] for r in ranked[:3]]
    fx.say("top 3 majors by the first half: " + ", ".join(top3))

    def book_on(names, agree, stack):
        parts_d, parts_w = [], []
        for name in names:
            full = name if name.endswith("_OTC") else f"{name}_OTC"
            j = pairs.index(full)
            d, w = book_tickets(g, j, signals_of[full], agree, stack)
            if len(d):
                parts_d.append(d)
                parts_w.append(w)
        if not parts_d:
            return {"n": 0}
        return half_stats(np.concatenate(parts_d), np.concatenate(parts_w), mid, 85.0)

    books = {
        "seven_majors_agree5_stack2": book_on(MAJORS, 5, 2),
        "eurgbp_eurusd_agree5_stack2": book_on(("EURGBP", "EURUSD"), 5, 2),
        "top3_majors_agree5_stack2": book_on(top3, 5, 2),
    }
    for agree in (1, 3, 5):
        books[f"seven_majors_agree{agree}"] = book_on(MAJORS, agree, 0)
    for key, st in books.items():
        a, b = st["first"], st["second"]
        fx.say(
            f"{key:<32} first {a.get('wr')}% [{a.get('lo')}–{a.get('hi')}] /{a.get('n')}  "
            f"second {b.get('wr')}% [{b.get('lo')}–{b.get('hi')}] /{b.get('n')}"
        )

    stayed = [r["name"] for r in rows if r["stays"]]
    result = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "window": "2026-09-03 to 2026-12-02, the store's last bar. Same calendar the 2 Dec lab already searched.",
        "note": "28 names, 7 independent feeds. USDJPY and AUDUSD paid 80% in the 6–9 Dec log; other OTC majors paid 85%. Breakeven 55.56% and 54.05%. A half clears only with a day-clustered lower bound above that and at least 300 tickets.",
        "days": int(len(days_u)),
        "top3_majors_by_first_half": top3,
        "stayed_both_halves": stayed,
        "pairs": rows,
        "books": books,
    }
    OUT.write_text(json.dumps(result, indent=1), encoding="utf-8")
    fx.say(f"stayed: {stayed or 'none'}")
    fx.say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
