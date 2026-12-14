# AI-Generated Code - 2026-12-13 - Claude Fable 5.2
"""
Do the loss patterns of the first live week hold on the long history? Sandbox
only: reads bars from .ot_lab_data/60s_crypto_long/ and the frozen models,
places no order, edits no live file.

The live week (136 crypto tickets) suggested three things: Bitcoin loses when
it fades a very small move, late-night hours are weaker, and tickets come in
pairs. A week cannot tell a pattern from luck, so each idea is put to the
live book (11 ETH rules, 12 Bitcoin rules, 3 agreeing, 2 open, crash guard)
on seven years of bars.

Windows, fixed before the tables were read
  explore  1 Jan 2020 – 31 Dec 2022   tables, and the choice among settings
  confirm  1 Jan 2023 – 2 Dec 2026    read for every setting, used only to confirm
A change counts only if it earns more dollars a day than the live book on
BOTH windows and does not lower the win rate on either.

A skipped signal here is a guard, like the crash guard: it does not lock its rule.

  nice -n 15 .venv/bin/python -u ft_sandbox_crypto_guards.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_book as sbk
import ft_sandbox_coins_long as CL
import ft_sandbox_rescan as rs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_crypto_guards.json"
LIMITS = {"min_agree": 3, "max_stack": 2}
COINS = {0: "Bitcoin", 1: "ETHUSD"}
say = rs.say


def main() -> None:
    warnings.filterwarnings("ignore")
    B = CL.build()
    G, t0 = B["G"], B["t0"]
    ev = rs.events_for(G, B["sig"], {"both": B["cand_ids"]})["both"]
    c = G["c"]
    bar, coin, sgn = ev.bar.to_numpy(), ev.coin.to_numpy(), ev.sgn.to_numpy()
    ev["fade30"] = -(c[bar, coin] / c[bar - 30, coin] - 1.0) * sgn  # the 30-minute move the ticket bets against (+)
    ev["ist_hour"] = ((ev.ts.to_numpy() + 19800) % 86400) // 3600
    ev["weekend"] = (((ev.ts.to_numpy() // 86400) + 3) % 7) >= 5
    day_of = lambda ts_: int((ts_ - t0) // 86400)  # noqa: E731
    W = {"explore": (day_of(CL.utc(2020, 1, 8)), day_of(CL.utc(2023))),
         "confirm": (day_of(CL.utc(2023)), day_of(CL.utc(2026, 12, 3)))}

    def run(crash_extra=None):
        e = ev
        if crash_extra is not None:
            e = ev.copy()
            e["crash"] = ev.crash.to_numpy() | crash_extra
        return rs.book(e, LIMITS)

    def summary(t):
        out = {}
        for w, (lo, hi) in W.items():
            st = sbk.stats(t, lo, hi)
            out[w] = {k: st.get(k) for k in ("n", "wr", "wr_lo", "wr_hi", "tickets_per_day", "per_day", "max_drawdown", "worst_day")}
            for j, name in COINS.items():
                sc = sbk.stats(t[t.coin == j], lo, hi)
                out[w][name] = {k: sc.get(k) for k in ("n", "wr", "per_day")}
        return out

    def show(label, s):
        e, cf = s["explore"], s["confirm"]
        say(f"  {label:<46} explore {e['wr']:.2f}% {e['tickets_per_day']:>5.1f}/day ${e['per_day']:+.2f}/day dd ${e['max_drawdown']:.0f}"
            f"  | confirm {cf['wr']:.2f}% {cf['tickets_per_day']:>5.1f}/day ${cf['per_day']:+.2f}/day dd ${cf['max_drawdown']:.0f}"
            f"  | BTC {e['Bitcoin']['wr']:.1f}/{cf['Bitcoin']['wr']:.1f}%  ETH {e['ETHUSD']['wr']:.1f}/{cf['ETHUSD']['wr']:.1f}%")

    base = run()
    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "tables_explore": {}, "settings": {}}
    base_s = summary(base)
    say("LIVE BOOK")
    show("as it runs", base_s)
    res["settings"]["live book"] = base_s

    # ── tables on the explore window only ────────────────────────────────
    lo, hi = W["explore"]
    tx = base[(base.day >= lo) & (base.day < hi) & (base.pnl != 0)]

    def cells(t, masks):
        return [{"cell": k, "n": int(m.sum()), "wr": round(100 * float((t.pnl[m] > 0).mean()), 2) if m.any() else None}
                for k, m in masks]

    say("\nEXPLORE WINDOW, the live book's own tickets")
    for j, name in COINS.items():
        t = tx[tx.coin == j]
        f = t.fade30.to_numpy()
        tabs = {
            "30-minute move it bets against": cells(t, [
                ("with the move", f < 0), ("0–0.2%", (f >= 0) & (f < 0.002)), ("0.2–0.4%", (f >= 0.002) & (f < 0.004)),
                ("0.4–0.6%", (f >= 0.004) & (f < 0.006)), ("0.6–1.0%", (f >= 0.006) & (f < 0.010)), ("1.0–1.5%", f >= 0.010)]),
            "time of day (IST)": cells(t, [(f"{a:02d}–{b:02d}", (t.ist_hour >= a) & (t.ist_hour < b)) for a, b in ((0, 6), (6, 12), (12, 18), (18, 24))]),
            "rules agreeing": cells(t, [("3", t.n_same == 3), ("4", t.n_same == 4), ("5", t.n_same == 5), ("6+", t.n_same >= 6)]),
            "weekend": cells(t, [("weekday", ~t.weekend), ("weekend", t.weekend)]),
            "expiry": cells(t, [(f"{h}m", t.hold == h) for h in (5, 10, 15)]),
        }
        res["tables_explore"][name] = tabs
        say(f"  {name}")
        for title, cs in tabs.items():
            say(f"    {title:<32} " + "  ".join(f"{x['cell']} {x['wr']}%/{x['n']}" for x in cs if x["n"]))

    # ── settings, every one on both windows ──────────────────────────────
    fade, is_btc = ev.fade30.to_numpy(), (ev.coin.to_numpy() == 0)
    hour = ev.ist_hour.to_numpy()
    grid = []
    for x in (0.002, 0.003, 0.004, 0.005):
        grid.append((f"Bitcoin: skip fades of moves under {100 * x:.1f}%", is_btc & (fade < x)))
    for x in (0.002, 0.003, 0.004):
        grid.append((f"both coins: skip fades of moves under {100 * x:.1f}%", fade < x))
    for x in (0.0075, 0.010):
        grid.append((f"Bitcoin: crash guard at {100 * x:.2f}% (ETH stays 1.5%)", is_btc & (fade >= x)))
    for a, b in ((0, 6), (6, 12), (12, 18), (18, 24)):
        grid.append((f"no tickets {a:02d}–{b:02d} IST", (hour >= a) & (hour < b)))
    grid.append(("Bitcoin: weekdays only", is_btc & ev.weekend.to_numpy()))
    say("\nSETTINGS (explore | confirm | win rate per coin explore/confirm)")
    better = []
    for label, extra in grid:
        s = summary(run(extra))
        res["settings"][label] = s
        ok = all(s[w]["per_day"] > base_s[w]["per_day"] and s[w]["wr"] >= base_s[w]["wr"] for w in W)
        show(label + ("  ✔" if ok else ""), s)
        if ok:
            better.append(label)
    say(f"\nbetter than the live book on both windows (more dollars a day, win rate not lower): {better or 'none'}")
    res["better_on_both_windows"] = better
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - B['t_start']:.0f}s")


if __name__ == "__main__":
    main()
