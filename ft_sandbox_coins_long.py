# AI-Generated Code - 2026-12-10 - Claude Fable 5.2
"""
The Bitcoin list on years it has never seen. Sandbox only: reads bars from
.ot_lab_data/60s_crypto_long/ and the frozen models, reads the live rule file
without changing it, places no order.

Fixed before the result was read
  Lists    Bitcoin: the 12 rules in ft_sandbox_rules_crypto_eth_btc.json, exactly
           as picked on 18 Jun 2024 – early Jan 2026. Nothing is re-picked here.
           ETH: the live list beside it, as a yardstick. It was picked on
           18 Jun 2024 – 16 May 2026, so these years are new to it as well.
  Days     1 Jan 2020 – 16 Jun 2024. No script has read them.
  Signals  the live runner's own signal code (ft_rule_runner.rule_signals), run
           over 32-day windows with 4 days of warm-up, as the runner does with 3.
  Book     the live limits: 3 agreeing, 2 open per coin and direction, crash
           guard, 10 open.
  Check    the same code must first reproduce the 235-day test numbers in
           ft_sandbox_coins.json, ticket for ticket. If not, nothing counts.
  Pass     Bitcoin on the older years: win rate 57.5% or more, low end of the
           day-clustered range above 55.56%, and at most one of the five
           periods (2020, 2021, 2022, 2023, 2024 to 16 Jun) under 55.56%.

  nice -n 15 .venv/bin/python -u ft_sandbox_coins_long.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import pickle
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_rule_runner as rr
import ft_sandbox_book as sbk
import ft_sandbox_rescan as rs
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
BARS = ROOT / ".ot_lab_data" / os.environ.get("COINS_LONG_BARS", "60s_crypto_long")  # the env override is for a dry run
CANDIDATE = ROOT / "ft_sandbox_rules_crypto_eth_btc.json"
TESTED = ROOT / "ft_sandbox_coins.json"
OUT = ROOT / "ft_sandbox_coins_long.json"
PAIRS = ("Bitcoin", "ETHUSD", "LTCUSD")
LIMITS = {"min_agree": 3, "max_stack": 2}
WARM_DAYS, STEP_DAYS = 4, 28
BE_PCT = 55.56
say = rs.say
_W: dict = {}


def utc(y: int, m: int = 1, d: int = 1) -> int:
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


SEEN_FROM = utc(2024, 6, 17)  # first day of the store every earlier script used


def _window(k: int):
    """Signals of one window from the runner's code. Returns, per rule and coin, where it fired and which way."""
    warnings.filterwarnings("ignore")
    lo_ts, pay_ts, hi_ts = _W["spans"][k]
    raw = {}
    for p in PAIRS:
        z = _W["raw"][p]
        a, b = np.searchsorted(z["ts"], lo_ts), np.searchsorted(z["ts"], hi_ts)
        raw[p] = {q: z[q][a:b] for q in ("ts", "o", "h", "l", "c")}
    ts, sigs, ready = rr.rule_signals(raw, _W["rules"], _W["frozen"], 60)
    keep = ts >= pay_ts
    out = {}
    for (rid, pair), s in sigs.items():
        s = np.where(ready[pair] & keep, s, 0)
        at = np.flatnonzero(s)
        out[(rid, pair)] = (ts[at], s[at].astype(np.int8))
    return k, out


def build() -> dict:
    """Bars, grid and the signals of the 23 rules over the whole long history (the runner's own signal code)."""
    warnings.filterwarnings("ignore")
    t_start = time.time()
    cand_ids = [r["id"] for r in json.loads(CANDIDATE.read_text(encoding="utf-8"))["rules"]]
    live_ids = rs.ids_of(rs.LIVE_RULES)
    btc_ids = [x for x in cand_ids if x.endswith("|Bitcoin")]
    raw = {}
    for p in PAIRS:
        z = np.load(BARS / f"{p}.npz")
        raw[p] = {q: z[q] for q in ("ts", "o", "h", "l", "c")}
        raw[p]["ts"] = raw[p]["ts"].astype(np.int64)
    first = max(int(raw[p]["ts"][0]) for p in PAIRS)
    last = min(int(raw[p]["ts"][-1]) for p in PAIRS)
    say(f"bars {sbk.stamp(first)} → {sbk.stamp(last)} UTC · " + " · ".join(f"{p} {len(raw[p]['ts']):,}" for p in PAIRS))
    g = lab.grid_from_raw(raw, 60)
    G = {**g, "_lab": {}}
    t0, T = int(g["ts"][0]), len(g["ts"])
    D = int(g["day"].max()) + 1

    spans = []
    d = 0
    while d < D:
        lo = t0 + max(d - WARM_DAYS, 0) * 86400
        spans.append((lo, t0 + d * 86400, t0 + min(d + STEP_DAYS, D) * 86400))
        d += STEP_DAYS
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    _W.update({"raw": raw, "spans": spans, "rules": [{"id": x} for x in cand_ids], "frozen": frozen})
    say(f"signals from the runner's code · {len(spans)} windows · 2 workers…")
    sig: dict[int, dict[str, np.ndarray]] = {j: {} for j in range(3)}
    with mp.get_context("fork").Pool(2) as pool:
        for k, out in pool.imap_unordered(_window, range(len(spans))):
            for (rid, pair), (at_ts, sg) in out.items():
                j = PAIRS.index(pair)
                arr = sig[j].setdefault(rid, np.zeros(T, np.int8))
                arr[(at_ts - t0) // 60] = sg
    say(f"signals done · {time.time() - t_start:.0f}s")
    return {"G": G, "sig": sig, "cand_ids": cand_ids, "live_ids": live_ids, "btc_ids": btc_ids,
            "first": first, "last": last, "t0": t0, "t_start": t_start}


def main() -> None:
    warnings.filterwarnings("ignore")
    B = build()
    G, sig, cand_ids, live_ids, btc_ids = B["G"], B["sig"], B["cand_ids"], B["live_ids"], B["btc_ids"]
    first, last, t0, t_start = B["first"], B["last"], B["t0"], B["t_start"]
    lists = {"Bitcoin (new list)": btc_ids, "ETH (live list)": live_ids, "ETH + Bitcoin": cand_ids}
    ev = rs.events_for(G, sig, lists)
    books = {k: rs.book(ev[k], LIMITS) for k in lists}
    say(f"books done · {time.time() - t_start:.0f}s")

    def day_of(ts_: int) -> int:
        return int((ts_ - t0) // 86400)

    # ── check: the 235 test days, ticket counts and wins, against ft_sandbox_coins.json ──
    cache = sbk.load()
    blk = rs.blocks(cache)
    c0 = int(cache["ts"][0])
    tested = json.loads(TESTED.read_text(encoding="utf-8"))
    want = {
        "Bitcoin (new list)": tested["coins"]["Bitcoin"]["book"],
        "ETH (live list)": tested["eth_live_list"],
    }
    ok = True
    for name, rec in want.items():
        for label, key in (("B2", "B2"), ("late lab window", "C_val_hold")):
            lo, hi = (day_of(c0 + x * 86400) for x in blk[key])
            st = sbk.stats(books[name], lo, hi)
            same = (st.get("n"), st.get("wins")) == (rec[label]["n"], rec[label]["wins"])
            ok &= same
            say(f"check {name:<20} {label:<16} here {st.get('wins')}/{st.get('n')} · tested {rec[label]['wins']}/{rec[label]['n']}"
                f" · {'same' if same else 'DIFFERENT'}")
    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                 "bars_utc": [sbk.stamp(first), sbk.stamp(last)], "check_reproduces_test": bool(ok), "books": {}}
    if not ok:
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        raise SystemExit("This code does not reproduce the tested numbers. The older years are not read.")

    start = first + (WARM_DAYS + 1) * 86400
    periods = [(str(y), max(utc(y), start), utc(y + 1)) for y in range(datetime.fromtimestamp(start, timezone.utc).year, 2024)]
    periods.append(("2024 to 16 Jun", utc(2024), SEEN_FROM))
    older = ("ALL OLDER YEARS", start, SEEN_FROM)
    seen = ("17 Jun 2024 – 2 Dec 2026 (picked and tested here)", SEEN_FROM, utc(2026, 12, 3))
    for name in lists:
        say(f"\n{name}")
        rec = {}
        for label, lo, hi in periods + [older, seen]:
            st = sbk.stats(books[name], day_of(lo), day_of(hi))
            rec[label] = st
            say(sbk.line(label[:22], st))
        rec["down_20_within_30_days_pct_older_years"] = sbk.floor_risk(books[name], day_of(start), day_of(SEEN_FROM), rs.FLOOR_BUFFER)
        say(f"   $20 down at some point inside 30 days, older years: {rec['down_20_within_30_days_pct_older_years']}% of stretches")
        res["books"][name] = rec

    b = res["books"]["Bitcoin (new list)"]
    all_old = b["ALL OLDER YEARS"]
    under = [label for label, _lo, _hi in periods if not (b[label].get("n") and b[label]["wr"] > BE_PCT)]
    passed = bool(all_old.get("n") and all_old["wr"] >= 57.5 and all_old["wr_lo"] > BE_PCT and len(under) <= 1)
    say(f"\nBitcoin on the older years: {all_old.get('wr')}% [{all_old.get('wr_lo')}–{all_old.get('wr_hi')}] on {all_old.get('n')} tickets"
        f" · periods under {BE_PCT}%: {under or 'none'}")
    say(f"BITCOIN PASSED THE OLDER YEARS: {passed}")
    res["bitcoin_passed_older_years"] = passed
    res["bitcoin_periods_under_breakeven"] = under
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
