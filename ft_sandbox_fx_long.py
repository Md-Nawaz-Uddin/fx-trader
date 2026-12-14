# AI-Generated Code - 2026-12-09 - Claude Fable 5.2
"""
The currency book on the long history (.ot_lab_data/60s_spot_long/). Sandbox
only: reads stored bars, writes one JSON, places no order, edits no live file.

Library for the sandbox searches, and a report when run:

  A  the data by year: bars, days, session hours
  B  the live book (nine rules, 5 agree, stack 2, 4 open) by year. The years
     before 19 Jun 2024 were never read by any script, so this is the first
     clean test of production itself.
  C  the 9 Dec sandbox change (start 180 minutes after the open) by year, and
     its extra tickets alone.

Signals come from the lab's own functions on each pair's bars joined end to
end. From 250 unbroken minutes into a session they are identical to the live
runner's (ft_sandbox_fx_phase2 checked this ticket for ticket), so "start 250"
here is the live book. The run stops if it does not reproduce the recorded
production numbers on the days from 19 Jun 2024.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_long.py [PAIR ...]
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
LONG = ROOT / ".ot_lab_data" / "60s_spot_long"
OUT = ROOT / "ft_sandbox_fx_long.json"
PROD_PAIRS = ("EURUSD", "EURGBP")  # placing order of the live rule file
PROD_RULES = (
    ("z120_snap3.0", "all", 10),
    ("z120_snap3.0", "vol_hi", 5),
    ("z60_snap3.0", "vol_hi", 10),
    ("rsi14_ext20", "vol_hi", 10),
    ("rsi5_ext10", "vol_hi", 10),
    ("rsi5_ext10", "vol_hi", 5),
    ("rsi7_ext10", "adx_hi", 10),
    ("donch_break_240~inv", "vol_hi", 5),
    ("donch_break_240~inv", "vol_hi", 15),
)
HOLDS = (5, 10, 15)
LOOKBACK = lab.LOOKBACK
PAYOUT = 0.80
BE = 55.56


def utc(y: int, m: int = 1, d: int = 1) -> int:
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


SEEN_FROM = utc(2024, 6, 19)  # first day any earlier script read
# The earlier store began at 09:12 (EURUSD) and 09:40 (EURGBP) on 19 Jun 2024, so its first
# tradable minute was 13:50. The long store has that morning too; the build window starts
# where the earlier scripts could first trade, so the numbers are like for like.
BUILD_FROM = int(datetime(2024, 6, 19, 13, 50, tzinfo=timezone.utc).timestamp())
SEALED = utc(2026, 6, 22)
FREEZE = int(datetime(2026, 12, 8, 6, 2, tzinfo=timezone.utc).timestamp())
RECORDED = {"build": (1844, 1093), "later": (413, 249)}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def fdate(t: int) -> str:
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")


# ── one pair ─────────────────────────────────────────────────────────────
def live_session(ts: np.ndarray) -> np.ndarray:
    """
    True for bars inside the session the platform serves today: 01:00–13:00
    New York time on weekdays (05:00–17:00 UTC in summer, 06:00–18:00 in winter).
    The feed was 24 hours until May 2023 and 16 hours until March 2024; cutting
    those years to today's hours gives the bars the live runner would have had.
    """
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    d = ts // 86400
    days = np.unique(d)
    open_s = np.empty(len(days), np.int64)
    for k, x in enumerate(days.tolist()):
        off = datetime.fromtimestamp(x * 86400 + 43200, ny).utcoffset().total_seconds()
        open_s[k] = int(3600 - off)  # 01:00 New York, in seconds after UTC midnight
    sec = ts - d * 86400
    op = open_s[np.searchsorted(days, d)]
    return (sec >= op) & (sec < op + 12 * 3600) & (((d + 3) % 7) < 5)


def load_pair(name: str, keep: set[str] | None = None, holds=HOLDS, folder: Path = LONG,
              session_only: bool = True) -> dict:
    """
    Bars of one pair joined end to end, every lab signal and filter on them,
    and what a ticket on each bar would have done.
    keep: raw signal names to hold on to (None = the nine live rules' signals).
    """
    z = np.load(folder / f"{name}.npz")
    ts = z["ts"].astype(np.int64)
    o, h, l, c = (z[k].astype(np.float64) for k in "ohlc")
    raw_ts = ts
    if session_only:
        # From 19 Jun 2024 the stored bars are what the live feed gave, so they are kept as they are.
        inside = live_session(ts) | (ts >= SEEN_FROM)
        ts, o, h, l, c = ts[inside], o[inside], h[inside], l[inside], c[inside]
    n = len(ts)
    lab._G.clear()
    lab._G.update({
        "size": 60, "pairs": [name], "ts": ts,
        "o": o[:, None], "h": h[:, None], "l": l[:, None], "c": c[:, None],
        "present": np.ones((n, 1), bool), "day": np.zeros(n, np.int32), "d1": 0, "d2": 0, "block_s": 86400,
        # Cross-pair inputs: not used by any signal kept here.
        "xfeat": {"tri_dev": np.full((n, 1), np.nan), "str_1": np.zeros((n, 1)), "str_5": np.zeros((n, 1))},
    })
    ind = lab.pair_indicators(0)
    S_all = lab.pair_signals(0, ind)
    Fm = lab.pair_filters(ind)
    lab._G.clear()
    if keep is None:
        keep = {r.removesuffix("~inv") for r, _f, _h in PROD_RULES}
    elif keep == "*":  # every signal that needs only this pair's own bars and no fitted model
        keep = {k for k in S_all if not k.startswith(("ml_", "clock_", "tri_z", "cur_strength_"))}
    S = {k: S_all[k].astype(np.int8) for k in keep}
    F = {lab.FILTERS[i]: Fm[i] for i in range(len(lab.FILTERS))}
    del S_all, ind

    m = np.arange(n)
    step = np.diff(ts, prepend=ts[0] - 60)
    reset = step != 60
    since_open = m - np.maximum.accumulate(np.where(reset, m, 0))  # unbroken minutes behind this bar
    small_gap = (step > 60) & (step < 3 * 3600)  # a hole inside a session, not the night
    csg = np.concatenate([[0], np.cumsum(small_gap)])
    back_ok = (m >= LOOKBACK) & ((csg[m + 1] - csg[np.maximum(m - LOOKBACK + 1, 0)]) == 0)
    fwd_ok, diff = {}, {}
    for hold in holds:
        ok = np.zeros(n, bool)
        d = np.zeros(n)
        i = m[: n - hold]
        ok[i] = (ts[i + hold] - ts[i]) == 60 * hold  # bars i … i+hold with no hole
        d[i] = c[i + hold] - o[i + 1]
        fwd_ok[hold], diff[hold] = ok, d
    return {"name": name, "ts": ts, "raw_ts": raw_ts, "since_open": since_open, "back_ok": back_ok,
            "fwd_ok": fwd_ok, "diff": diff, "S": S, "F": F, "o": o, "h": h, "l": l, "c": c}


def rule_sig(pd_: dict, spec: tuple) -> np.ndarray:
    rule, filt, _hold = spec
    s = pd_["S"][rule.removesuffix("~inv")]
    if rule.endswith("~inv"):
        s = -s
    if filt != "all":
        s = np.where(pd_["F"][filt], s, 0).astype(np.int8)
    return s


# ── the runner's cycle on stored bars ────────────────────────────────────
def simulate(pds: list[dict], rules, n_agree: int, max_stack: int, max_open: int | None,
             start_after: int = LOOKBACK, rules_by_pair: dict | None = None) -> dict:
    """
    pds in placing order. Same order of checks as ft_rule_runner.cycle: agreement
    (a miss does not lock the rule), then the runner's open-ticket limit, then the
    stack limit (both lock the rule for its expiry).
    """
    per = []
    events = []
    for p, pd_ in enumerate(pds):
        specs = list((rules_by_pair or {}).get(pd_["name"], rules))
        sigs = [rule_sig(pd_, sp) for sp in specs]
        usable = pd_["back_ok"] & (pd_["since_open"] >= start_after)
        up = np.zeros(len(usable), np.int16)
        dn = np.zeros_like(up)
        for s in sigs:
            up += s == 1
            dn += s == -1
        up[~usable] = 0
        dn[~usable] = 0
        per.append((specs, sigs, up, dn))
        mm = np.flatnonzero((up >= n_agree) | (dn >= n_agree))
        events.append(np.column_stack([pd_["ts"][mm], np.full(len(mm), p), mm]))
    ev = np.concatenate(events) if events else np.zeros((0, 3), np.int64)
    ev = ev[np.lexsort((ev[:, 1], ev[:, 0]))]
    next_ok = [[0] * len(per[p][0]) for p in range(len(pds))]
    open_: list[tuple[int, int, int]] = []  # (settle time, pair, direction)
    t_ts, t_pair, t_move, t_since, t_m, t_dir = [], [], [], [], [], []
    for t, p, m in ev.tolist():
        if open_:
            open_ = [x for x in open_ if x[0] > t]
        specs, sigs, up, dn = per[p]
        pd_ = pds[p]
        for r, s in enumerate(sigs):
            sg = int(s[m])
            hold = specs[r][2]
            if sg == 0 or next_ok[p][r] > t or not pd_["fwd_ok"][hold][m]:
                continue
            if (up[m] if sg > 0 else dn[m]) < n_agree:
                continue
            next_ok[p][r] = t + 60 * hold
            if max_open and len(open_) >= max_open:
                continue
            if max_stack and sum(1 for _u, q, d in open_ if q == p and d == sg) >= max_stack:
                continue
            open_.append((t + 60 * hold, p, sg))
            t_ts.append(t)
            t_pair.append(p)
            t_move.append(pd_["diff"][hold][m] * sg)
            t_since.append(pd_["since_open"][m])
            t_m.append(m)
            t_dir.append(sg)
    return {"ts": np.array(t_ts, np.int64), "pair": np.array(t_pair, np.int8),
            "move": np.array(t_move), "since": np.array(t_since, np.int64),
            "m": np.array(t_m, np.int64), "dir": np.array(t_dir, np.int8)}


def trading_days(pds: list[dict]) -> np.ndarray:
    """UTC day numbers on which any of these pairs printed a bar."""
    return np.unique(np.concatenate([np.unique(pd_["ts"] // 86400) for pd_ in pds]))


def stats(tk: dict, lo_ts: int, hi_ts: int, days: np.ndarray, extra: np.ndarray | None = None) -> dict:
    """Tickets with lo_ts <= time < hi_ts: win rate with the day-clustered range, per day at a $1 stake, risk."""
    n_days = int(((days >= lo_ts // 86400) & (days < -(-hi_ts // 86400))).sum())
    out = {"n": 0, "wr": None, "per_day": 0.0, "usd_day": 0.0, "days": n_days}
    if len(tk["ts"]) == 0:
        return out
    m = (tk["ts"] >= lo_ts) & (tk["ts"] < hi_ts) & (tk["move"] != 0)
    if extra is not None:
        m &= extra
    if not m.any():
        return out
    d = tk["ts"][m] // 86400
    d = (d - d.min()).astype(np.int64)
    win = tk["move"][m] > 0
    st = rv.rate(d, win)
    pnl = np.where(win, PAYOUT, -1.0)
    by_day = np.bincount(d, weights=pnl)
    seq = by_day[np.bincount(d) > 0]
    eq = np.cumsum(seq)
    dd = float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max())
    out.update({
        "n": st["n"], "wins": st["wins"], "wr": st["wr"], "lo": st["lo"], "hi": st["hi"],
        "per_day": round(st["n"] / max(n_days, 1), 2),
        "usd_day": round(float(pnl.sum()) / max(n_days, 1), 3),
        "worst_day": round(float(seq.min()), 2), "drawdown": round(dd, 2),
    })
    return out


def line(st: dict) -> str:
    if not st.get("n"):
        return f"no tickets ({st.get('days', 0)} days)"
    return (f"{st['wr']:.2f}% [{st['lo']:.2f}–{st['hi']:.2f}] /{st['n']:<5} {st['per_day']:>5.2f}/day "
            f"${st['usd_day']:+.3f}/day  drawdown ${st['drawdown']:.2f}")


def check_replica(pds: list[dict], days: np.ndarray) -> bool:
    """The live book from this code must give the recorded production numbers on the days read before."""
    tk = simulate(pds, PROD_RULES, 5, 2, None)
    b = stats(tk, BUILD_FROM, SEALED, days)
    l_ = stats(tk, SEALED, FREEZE, days)
    ok = (b["n"], b.get("wins")) == RECORDED["build"] and (l_["n"], l_.get("wins")) == RECORDED["later"]
    say(f"replica on the days read before: build {b.get('wins')}/{b['n']} later {l_.get('wins')}/{l_['n']} "
        f"· recorded {RECORDED['build'][1]}/{RECORDED['build'][0]} and {RECORDED['later'][1]}/{RECORDED['later'][0]} "
        f"· {'MATCH' if ok else 'DOES NOT MATCH'}")
    return ok


def periods(first_ts: int, last_ts: int) -> list[tuple[str, int, int]]:
    out = []
    y0 = datetime.fromtimestamp(first_ts, timezone.utc).year
    for y in range(y0, 2024):
        out.append((str(y), max(utc(y), first_ts), utc(y + 1)))
    out.append(("2024 to 18 Jun", utc(2024), SEEN_FROM))
    out.append(("ALL UNSEEN YEARS", first_ts, SEEN_FROM))
    out.append(("19 Jun 2024–21 Jun 2026 (build)", BUILD_FROM, SEALED))
    out.append(("22 Jun–8 Dec 2026 (later)", SEALED, FREEZE))
    if last_ts >= FREEZE:
        out.append(("from 8 Dec 2026 (forward)", FREEZE, last_ts + 60))
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    names = tuple(sys.argv[1:]) or PROD_PAIRS
    pds = [load_pair(n) for n in names]
    days = trading_days(pds)
    first_ts = max(int(pd_["ts"][0]) for pd_ in pds)
    last_ts = max(int(pd_["ts"][-1]) for pd_ in pds)
    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "pairs": list(names)}

    say("A  data")
    res["data"] = {}
    for pd_ in pds:
        ts, raw_ts = pd_["ts"], pd_["raw_ts"]
        yr = ts.astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
        raw_yr = raw_ts.astype("datetime64[s]").astype("datetime64[Y]").astype(int) + 1970
        rows = {}
        for y in np.unique(yr):
            t = ts[yr == y]
            d = np.unique(t // 86400)
            rows[int(y)] = {"bars": int(len(t)), "days": int(len(d)), "bars_per_day": round(len(t) / len(d)),
                            "stored_bars": int((raw_yr == y).sum())}
        res["data"][pd_["name"]] = rows
        say(f"   {pd_['name']} {fdate(ts[0])} → {fdate(ts[-1])} · {len(ts):,} of {len(raw_ts):,} stored bars "
            f"are inside today's session hours")
        say("     " + "  ".join(f"{y}: {r['days']}d ×{r['bars_per_day']} (of {r['stored_bars'] // 1000}k)"
                                for y, r in rows.items()))

    if set(names) == set(PROD_PAIRS):
        res["replica_matches_recorded"] = check_replica(pds, days)
        if not res["replica_matches_recorded"]:
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
            raise SystemExit("Replica does not reproduce the recorded production numbers. Stopping.")

    prod = simulate(pds, PROD_RULES, 5, 2, 4)
    chal = simulate(pds, PROD_RULES, 5, 2, 4, start_after=180)
    early = chal["since"] < LOOKBACK
    res["prod"], res["start180"], res["start180_early"] = {}, {}, {}
    say("B  LIVE BOOK by period (5 agree, stack 2, 4 open)")
    for label, lo, hi in periods(first_ts, last_ts):
        st = stats(prod, lo, hi, days)
        res["prod"][label] = st
        say(f"   {label:<32} {line(st)}")
    for p, pd_ in enumerate(pds):
        st = stats(prod, first_ts, SEEN_FROM, days, prod["pair"] == p)
        res["prod"][f"unseen years, {pd_['name']}"] = st
        say(f"   unseen years, {pd_['name']:<18} {line(st)}")
    say("C  START 180 MINUTES AFTER THE OPEN by period (whole book | its extra tickets alone)")
    for label, lo, hi in periods(first_ts, last_ts):
        st, se = stats(chal, lo, hi, days), stats(chal, lo, hi, days, early)
        res["start180"][label], res["start180_early"][label] = st, se
        say(f"   {label:<32} {line(st)}")
        say(f"   {'':<32} extra: {line(se)}")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
