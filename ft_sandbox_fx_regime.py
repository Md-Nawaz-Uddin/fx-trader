# AI-Generated Code - 2026-12-09 - Claude Fable 5.2
"""
When does the live currency book win and when does it lose? Sandbox only.

The long history showed a losing year (2022) inside an otherwise sound book.
This looks for a market condition, knowable at the moment of the signal, that
separates good tickets from bad ones.

Windows, fixed before anything was looked at:
  explore  3 Jan 2019 – 31 Dec 2021   every table and threshold comes from here
  confirm  1 Jan 2022 – 18 Jun 2024   read once, for the one guard chosen
  known    19 Jun 2024 – 8 Dec 2026   the days production was picked on; reported, never used to choose

  explore   tables on the explore window only
  guard     choose one guard on the explore window, then read confirm and known once

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_regime.py explore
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
import pandas as pd

import ft_sandbox_fx_long as L
import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_fx_regime.json"
E_LO, E_HI = L.utc(2019), L.utc(2022)
C_LO, C_HI = L.utc(2022), L.SEEN_FROM
K_LO, K_HI = L.BUILD_FROM, L.FREEZE
say = L.say


def features(pd_: dict) -> dict:
    """Per bar, from that pair's own bars up to that bar's close (nothing from the future)."""
    ts, o, h, l, c = (pd_[k] for k in ("ts", "o", "h", "l", "c"))
    d = ts // 86400
    days, first, cnt = np.unique(d, return_index=True, return_counts=True)
    pos = np.searchsorted(days, d)
    hi_d = np.maximum.reduceat(h, first)
    lo_d = np.minimum.reduceat(l, first)
    cl_d = c[first + cnt - 1]
    op_d = o[first]
    rng_d = (hi_d - lo_d) / cl_d  # that session's range as a share of price

    def trail(x: np.ndarray, n: int) -> np.ndarray:
        """Mean of the n sessions before each one (not including it)."""
        cs = np.concatenate([[0.0], np.cumsum(x)])
        out = np.full(len(x), np.nan)
        k = np.arange(n, len(x))
        out[k] = (cs[k] - cs[k - n]) / n
        return out

    r20, r120 = trail(rng_d, 20), trail(rng_d, 120)
    run_hi = pd.Series(h).groupby(pos).cummax().to_numpy()
    run_lo = pd.Series(l).groupby(pos).cummin().to_numpy()
    norm = r20[pos]
    prev_cl = np.concatenate([[np.nan], cl_d[:-1]])
    cl5 = np.concatenate([np.full(6, np.nan), cl_d[:-6]])
    m = np.arange(len(c))
    c60 = np.where(m >= 60, c[np.maximum(m - 60, 0)], np.nan)
    c240 = np.where(m >= 240, c[np.maximum(m - 240, 0)], np.nan)
    return {
        # How big today already is, in usual days (1.0 = a normal full session's range).
        "today_range": (run_hi - run_lo) / c / norm,
        # Today's net move so far, signed, in usual days.
        "today_move": (c - op_d[pos]) / c / norm,
        # Net move of the last 5 sessions before today, signed, in usual days.
        "trend5": ((prev_cl - cl5) / prev_cl)[pos] / norm,
        # Recent volatility against the last half year (above 1 = livelier than usual).
        "vol_rel": (r20 / r120)[pos],
        # The stretch being faded: the last hour's and last four hours' move, signed, in usual days.
        "move60": (c - c60) / c / norm,
        "move240": (c - c240) / c / norm,
        # Hour of the 12-hour session, 0 = first hour.
        "hour": np.minimum(((ts - ts[first][pos]) // 3600), 11).astype(float),
    }


def ticket_features(tk: dict, feats: list[dict]) -> dict:
    """Features at each ticket's signal bar; signed ones are turned so that + means 'the ticket bets with it'."""
    out = {}
    for name in feats[0]:
        v = np.empty(len(tk["ts"]))
        for p, f in enumerate(feats):
            sel = tk["pair"] == p
            v[sel] = f[name][tk["m"][sel]]
        if name in ("today_move", "trend5", "move60", "move240"):
            out[name + "_with"] = v * tk["dir"]  # + = betting in that move's direction, − = against it
            out[name + "_size"] = np.abs(v)
        else:
            out[name] = v
    return out


def wr(tk: dict, sel: np.ndarray) -> tuple[int, float]:
    m = sel & (tk["move"] != 0)
    n = int(m.sum())
    return n, (100 * float((tk["move"][m] > 0).mean()) if n else float("nan"))


def table(tk: dict, tf: dict, in_e: np.ndarray, label: str) -> dict:
    say(f"   {label}: win rate by fifths of each condition (explore window only)")
    res = {}
    for name, v in tf.items():
        ok = in_e & ~np.isnan(v)
        if name == "hour":
            edges = np.array([0, 4, 6, 8, 10, 12.01])
        else:
            edges = np.quantile(v[ok], [0, 0.2, 0.4, 0.6, 0.8, 1.0])
            edges[-1] += 1e-9
        cells = []
        for a, b in zip(edges[:-1], edges[1:]):
            n, w = wr(tk, ok & (v >= a) & (v < b))
            cells.append({"from": round(float(a), 3), "to": round(float(b), 3), "n": n, "wr": round(w, 2)})
        res[name] = cells
        say(f"     {name:<16} " + "  ".join(f"[{c_['from']:+.2f},{c_['to']:+.2f}) {c_['wr']:.1f}%/{c_['n']}" for c_ in cells))
    return res


def explore(pds, feats, days) -> dict:
    res = {}
    for label, agree, stack, cap in (("live book (5 agree, stack 2)", 5, 2, 4),
                                     ("wider sample (3 agree, no limits)", 3, 0, None)):
        tk = L.simulate(pds, L.PROD_RULES, agree, stack, cap)
        in_e = (tk["ts"] >= E_LO) & (tk["ts"] < E_HI)
        st = L.stats(tk, E_LO, E_HI, days)
        say(f"   {label}, explore: {L.line(st)}")
        res[label] = {"explore": st, "tables": table(tk, ticket_features(tk, feats), in_e, label)}
    return res


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "explore"
    pds = [L.load_pair(n) for n in L.PROD_PAIRS]
    days = L.trading_days(pds)
    feats = [features(pd_) for pd_ in pds]
    res = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "cmd": cmd}
    if cmd == "explore":
        res["explore"] = explore(pds, feats, days)
        (ROOT / "ft_sandbox_fx_regime_explore.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"done · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
