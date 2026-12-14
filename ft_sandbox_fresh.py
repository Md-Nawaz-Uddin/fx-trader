# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
One fresh-data check of the frozen sandbox rule.

The rule was fixed before this file was run, from the history that ended
on 8 Oct 2025. Only bars older than each coin's first stored bar count.
Three rows are reported so the two earlier steps can be compared. The pass
bar applies to the full rule only: 1,000 decided trades and a win rate
still at or above 65%.

  z120_snap3.0 | vol_hi | 5m | Bitcoin, ETHUSD, LTCUSD
  and 16:00–24:00 UTC
  and atr under 2.5× its recent median

Does not place trades and does not edit the locked list.

  .venv/bin/python ft_sandbox_fresh.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

import ft_sandbox as sb
import ft_sandbox_finetune as ft
import ft_strategy_lab as lab

OUT = sb.ROOT / "ft_sandbox_fresh.json"
CUTOFF = sb.ROOT / "ft_sandbox_fresh_cutoff.json"
PASS_N, PASS_WR = 1000, 65.0
Z95 = 1.96


def _wilson(wins: float, n: float) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    lo = lab.wilson_lower(wins, n, Z95)
    hi = 1.0 - lab.wilson_lower(n - wins, n, Z95)
    return 100 * lo, 100 * hi


def _trades(sigs: dict[int, np.ndarray], hold: int, idxs: tuple[int, ...], ts: np.ndarray, cuts: dict[int, int]):
    bar_ts, wins = [], []
    for j in idxs:
        sig = sigs[j]
        ok, diff = sb._labels(j, hold)
        base = np.flatnonzero(sig)
        if len(base) == 0:
            continue
        base = base[ok[base]]
        if len(base) == 0:
            continue
        idx = lab._thin(base, hold)
        move = diff[idx] * sig[idx]
        keep = move != 0
        idx = idx[keep]
        if len(idx) == 0:
            continue
        fresh = ts[idx] < cuts[j]
        if not np.any(fresh):
            continue
        bar_ts.append(ts[idx[fresh]])
        wins.append(move[keep][fresh] > 0)
    if not bar_ts:
        return np.zeros(0, np.int64), np.zeros(0, bool)
    return np.concatenate(bar_ts), np.concatenate(wins)


def main() -> None:
    stamp = json.loads(CUTOFF.read_text(encoding="utf-8"))
    ctx = ft._prep()
    g, pairs = ctx["g"], ctx["pairs"]
    cuts = {pairs.index(name): int(stamp["first_ts"][name]) for name in pairs}
    hour = ((g["ts"] % 86400) // 3600).astype(np.int16)
    ny = (hour >= 16) & (hour < 24)
    built = {}
    for j, name in enumerate(pairs):
        ind = lab.pair_indicators(j)
        built[j] = {
            "sig": lab.pair_signals(j, ind),
            "filt": lab.pair_filters(ind),
            "rel": ind["atr_rel"].to_numpy(dtype=float),
        }
        first = datetime.fromtimestamp(int(g["ts"][g["present"][:, j]][0]), timezone.utc)
        old = datetime.fromtimestamp(cuts[j], timezone.utc)
        sb._say(f"  {name} now starts {first:%Y-%m-%d %H:%M} · fresh bars are before {old:%Y-%m-%d %H:%M}")

    fi = lab.FILTERS.index("vol_hi")
    hold, idxs = 5, (0, 1, 2)
    base = {j: ft._parent_signal(built[j]["sig"]["z120_snap3.0"], False, built[j]["filt"][fi]) for j in idxs}
    versions = {
        "all day (the live rule)": base,
        "New York only": {j: np.where(ny, base[j], 0).astype(np.int8) for j in idxs},
        "New York and atr under 2.5x": {
            j: np.where(ny & np.isfinite(built[j]["rel"]) & (built[j]["rel"] < 2.5), base[j], 0).astype(np.int8)
            for j in idxs
        },
    }
    rows = []
    sb._say("\nFresh bars only. Pass applies to the full rule: 1,000 trades and 65%+.")
    for label, sigs in versions.items():
        when, won = _trades(sigs, hold, idxs, g["ts"], cuts)
        n, w = len(when), int(won.sum()) if len(won) else 0
        wr = 100.0 * w / n if n else 0.0
        lo, hi = _wilson(w, n)
        if len(when):
            span = f"{datetime.fromtimestamp(int(when.min()), timezone.utc):%Y-%m-%d} → {datetime.fromtimestamp(int(when.max()), timezone.utc):%Y-%m-%d}"
        else:
            span = "none"
        passed = label.startswith("New York and") and n >= PASS_N and wr >= PASS_WR
        sb._say(f"  {label:<32} {wr:5.1f}%/{n:<6} [{lo:.1f}–{hi:.1f}]  {span}" + ("  PASS" if passed else ""))
        rows.append({"id": label, "n": n, "wins": w, "wr": round(wr, 2), "lo": round(lo, 2), "hi": round(hi, 2), "span": span, "pass": passed})
    full = rows[-1]
    verdict = (
        "pass — the fresh sample is still at or above 65%"
        if full["pass"]
        else "the fresh sample is smaller than 1,000 trades"
        if full["n"] < PASS_N
        else "the fresh sample stays below 65%"
    )
    sb._say(f"\n{verdict}")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "z120_snap3.0|vol_hi|5m|ALL, 16:00-24:00 UTC, atr_rel < 2.5",
        "pass_bar": {"n": PASS_N, "wr": PASS_WR},
        "verdict": verdict,
        "rows": rows,
        "cutoff": stamp,
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    sb._say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
