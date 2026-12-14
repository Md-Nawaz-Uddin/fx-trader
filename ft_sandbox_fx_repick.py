# AI-Generated Code - 2026-12-09 - Claude Fable 5.2
"""
A currency-specific rule list, picked on years production never saw. Sandbox only.

The nine live currency rules were carried over from the crypto lists. Here the
list is picked for EURUSD and EURGBP from every lab signal that needs only the
pair's own bars: each signal, its inverse, five filters, seven expiries.

Fixed before the run:
  pick     3 Jan 2019 – 31 Dec 2021. A rule is kept when, both pairs pooled, it has
           600+ tickets, wins 56.5%+, the low end of its day-clustered range is
           above 55.56%, and each of the three years is above 55.56%. The list is
           the 12 with the highest low end, at most 2 per signal. The number of
           rules that must agree is the one with the most dollars a day on the pick
           years among those that win at least as often there as the live book does.
  confirm  1 Jan 2022 – 18 Jun 2024. Read once, for that one list and the live book.
           Neither was picked on these days, so this is the fair comparison.
  known    19 Jun 2024 – 8 Dec 2026. Production was picked here, so it favours
           production. Reported, not used to choose.
  "Beats production with a margin" = on confirm, 2 points or more of win rate and
  more dollars a day; and on known, no fewer dollars a day than production.

Tickets as live: 250 unbroken minutes first, entry at the next open, at most 2 open
per pair and direction, at most 4 open in the runner.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_repick.py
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

import ft_sandbox_fx_long as L
import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_fx_repick.json"
E_LO, E_HI = L.utc(2019), L.utc(2022)
C_LO, C_HI = L.utc(2022), L.SEEN_FROM
K_LO, K_HI = L.BUILD_FROM, L.FREEZE
FILTS = ("all", "adx_lo", "adx_hi", "vol_lo", "vol_hi")
HOLDS = (1, 2, 3, 5, 10, 15, 30)
YEARS = (2019, 2020, 2021)
BE = 55.56
LIST_SIZE, PER_SIGNAL = 12, 2
say = L.say


def scan_pair(name: str):
    """Every candidate rule on one pair, pick years only: tickets and wins per day."""
    warnings.filterwarnings("ignore")
    pd_ = L.load_pair(name, keep="*", holds=HOLDS)
    ts = pd_["ts"]
    a, b = np.searchsorted(ts, E_LO), np.searchsorted(ts, E_HI)
    day = (ts[a:b] // 86400 - E_LO // 86400).astype(np.int64)
    n_days = int((E_HI - E_LO) // 86400)
    ready = (pd_["back_ok"] & (pd_["since_open"] >= L.LOOKBACK))[a:b]
    ids, N, W = [], [], []
    for sig in sorted(pd_["S"]):
        raw = pd_["S"][sig][a:b]
        if not raw.any():
            continue
        for filt in FILTS:
            base = raw if filt == "all" else np.where(pd_["F"][filt][a:b], raw, 0)
            base = np.where(ready, base, 0)
            for hold in HOLDS:
                ok = pd_["fwd_ok"][hold][a:b]
                diff = pd_["diff"][hold][a:b]
                idx = rv.thin(np.flatnonzero((base != 0) & ok), hold)
                move = diff[idx] * base[idx]
                keep = move != 0
                d = day[idx[keep]]
                up_win = move[keep] > 0
                n_d = np.bincount(d, minlength=n_days).astype(np.int16)
                w_d = np.bincount(d, weights=up_win, minlength=n_days).astype(np.int16)
                ids.append(f"{sig}|{filt}|{hold}")
                N.append(n_d)
                W.append(w_d)
                # The inverse rule takes the same tickets the other way.
                ids.append(f"{sig}~inv|{filt}|{hold}")
                N.append(n_d)
                W.append((n_d - w_d).astype(np.int16))
    return name, ids, np.array(N), np.array(W)


def clustered(n_d: np.ndarray, w_d: np.ndarray) -> tuple[int, float, float]:
    """Tickets, win rate %, low end of the day-clustered 95% range %."""
    n = int(n_d.sum())
    if n == 0:
        return 0, float("nan"), float("nan")
    p = float(w_d.sum()) / n
    g = int((n_d > 0).sum())
    se = float(np.sqrt(((w_d - p * n_d) ** 2).sum()) / n) * (g / max(g - 1, 1)) ** 0.5
    return n, 100 * p, 100 * (p - 1.96 * se)


def spec_of(rid: str) -> tuple:
    sig, filt, hold = rid.split("|")
    return (sig, filt, int(hold))


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    say("scanning every single-pair lab rule on the pick years (2019–2021)…")
    with mp.get_context("fork").Pool(2) as pool:
        got = {name: (ids, N, W) for name, ids, N, W in pool.imap_unordered(scan_pair, L.PROD_PAIRS)}
    ids = got[L.PROD_PAIRS[0]][0]
    for name in L.PROD_PAIRS[1:]:
        if got[name][0] != ids:
            raise SystemExit("rule lists differ between the pairs")
    N = sum(got[name][1].astype(np.int32) for name in L.PROD_PAIRS)
    W = sum(got[name][2].astype(np.int32) for name in L.PROD_PAIRS)
    day0 = E_LO // 86400
    year_of_day = np.array([datetime.fromtimestamp((day0 + k) * 86400, timezone.utc).year for k in range(N.shape[1])])
    say(f"{len(ids)} candidate rules scored · {time.time() - t0:.0f}s")

    rows = []
    for k, rid in enumerate(ids):
        n, wr, lo = clustered(N[k], W[k])
        if n < 600 or wr < 56.5 or lo <= BE:
            continue
        yrs = []
        for y in YEARS:
            m = year_of_day == y
            ny = int(N[k][m].sum())
            yrs.append((ny, 100 * W[k][m].sum() / ny if ny else float("nan")))
        if any(ny < 100 or not wy > BE for ny, wy in yrs):
            continue
        rows.append({"id": rid, "n": n, "wr": round(wr, 2), "lo": round(lo, 2),
                     "years": [round(float(wy), 1) for _ny, wy in yrs]})
    rows.sort(key=lambda r: -r["lo"])
    say(f"{len(rows)} rules passed the pick-year bar")
    by_family: dict[str, int] = {}
    for r in rows:
        fam = r["id"].split("|")[0]
        by_family[fam] = by_family.get(fam, 0) + 1
    say("   by signal: " + ", ".join(f"{k} ×{v}" for k, v in sorted(by_family.items(), key=lambda kv: -kv[1])[:14]))
    chosen, used = [], {}
    for r in rows:
        fam = r["id"].split("|")[0].removesuffix("~inv")
        if used.get(fam, 0) >= PER_SIGNAL:
            continue
        used[fam] = used.get(fam, 0) + 1
        chosen.append(r)
        if len(chosen) == LIST_SIZE:
            break
    say(f"the list ({len(chosen)} rules, highest low end first):")
    for r in chosen:
        say(f"   {r['id']:<34} {r['wr']:.2f}% low end {r['lo']:.2f}% /{r['n']}  by year {r['years']}")
    res = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
           "candidates": len(ids), "passed_pick_bar": len(rows), "top_40_by_low_end": rows[:40], "list": chosen}
    if len(chosen) < 5:
        say("Fewer than 5 rules passed. No list, confirm window not read.")
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        return

    new_rules = tuple(spec_of(r["id"]) for r in chosen)
    need = {s.removesuffix("~inv") for s, _f, _h in new_rules} | {s.removesuffix("~inv") for s, _f, _h in L.PROD_RULES}
    pds = [L.load_pair(n, keep=need, holds=HOLDS) for n in L.PROD_PAIRS]
    days = L.trading_days(pds)
    prod = L.simulate(pds, L.PROD_RULES, 5, 2, 4)
    prod_e = L.stats(prod, E_LO, E_HI, days)
    say(f"live book on the pick years: {L.line(prod_e)}")
    say("agreement level for the new list, pick years only:")
    best, grid = None, {}
    for k in range(2, len(new_rules) + 1):
        tk = L.simulate(pds, new_rules, k, 2, 4)
        st = L.stats(tk, E_LO, E_HI, days)
        grid[k] = st
        if not st["n"]:
            continue
        ok = st["n"] >= 600 and st["wr"] >= prod_e["wr"] and st["lo"] > BE
        say(f"   {k} agree  {L.line(st)}{'   eligible' if ok else ''}")
        if ok and (best is None or st["usd_day"] > best[1]["usd_day"]):
            best = (k, st, tk)
    res["agree_grid_pick_years"] = grid
    res["prod_pick_years"] = prod_e
    if best is None:
        say("No agreement level matched the live book's win rate on the pick years. Confirm window not read.")
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        return
    k, _st, new = best
    say(f"CHOSEN on the pick years: the {len(new_rules)}-rule list with {k} agreeing, stack 2, 4 open")
    out = {}
    for label, lo, hi in (("confirm, 2022 – 18 Jun 2024", C_LO, C_HI), ("known, 19 Jun 2024 – 8 Dec 2026", K_LO, K_HI)):
        a, b = L.stats(prod, lo, hi, days), L.stats(new, lo, hi, days)
        out[label] = {"prod": a, "new": b}
        say(f"   {label}")
        say(f"     live book  {L.line(a)}")
        say(f"     new list   {L.line(b)}")
    for y, lo, hi in ((2022, L.utc(2022), L.utc(2023)), (2023, L.utc(2023), L.utc(2024)), ("2024 to 18 Jun", L.utc(2024), C_HI)):
        a, b = L.stats(prod, lo, hi, days), L.stats(new, lo, hi, days)
        out[f"confirm {y}"] = {"prod": a, "new": b}
        say(f"     {y}: live {a.get('wr')}% /{a['n']} ${a['usd_day']:+.3f}/day · new {b.get('wr')}% /{b['n']} ${b['usd_day']:+.3f}/day")
    c, kn = out["confirm, 2022 – 18 Jun 2024"], out["known, 19 Jun 2024 – 8 Dec 2026"]
    beats = bool(
        c["new"]["n"] and c["new"]["wr"] >= c["prod"]["wr"] + 2.0 and c["new"]["usd_day"] > c["prod"]["usd_day"]
        and kn["new"]["usd_day"] >= kn["prod"]["usd_day"]
    )
    say(f"BEATS PRODUCTION WITH A MARGIN: {beats}")
    res.update({"agree": k, "results": out, "beats_with_margin": beats})
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
