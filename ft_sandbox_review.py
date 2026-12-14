# AI-Generated Code - 2026-12-05 - Claude Fable 5.2
"""
Independent review of the sandbox conclusion "the ceiling is about 56-58%".

Sandbox only: reads bars and the frozen production models, writes nothing
that the DEMO runner loads, places no trades.

  prep    build the 900-day grid, the production features and model scores
          once, and keep them in .ot_lab_data/sbx_review/ (about 1.3 GB)
  audit   1. the z-score rule recomputed with separate indicator code
          2. the whole 12-rule production book on every period, with ranges
             that allow for tickets of one day moving together
          3. win rate against how selective a signal is (confidence curve)
          4. win rate against how stretched the price is (z-score rule)

  nice -n 10 .venv/bin/python ft_sandbox_review.py prep
  nice -n 10 .venv/bin/python ft_sandbox_review.py audit
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".ot_lab_data" / "sbx_review"
OUT = ROOT / "ft_sandbox_review.json"
PAYOUT = 80.0
BE = 100 * lab.breakeven(PAYOUT)
LOOKBACK = lab.LOOKBACK
PERIODS = ("fresh", "back", "disc", "val", "hold", "fwd")
PERIOD_NOTE = {
    "fresh": "18 Jun 2024 - 8 Oct 2025, fetched today",
    "back": "8 Oct 2025 - 16 May 2026, older than the lab data",
    "disc": "lab discovery (models were fitted here)",
    "val": "lab validation (rules were chosen with it)",
    "hold": "lab holdout (rules were chosen with it)",
    "fwd": "after the 2 Dec freeze",
}


def say(msg: str = "") -> None:
    print(msg, flush=True)


# ── build once ───────────────────────────────────────────────────────────
def prep() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    g = lab.load_grid(60, None, 86400, "crypto")
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    pairs = list(g["pairs"])
    if pairs != ["Bitcoin", "ETHUSD", "LTCUSD"]:
        raise SystemExit(f"expected the three cryptos, found {pairs}")
    T, day = len(g["ts"]), g["day"]
    d_start = int(day[np.searchsorted(g["ts"], frozen["data_start_ts"])])
    d1 = int(day[np.searchsorted(g["ts"], frozen["discovery_end_ts"])])
    d_freeze = int(day[np.searchsorted(g["ts"], frozen["freeze_ts"])])
    d2 = d1 + 51
    if d1 - d_start != 100 or d_freeze + 1 - d2 != 50:
        raise SystemExit("split does not match the lab that locked production")
    g.update({
        "D": int(day.max()) + 1, "d1": d1, "d2": d2,
        "horizons": lab.HORIZONS_BY_SIZE[60], "xfeat": lab.cross_pair_features(g),
    })
    g["ml_h"] = [0, 3, 4, 6]  # 1m, 5m, 10m, 30m targets, as in the lab
    say(f"grid {T:,} bars x 3 coins · features…")
    parts = [lab._feature_worker(j) for j in range(3)]
    if parts[0][1] != frozen["features"]:
        raise SystemExit("feature list differs from the frozen production models")
    X = np.concatenate([p[2] for p in parts])  # coin-major: rows [j*T, (j+1)*T)
    np.save(CACHE / "X_base.npy", X)
    scores, thr = {}, {}
    for name, m in frozen["models"].items():
        sc = lab._ml_raw_score(m["kind"], m["params"], X) - np.float32(m["median"])
        scores[name] = sc.reshape(3, T).T.astype(np.float32)
        thr[name] = m["thr"]
    g["ml_scores"], g["ml_thr"] = scores, thr
    np.savez(CACHE / "frozen_scores.npz", **scores)
    del X, parts
    reg = json.loads((ROOT / "ft_forward_rules_crypto_60s.json").read_text(encoding="utf-8"))
    need = sorted({r["id"].split("|")[0].removesuffix("~inv") for r in reg["rules"]})
    sig = {n: np.zeros((T, 3), np.int8) for n in need}
    filt = np.zeros((3, len(lab.FILTERS), T), bool)
    atr, atr_rel, adx = (np.zeros((T, 3)) for _ in range(3))
    for j in range(3):
        ind = lab.pair_indicators(j)
        S = lab.pair_signals(j, ind)
        for n in need:
            sig[n][:, j] = S[n]
        filt[j] = lab.pair_filters(ind)
        atr[:, j], atr_rel[:, j], adx[:, j] = (ind[k].to_numpy(dtype=float) for k in ("atr", "atr_rel", "adx"))
        say(f"  {pairs[j]} signals ready ({time.time() - t0:.0f}s)")
    np.savez(
        CACHE / "grid.npz", ts=g["ts"], day=day, o=g["o"], h=g["h"], l=g["l"], c=g["c"],
        present=g["present"], atr=atr, atr_rel=atr_rel, adx=adx, filt=filt,
    )
    np.savez(CACHE / "prod_sigs.npz", **sig)
    cuts = json.loads((ROOT / "ft_sandbox_fresh_cutoff.json").read_text(encoding="utf-8"))["first_ts"]
    (CACHE / "meta.json").write_text(json.dumps({
        "pairs": pairs, "features": frozen["features"], "thr": thr, "rules": reg["rules"],
        "d_start": d_start, "d1": d1, "d2": d2, "d_freeze": d_freeze,
        "data_start_ts": int(frozen["data_start_ts"]), "discovery_end_ts": int(frozen["discovery_end_ts"]),
        "val_end_ts": int(g["ts"][np.searchsorted(day, d2)]), "freeze_ts": int(frozen["freeze_ts"]),
        "cuts": {p: int(cuts[p]) for p in pairs},
    }, indent=1), encoding="utf-8")
    say(f"cached in {CACHE} · {time.time() - t0:.0f}s")


# ── shared helpers (deliberately separate from the earlier sandbox code) ──
def load() -> dict:
    if not (CACHE / "meta.json").is_file():
        raise SystemExit("run `ft_sandbox_review.py prep` first")
    z = np.load(CACHE / "grid.npz")
    G = {k: z[k] for k in z.files}
    G["meta"] = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    G["pairs"] = G["meta"]["pairs"]
    G["sigs"] = dict(np.load(CACHE / "prod_sigs.npz"))
    G["_lab"] = {}
    return G


def labels(G: dict, j: int, hold: int) -> tuple[np.ndarray, np.ndarray]:
    """Ticket of the lab: signal on closed bar i, entry at the next open, settle `hold` bars later."""
    key = (j, hold)
    if key not in G["_lab"]:
        o, c, present = G["o"][:, j], G["c"][:, j], G["present"][:, j]
        T = len(c)
        cs = np.concatenate([[0], np.cumsum(present)])
        ok, diff = np.zeros(T, bool), np.zeros(T)
        i = np.arange(LOOKBACK, T - hold)
        ok[i] = (cs[i + hold + 1] - cs[i - LOOKBACK]) == (LOOKBACK + hold + 1)
        diff[i] = c[i + hold] - o[i + 1]
        G["_lab"][key] = (ok, diff)
    return G["_lab"][key]


def thin(idx: np.ndarray, hold: int) -> np.ndarray:
    """One ticket at a time: a signal that fires while a ticket is open is skipped."""
    if hold <= 1 or len(idx) < 2:
        return idx
    nxt = np.searchsorted(idx, idx + hold, side="left")
    keep, k, n = [], 0, len(idx)
    while k < n:
        keep.append(k)
        k = int(nxt[k])
    return idx[np.array(keep, dtype=np.int64)]


def tickets(G: dict, sig: np.ndarray, j: int, hold: int) -> tuple[np.ndarray, np.ndarray]:
    """Bar index and win flag of every decided ticket of one signal series on one coin."""
    ok, diff = labels(G, j, hold)
    idx = thin(np.flatnonzero((sig != 0) & ok), hold)
    move = diff[idx] * sig[idx]
    keep = move != 0
    return idx[keep], move[keep] > 0


def period_code(G: dict, j: int) -> np.ndarray:
    ts, m = G["ts"], G["meta"]
    cut = m["cuts"][G["pairs"][j]]
    code = np.full(len(ts), 5, np.int8)
    code[ts <= m["freeze_ts"]] = 4
    code[ts < m["val_end_ts"]] = 3
    code[ts < m["discovery_end_ts"]] = 2
    code[ts < m["data_start_ts"]] = 1
    code[ts < cut] = 0
    return code


def rate(day: np.ndarray, win: np.ndarray) -> dict:
    """
    Win rate with two 95% ranges: the plain one (every ticket independent) and
    one that treats a UTC day as the unit, because tickets of the same hours on
    three coins that move together are not independent draws.
    """
    n = int(len(win))
    if n == 0:
        return {"n": 0, "wr": None}
    w = float(win.sum())
    p = w / n
    nd = np.bincount(day, minlength=int(day.max()) + 1).astype(float)
    wd = np.bincount(day, weights=win.astype(float), minlength=len(nd))
    used = nd > 0
    groups = int(used.sum())
    se_day = float(np.sqrt(((wd - p * nd) ** 2).sum()) / n) * (groups / max(groups - 1, 1)) ** 0.5
    se_iid = (p * (1 - p) / n) ** 0.5
    return {
        "n": n, "wins": int(w), "wr": round(100 * p, 2),
        "lo": round(100 * (p - 1.96 * se_day), 2), "hi": round(100 * (p + 1.96 * se_day), 2),
        "lo_naive": round(100 * (p - 1.96 * se_iid), 2), "hi_naive": round(100 * (p + 1.96 * se_iid), 2),
        "days": groups, "ev_per_1": round(p * PAYOUT / 100 - (1 - p), 4),
    }


def fmt(st: dict) -> str:
    if not st.get("n"):
        return "—"
    return f"{st['wr']:.1f}% /{st['n']:<6} [{st['lo']:.1f}–{st['hi']:.1f}]"


def rule_signal(G: dict, rule_id: str) -> tuple[dict[int, np.ndarray], int]:
    name, filt, expiry, group = rule_id.split("|")
    inv = name.endswith("~inv")
    raw = G["sigs"][name.removesuffix("~inv")]
    fi = lab.FILTERS.index(filt)
    idxs = range(3) if group == "ALL" else [G["pairs"].index(group)]
    out = {}
    for j in idxs:
        s = -raw[:, j] if inv else raw[:, j]
        out[j] = np.where(G["filt"][j, fi], s, 0).astype(np.int8)
    return out, int(expiry.removesuffix("m"))


# ── audit ────────────────────────────────────────────────────────────────
def audit() -> None:
    G = load()
    pairs, day, ts = G["pairs"], G["day"], G["ts"]
    codes = [period_code(G, j) for j in range(3)]
    report: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "breakeven_pct": round(BE, 2), "periods": PERIOD_NOTE}

    # 1 ── the z-score rule again, indicators written from scratch here
    say("1. z120_snap3.0 | vol_hi | 5m | all three coins — recomputed from the price bars")
    rows = {"all": ([], []), "ny": ([], [])}
    same = total = 0
    for j in range(3):
        c, h, l = (pd.Series(G[k][:, j]) for k in "chl")
        z = (c - c.rolling(120).mean()) / c.rolling(120).std()
        pc = c.shift(1)
        tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
        rel = (atr / atr.rolling(240, min_periods=60).median()).to_numpy()
        zz = z.to_numpy()
        sig = np.where(zz < -3, 1, np.where(zz > 3, -1, 0)).astype(np.int8)
        with np.errstate(invalid="ignore"):
            sig = np.where(rel > 1.25, sig, 0).astype(np.int8)
        ref, _ = rule_signal(G, "z120_snap3.0|vol_hi|5m|ALL")
        same += int((sig == ref[j]).sum())
        total += len(sig)
        hour = (ts % 86400) // 3600
        for key, s in (("all", sig), ("ny", np.where(hour >= 16, sig, 0).astype(np.int8))):
            idx, win = tickets(G, s, j, 5)
            m = codes[j][idx] == 0
            rows[key][0].append(day[idx[m]])
            rows[key][1].append(win[m])
    st_all = rate(np.concatenate(rows["all"][0]), np.concatenate(rows["all"][1]))
    st_ny = rate(np.concatenate(rows["ny"][0]), np.concatenate(rows["ny"][1]))
    say(f"   signal bars identical to the lab's: {same:,} of {total:,}")
    say(f"   fresh, all day      {fmt(st_all)}   plain range [{st_all['lo_naive']:.1f}–{st_all['hi_naive']:.1f}]   (earlier report: 55.8% / 9587)")
    say(f"   fresh, 16-24 UTC    {fmt(st_ny)}   plain range [{st_ny['lo_naive']:.1f}–{st_ny['hi_naive']:.1f}]   (earlier report: 58.4% / 2191)")
    report["z_rule_recomputed"] = {"identical_bars": same, "bars": total, "fresh_all_day": st_all, "fresh_new_york": st_ny}

    # 2 ── the whole production book, every period
    say("\n2. The 12 locked rules on every period (win rate / tickets [95% range, day as the unit])")
    say(f"   {'rule':<42}" + "".join(f"{p:>30}" for p in PERIODS))
    book = {p: ([], []) for p in PERIODS}
    per_rule = []
    for r in G["meta"]["rules"]:
        sigs, hold = rule_signal(G, r["id"])
        acc = {p: ([], []) for p in PERIODS}
        for j, s in sigs.items():
            idx, win = tickets(G, s, j, hold)
            code = codes[j][idx]
            for k, p in enumerate(PERIODS):
                m = code == k
                acc[p][0].append(day[idx[m]])
                acc[p][1].append(win[m])
        stats = {}
        for p in PERIODS:
            d_, w_ = np.concatenate(acc[p][0]), np.concatenate(acc[p][1])
            stats[p] = rate(d_, w_)
            book[p][0].append(d_)
            book[p][1].append(w_)
        per_rule.append({"id": r["id"], **stats})
        say(f"   {r['id']:<42}" + "".join(f"{fmt(stats[p]):>30}" for p in PERIODS))
    pooled = {p: rate(np.concatenate(book[p][0]), np.concatenate(book[p][1])) for p in PERIODS}
    say(f"   {'ALL 12 RULES':<42}" + "".join(f"{fmt(pooled[p]):>30}" for p in PERIODS))
    unseen_d = np.concatenate(book["fresh"][0] + book["back"][0])
    unseen_w = np.concatenate(book["fresh"][1] + book["back"][1])
    unseen = rate(unseen_d, unseen_w)
    say(f"   never used to fit or choose anything (fresh + back): {fmt(unseen)} · "
        f"${unseen['ev_per_1']:+.3f} per $1 at {PAYOUT:.0f}% payout · breakeven {BE:.2f}%")
    report["book"] = {"rules": per_rule, "pooled": pooled, "unseen_fresh_plus_back": unseen}

    # the same book by quarter, to see drift
    say("\n   The book by quarter (all 12 rules):")
    q_of_day = {}
    all_d = np.concatenate([np.concatenate(book[p][0]) for p in PERIODS])
    all_w = np.concatenate([np.concatenate(book[p][1]) for p in PERIODS])
    first_ts_of_day = ts[np.searchsorted(day, np.arange(int(day.max()) + 1))]
    for d_, t_ in enumerate(first_ts_of_day):
        dt = datetime.fromtimestamp(int(t_), timezone.utc)
        q_of_day[d_] = f"{dt.year}-Q{(dt.month - 1) // 3 + 1}"
    labels_q = np.array([q_of_day[int(x)] for x in all_d])
    quarters = []
    for q in sorted(set(labels_q)):
        m = labels_q == q
        st = rate(all_d[m], all_w[m])
        quarters.append({"quarter": q, **st})
        say(f"     {q}  {fmt(st)}")
    report["book_by_quarter"] = quarters

    # 3 ── confidence curve of the frozen models on days they have never seen
    say("\n3. Confidence curve — frozen production models, only days before 16 May 2026 (695 days, never seen)")
    say("   Buckets are how extreme the model score is, cut on the discovery days. Each bucket is traded alone.")
    scores = np.load(CACHE / "frozen_scores.npz")
    disc_rows = [codes[j] == 2 for j in range(3)]
    unseen_rows = [codes[j] <= 1 for j in range(3)]
    qs = (0.80, 0.95, 0.99, 0.998, 0.9995)
    names_b = ("top 20-5%", "top 5-1%", "top 1-0.2%", "top 0.2-0.05%", "top 0.05%")
    curve = []
    say(f"   {'model → expiry':<26}" + "".join(f"{b:>26}" for b in names_b))
    for model, hold in (("ml_logit_5m", 5), ("ml_bins_5m", 5), ("ml_net_5m", 5), ("ml_bins_1m", 5),
                        ("ml_logit_10m", 10), ("ml_net_10m", 10), ("ml_logit_10m", 15)):
        sc = scores[model]
        pool = np.abs(np.concatenate([sc[disc_rows[j], j] for j in range(3)]))
        cutv = np.quantile(pool, qs)
        edges = list(cutv) + [np.inf]
        line = {"model": model, "expiry_m": hold, "buckets": []}
        txt = f"   {model + ' → ' + str(hold) + 'm':<26}"
        for b in range(len(qs)):
            dd, ww = [], []
            for j in range(3):
                a = np.abs(sc[:, j])
                s = np.where((a >= edges[b]) & (a < edges[b + 1]) & unseen_rows[j], np.sign(sc[:, j]), 0).astype(np.int8)
                idx, win = tickets(G, s, j, hold)
                dd.append(day[idx])
                ww.append(win)
            st = rate(np.concatenate(dd), np.concatenate(ww))
            line["buckets"].append({"bucket": names_b[b], **st})
            txt += f"{fmt(st):>26}"
        curve.append(line)
        say(txt)
    report["confidence_curve_frozen_unseen"] = curve

    # 4 ── how stretched the price is, z-score rule family
    say("\n4. z-score stretch (120 bars) → 5-minute fade, days before 16 May 2026, each band traded alone")
    bands = ((2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 99.0))
    stretch = []
    for label, need_vol in (("any volatility", False), ("volatility above 1.25x normal", True)):
        txt = f"   {label:<32}"
        for lo, hi in bands:
            dd, ww = [], []
            for j in range(3):
                c = pd.Series(G["c"][:, j])
                z = ((c - c.rolling(120).mean()) / c.rolling(120).std()).to_numpy()
                with np.errstate(invalid="ignore"):
                    s = np.where((np.abs(z) >= lo) & (np.abs(z) < hi), -np.sign(z), 0)
                    if need_vol:
                        s = np.where(G["atr_rel"][:, j] > 1.25, s, 0)
                s = np.where(unseen_rows[j], np.nan_to_num(s), 0).astype(np.int8)
                idx, win = tickets(G, s, j, 5)
                dd.append(day[idx])
                ww.append(win)
            st = rate(np.concatenate(dd), np.concatenate(ww))
            stretch.append({"filter": label, "z_from": lo, "z_to": hi, **st})
            txt += f"  |z| {lo:g}-{hi:g}: {st['wr']:.1f}%/{st['n']}" if st["n"] else ""
        say(txt)
    report["z_stretch_unseen"] = stretch

    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    {"prep": prep, "audit": audit}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: say(__doc__))()
