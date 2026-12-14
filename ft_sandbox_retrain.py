# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Out-of-sample check of the four things the review left untested.

Sandbox only. Reads the cached price grid and the public exchange bars.
Does not write production rules, frozen models, or the DEMO runner.

The fit uses only Olymp's own feed: 21 Aug 2025 through 3 Dec 2026.
Earlier stored history matches the exchange's own candles, so it is not
this feed. Three blocked folds, one-day embargo. Every day is tested once,
in a fold the model was not trained on.

Pre-specified headline, fixed before the run:
  5-minute tickets, logistic model, top 5% of the training scores,
  features = the lab's 50 plus the other coins plus exchange volume,
  compared with the same model on the lab's 50 alone.

  nice -n 15 .venv/bin/python -u ft_sandbox_retrain.py smoke
  nice -n 15 .venv/bin/python -u ft_sandbox_retrain.py run
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_sandbox_review as rv
import ft_strategy_lab as lab
from ft_sandbox_extdata import load_ext

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".ot_lab_data" / "sbx_review"
OUT = ROOT / "ft_sandbox_retrain.json"
START = int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp())
END = int(datetime(2026, 12, 4, tzinfo=timezone.utc).timestamp())
FOLDS = 3
HOLDS = (5, 10, 15)
NET_CAP = 1_200_000
BOOST_CAP = 500_000
BOOST_TREES = 40
GROUPS = {
    "base": [],
    "cross": list(range(8)),
    "volume": list(range(16)),
    "basis": list(range(19)),
}
CROSS_NAMES = ["oth_r1", "oth_r5", "oth_r15", "rs5", "rs15", "disp5", "lead_r1", "lead_r5"]
VOLUME_NAMES = ["spot_vol_z", "spot_tb", "spot_tb_z", "spot_n_z", "perp_vol_z", "perp_tb", "flow5", "r1_x_tb"]
BASIS_NAMES = ["basis_z", "basis_d1", "basis_d5"]
EXTRA_NAMES = CROSS_NAMES + VOLUME_NAMES + BASIS_NAMES
CUTS = (("top20", 0.80), ("top5", 0.95), ("top1", 0.99))
PRIMARY = {"horizon_m": 5, "model": "logit", "group": "volume", "cutoff": "top5", "versus": "base"}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def clip5(a) -> np.ndarray:
    x = np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(x, -5.0, 5.0)


def roll_z(x, win: int = 240, minp: int = 60, med: bool = False) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=np.float64))
    m = s.rolling(win, min_periods=minp).median() if med else s.rolling(win, min_periods=minp).mean()
    sd = s.rolling(win, min_periods=minp).std()
    return ((s - m) / sd.where(sd > 0)).to_numpy()


def build_features() -> None:
    """Other-coin features from Olymp, volume from the public exchange, and the price gap."""
    path = CACHE / "X_extra.npy"
    if path.is_file() and np.load(path, mmap_mode="r").shape[1] == len(EXTRA_NAMES):
        say(f"extra features already cached ({path.name})")
        return
    t0 = time.time()
    g = np.load(CACHE / "grid.npz")
    c, atr, ts = g["c"], g["atr"], g["ts"]
    T = len(ts)
    atr = np.where(np.isfinite(atr) & (atr > 0), atr, np.nan)

    def nret(k: int) -> np.ndarray:
        out = np.full_like(c, np.nan, dtype=np.float64)
        out[k:] = (c[k:] - c[:-k]) / (atr[k:] * np.sqrt(k))
        return out

    r1, r5, r15 = nret(1), nret(5), nret(15)
    oth = lambda a: (a.sum(1, keepdims=True) - a) / 2.0
    o1, o5, o15 = oth(r1), oth(r5), oth(r15)
    disp = np.column_stack([
        np.abs(r5[:, 1] - r5[:, 2]),
        np.abs(r5[:, 0] - r5[:, 2]),
        np.abs(r5[:, 0] - r5[:, 1]),
    ])
    lead1 = np.column_stack([r1[:, 1], r1[:, 0], r1[:, 0]])
    lead5 = np.column_stack([r5[:, 1], r5[:, 0], r5[:, 0]])
    cross = [o1, o5, o15, r5 - o5, r15 - o15, disp, lead1, lead5]

    extra = np.zeros((3 * T, len(EXTRA_NAMES)), np.float32)
    pairs = json.loads((CACHE / "meta.json").read_text())["pairs"]
    for j, asset in enumerate(pairs):
        say(f"  {asset}: exchange volume and price gap")
        spot, perp = load_ext("spot", asset, ts), load_ext("perp", asset, ts)
        sl = slice(j * T, (j + 1) * T)
        for col, arr in enumerate(cross):
            extra[sl, col] = clip5(arr[:, j])
        for src, shift in ((spot, 8), (perp, 12)):
            lv = np.log(np.maximum(src["v"], 1e-9))
            lv[~np.isfinite(src["v"])] = np.nan
            extra[sl, shift] = clip5(roll_z(lv, med=True))
        imb = spot["tb"] / spot["v"] - 0.5
        imb[(~np.isfinite(spot["v"])) | (spot["v"] <= 0)] = np.nan
        pimb = perp["tb"] / perp["v"] - 0.5
        pimb[(~np.isfinite(perp["v"])) | (perp["v"] <= 0)] = np.nan
        ln = np.log(np.maximum(spot["n"], 1.0))
        ln[~np.isfinite(spot["n"])] = np.nan
        flow = pd.Series(imb).rolling(5, min_periods=3).sum().to_numpy() / np.sqrt(5)
        extra[sl, 9] = clip5(imb)
        extra[sl, 10] = clip5(roll_z(imb))
        extra[sl, 11] = clip5(roll_z(ln, med=True))
        extra[sl, 13] = clip5(pimb)
        extra[sl, 14] = clip5(flow)
        extra[sl, 15] = clip5(r1[:, j] * np.nan_to_num(imb))
        with np.errstate(invalid="ignore", divide="ignore"):
            basis = np.log(c[:, j]) - np.log(spot["c"])
        basis[~np.isfinite(spot["c"])] = np.nan
        extra[sl, 16] = clip5(roll_z(basis, med=True))
        extra[sl, 17] = clip5(roll_z(pd.Series(basis).diff().to_numpy()))
        extra[sl, 18] = clip5(roll_z(pd.Series(basis).diff(5).to_numpy()))
    np.save(path, extra)
    win = (ts >= START) & (ts < END)
    say("  feature scale on the test window (mean |value|):")
    for col, name in enumerate(EXTRA_NAMES):
        block = np.concatenate([extra[j * T:(j + 1) * T][win, col] for j in range(3)])
        say(f"    {name:<12} {np.abs(block).mean():.3f}")
    say(f"cached {path.name} · {time.time() - t0:.0f}s")


def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 5.0, iters: int = 8) -> np.ndarray:
    """Same penalised logistic fit as the lab, accumulated in chunks so the full matrix stays float32."""
    n, d = X.shape
    w = np.zeros(d + 1, np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    reg = l2 * np.eye(d + 1)
    for _ in range(iters):
        grad = np.zeros(d + 1)
        hess = np.zeros((d + 1, d + 1))
        for s in range(0, n, 250_000):
            xb = np.ascontiguousarray(X[s:s + 250_000], dtype=np.float64)
            lin = np.clip(xb @ w[:-1] + w[-1], -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-lin))
            r = p - y[s:s + 250_000]
            ww = p * (1.0 - p)
            grad[:-1] += xb.T @ r
            grad[-1] += float(r.sum())
            xw = xb * ww[:, None]
            hess[:-1, :-1] += xb.T @ xw
            cross = np.asarray(xw.sum(axis=0)).reshape(-1)
            hess[:-1, -1] += cross
            hess[-1, :-1] += cross
            hess[-1, -1] += float(ww.sum())
        w -= np.linalg.solve(hess + reg, grad + l2 * w)
    return w


def fit_boost(X: np.ndarray, y: np.ndarray, seed: int, trees: int = BOOST_TREES):
    """Shallow gradient-boosted trees. The lab never tried a model of this kind."""
    rng = np.random.default_rng(seed)
    if len(X) > BOOST_CAP:
        take = np.sort(rng.choice(len(X), BOOST_CAP, replace=False))
        X, y = X[take], y[take]
    n, d = X.shape
    edges, B = [], np.empty((n, d), np.uint8)
    for k in range(d):
        e = np.unique(np.quantile(X[:, k], np.linspace(0, 1, 33)[1:-1]))
        edges.append(e.astype(np.float32))
        B[:, k] = np.searchsorted(e, X[:, k]).astype(np.uint8)
    p0 = float(np.clip(y.mean(), 1e-4, 1 - 1e-4))
    F = np.full(n, np.log(p0 / (1 - p0)))
    forest = []
    t0 = time.time()
    for t in range(trees):
        p = 1.0 / (1.0 + np.exp(-np.clip(F, -30, 30)))
        forest.append(_tree(B, p - y, np.clip(p * (1 - p), 1e-4, None), depth=3, min_leaf=800))
        F += 0.1 * _predict_tree(forest[-1], B)
        if t == 0 or (t + 1) % 10 == 0:
            say(f"      tree {t + 1}/{trees} · {time.time() - t0:.0f}s")
    return {"edges": edges, "forest": forest, "base": float(F.mean() * 0 + np.log(p0 / (1 - p0)))}


def _tree(B: np.ndarray, g: np.ndarray, h: np.ndarray, depth: int, min_leaf: int):
    nodes: list = []

    def rec(rows: np.ndarray, left: int):
        nid = len(nodes)
        nodes.append(None)
        if len(rows) < 2 * min_leaf or left == 0:
            nodes[nid] = (-1, 0, -1, -1, _leaf(g[rows], h[rows]))
            return nid
        gg, hh = g[rows], h[rows]
        sum_g, sum_h = float(gg.sum()), float(hh.sum())
        best = None
        for k in range(B.shape[1]):
            bk = B[rows, k].astype(np.int32)
            nb = int(bk.max()) + 1
            if nb < 2:
                continue
            cnt = np.bincount(bk, minlength=nb)
            gs = np.bincount(bk, weights=gg, minlength=nb)
            hs = np.bincount(bk, weights=hh, minlength=nb)
            cl, gl, hl = np.cumsum(cnt)[:-1], np.cumsum(gs)[:-1], np.cumsum(hs)[:-1]
            nl, nr = cl, int(cnt.sum()) - cl
            hr = sum_h - hl
            ok = (nl >= min_leaf) & (nr >= min_leaf) & (hl > 1e-6) & (hr > 1e-6)
            if not np.any(ok):
                continue
            gain = np.full(nb - 1, -np.inf)
            gr = sum_g - gl
            gain[ok] = gl[ok] ** 2 / hl[ok] + gr[ok] ** 2 / hr[ok] - (sum_g ** 2) / sum_h
            bi = int(np.argmax(gain))
            if best is None or gain[bi] > best[0]:
                best = (float(gain[bi]), k, bi)
        if best is None or best[0] <= 0:
            nodes[nid] = (-1, 0, -1, -1, _leaf(gg, hh))
            return nid
        _, k, bi = best
        go = B[rows, k] <= bi
        left_id = rec(rows[go], left - 1)
        right_id = rec(rows[~go], left - 1)
        nodes[nid] = (k, bi, left_id, right_id, 0.0)
        return nid

    rec(np.arange(len(g)), depth)
    return nodes


def _leaf(g: np.ndarray, h: np.ndarray) -> float:
    sh = float(np.sum(h))
    return float(-np.sum(g) / sh) if sh > 0 else 0.0


def _predict_tree(nodes, B: np.ndarray) -> np.ndarray:
    out = np.zeros(len(B), np.float64)
    stack = [(0, np.arange(len(B)))]
    while stack:
        nid, rows = stack.pop()
        if len(rows) == 0:
            continue
        feat, thr, left, right, val = nodes[nid]
        if feat < 0:
            out[rows] = val
            continue
        go = B[rows, feat] <= thr
        stack.append((left, rows[go]))
        stack.append((right, rows[~go]))
    return out


def score_model(kind: str, model, X: np.ndarray) -> np.ndarray:
    if kind == "logit":
        w = model
        return (X @ w[:-1].astype(np.float32) + np.float32(w[-1])).astype(np.float32)
    if kind == "bins":
        return lab._bins_score(model, X)
    if kind == "net":
        return lab._mlp_score(model, X)
    edges, out = model["edges"], np.full(len(X), model["base"], np.float64)
    B = np.empty((len(X), len(edges)), np.uint8)
    for k, e in enumerate(edges):
        B[:, k] = np.searchsorted(e, X[:, k]).astype(np.uint8)
    for nodes in model["forest"]:
        out += 0.1 * _predict_tree(nodes, B)
    return out.astype(np.float32)


def frames(G: dict, j: int, hold: int, delay: int):
    key = (j, hold, delay)
    if key not in G["_frames"]:
        o, c, present = G["o"][:, j], G["c"][:, j], G["present"][:, j]
        T = len(c)
        cs = np.concatenate([[0], np.cumsum(present)])
        ok, diff = np.zeros(T, bool), np.zeros(T)
        i = np.arange(lab.LOOKBACK, T - hold - delay)
        ok[i] = (cs[i + hold + delay + 1] - cs[i - lab.LOOKBACK]) == (lab.LOOKBACK + hold + delay + 1)
        diff[i] = c[i + hold + delay] - o[i + 1 + delay]
        G["_frames"][key] = (ok, diff)
    return G["_frames"][key]


def outcome(G: dict, sig: np.ndarray, j: int, hold: int, delay: int = 0):
    ok, diff = frames(G, j, hold, delay)
    idx = rv.thin(np.flatnonzero((sig != 0) & ok), hold)
    move = diff[idx] * sig[idx]
    keep = move != 0
    return idx[keep], move[keep] > 0


def auc_of(score: np.ndarray, up: np.ndarray) -> float | None:
    n_pos = int(up.sum())
    n_neg = len(up) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    return float((ranks[up].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired(day_a, win_a, day_b, win_b, n_days: int) -> dict | None:
    if len(win_a) == 0 or len(win_b) == 0:
        return None
    nd_a = np.bincount(day_a, minlength=n_days).astype(float)
    wd_a = np.bincount(day_a, weights=win_a.astype(float), minlength=n_days)
    nd_b = np.bincount(day_b, minlength=n_days).astype(float)
    wd_b = np.bincount(day_b, weights=win_b.astype(float), minlength=n_days)
    m = (nd_a >= 10) & (nd_b >= 10)
    if int(m.sum()) < 20:
        return None
    d = wd_a[m] / nd_a[m] - wd_b[m] / nd_b[m]
    w = np.minimum(nd_a[m], nd_b[m])
    avg = float(np.average(d, weights=w))
    var = float(np.average((d - avg) ** 2, weights=w))
    neff = float((w.sum() ** 2) / np.square(w).sum())
    se = (var / neff) ** 0.5
    return {"delta_pp": round(100 * avg, 2), "lo": round(100 * (avg - 1.96 * se), 2),
            "hi": round(100 * (avg + 1.96 * se), 2), "days": int(m.sum())}


def assemble(base, extra, rows: np.ndarray, cols: list[int]) -> np.ndarray:
    xb = np.ascontiguousarray(base[rows], dtype=np.float32)
    if not cols:
        return xb
    return np.ascontiguousarray(np.hstack([xb, extra[rows][:, cols]]), dtype=np.float32)


def load_grid() -> dict:
    z = np.load(CACHE / "grid.npz")
    G = {k: z[k] for k in ("ts", "day", "o", "c", "present")}
    G["_frames"] = {}
    G["day"] = G["day"].astype(np.int32)
    return G


def check_tickets(G: dict) -> None:
    sigs = np.load(CACHE / "prod_sigs.npz")
    s = sigs["z120_snap3.0"][:, 0]
    a_idx, a_win = rv.tickets({"o": G["o"], "c": G["c"], "present": G["present"], "_lab": {}}, s, 0, 5)
    b_idx, b_win = outcome(G, s, 0, 5, 0)
    if not (np.array_equal(a_idx, b_idx) and np.array_equal(a_win, b_win)):
        raise SystemExit("ticket check failed against the audited scorer")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 6)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.normal(size=3000) > 0).astype(np.float64)
    if not np.allclose(fit_logit(X, y), lab._fit_logit(X, y), atol=1e-4):
        raise SystemExit("logistic fit does not match the lab")
    sc = score_model("boost", fit_boost(X, y, seed=1, trees=8), X)
    if auc_of(sc, y.astype(bool)) < 0.8:
        raise SystemExit("boosted trees failed the synthetic check")
    say("checks passed: tickets match the audited scorer, logistic fit matches the lab, trees separate a synthetic set")


def run(smoke: bool = False) -> None:
    t_all = time.time()
    build_features()
    G = load_grid()
    check_tickets(G)
    base = np.load(CACHE / "X_base.npy", mmap_mode="r")
    extra = np.load(CACHE / "X_extra.npy", mmap_mode="r")
    ts, day = G["ts"], G["day"]
    T = len(ts)
    in_win = (ts >= START) & (ts < END)
    days = np.unique(day[in_win])
    folds = np.array_split(days, FOLDS)
    n_days = int(day.max()) + 2
    say(f"window {datetime.fromtimestamp(START, timezone.utc):%Y-%m-%d} → "
        f"{datetime.fromtimestamp(END - 1, timezone.utc):%Y-%m-%d} · {len(days)} days · {FOLDS} folds")
    for i, f in enumerate(folds):
        a = datetime.fromtimestamp(int(ts[np.searchsorted(day, int(f[0]))]), timezone.utc)
        b = datetime.fromtimestamp(int(ts[np.searchsorted(day, int(f[-1]))]), timezone.utc)
        say(f"  fold {i}: {a:%Y-%m-%d} → {b:%Y-%m-%d} ({len(f)} days)")

    banned_for = []
    test_for = []
    for f in folds:
        ban = np.zeros(n_days, bool)
        ban[f] = True
        d0, d1 = int(f[0]), int(f[-1])
        if d0 > 0:
            ban[d0 - 1] = True
        ban[min(d1 + 1, n_days - 1)] = True
        banned_for.append(ban)
        test_for.append(np.isin(day, f))

    # 5-minute logistic first, so the pre-specified comparison is done even if a later model is slow.
    specs = [("logit", g, 5) for g in GROUPS]
    specs += [("boost", g, 5) for g in ("base", "volume")]
    specs += [(m, g, 5) for m in ("bins", "net") for g in GROUPS]
    specs += [(m, g, 10) for m in ("logit", "bins", "net") for g in GROUPS]
    specs += [("boost", g, 10) for g in ("base", "volume")]
    specs += [("logit", g, 15) for g in GROUPS]
    if smoke:
        specs = [("logit", "base", 5), ("logit", "volume", 5)]
        say("smoke: one fold only, logistic model, base and base+cross+volume")

    results = []
    kept = {}  # (model, group, hold, cutoff, delay) -> (day, win) for the base comparison
    prod_before = {name: sha(ROOT / name) for name in rv_prod()}

    for model_name, group, hold in specs:
        t0 = time.time()
        cols = GROUPS[group]
        Y = np.zeros((3, T), np.int8)
        for j in range(3):
            ok, diff = frames(G, j, hold, 0)
            Y[j] = np.where(ok, np.sign(diff), 0).astype(np.int8)
        sigs = {name: np.zeros((T, 3), np.int8) for name, _ in CUTS}
        auc_s, auc_y = [], []
        train_n = []
        use_folds = folds[:1] if smoke else folds
        for fi in range(len(use_folds)):
            train_m = in_win & ~banned_for[fi][day]
            rows, ys = [], []
            for j in range(3):
                ix = np.flatnonzero(train_m & (Y[j] != 0))
                rows.append(ix + j * T)
                ys.append((Y[j, ix] > 0).astype(np.float64))
            rix = np.concatenate(rows)
            yy = np.concatenate(ys)
            train_n.append(int(len(yy)))
            Xtr = assemble(base, extra, rix, cols)
            fitted = fit_one(model_name, Xtr, yy, seed=11 + fi)
            sc_tr = score_model(model_name, fitted, Xtr)
            med = float(np.median(sc_tr))
            adev = np.abs(sc_tr - med)
            thrs = {name: float(np.quantile(adev, q)) for name, q in CUTS}
            del Xtr, sc_tr, adev
            idx = np.flatnonzero(test_for[fi])
            for j in range(3):
                Xte = assemble(base, extra, idx + j * T, cols)
                centered = score_model(model_name, fitted, Xte) - np.float32(med)
                direction = np.sign(centered).astype(np.int8)
                for name, _q in CUTS:
                    picked = np.abs(centered) >= thrs[name]
                    sigs[name][idx, j] = np.where(picked, direction, 0).astype(np.int8)
                dec = Y[j, idx] != 0
                auc_s.append(centered[dec])
                auc_y.append(Y[j, idx][dec] > 0)
            del fitted
            say(f"    fold {fi} trained on {train_n[-1]:,} rows · {time.time() - t0:.0f}s")
        auc = auc_of(np.concatenate(auc_s), np.concatenate(auc_y))
        delays = (0, 1) if group == "basis" and not smoke else (0,)
        for delay in delays:
            for cut, _q in CUTS:
                days_l, wins_l = [], []
                for j in range(3):
                    ix, win = outcome(G, sigs[cut][:, j], j, hold, delay)
                    if smoke:
                        m = test_for[0][ix]
                        ix, win = ix[m], win[m]
                    days_l.append(day[ix])
                    wins_l.append(win)
                dd, ww = np.concatenate(days_l), np.concatenate(wins_l)
                st = rv.rate(dd, ww)
                rec = {
                    "model": model_name, "group": group, "horizon_m": hold, "cutoff": cut,
                    "entry": "delay1" if delay else "now", "train_rows": train_n,
                    "auc": None if auc is None else round(auc, 4), **st,
                }
                key = (model_name, group, hold, cut, delay)
                if group == "base" and delay == 0:
                    kept[("base",) + key[0:1] + key[2:]] = (dd, ww)
                base_key = ("base", model_name, hold, cut, 0)
                if group != "base" and delay == 0 and base_key in kept:
                    bday, bwin = kept[base_key]
                    delta = paired(dd, ww, bday, bwin, n_days)
                    if delta:
                        rec["versus_base"] = delta
                results.append(rec)
                if cut == "top5":
                    extra_d = ""
                    if "versus_base" in rec:
                        dlt = rec["versus_base"]
                        extra_d = f"  vs base {dlt['delta_pp']:+.2f}pp [{dlt['lo']:+.2f}, {dlt['hi']:+.2f}]"
                    tag = " delay1" if delay else ""
                    say(f"  {model_name:<6} {group:<7} {hold:>2}m {cut}{tag:<8} {rv.fmt(st)}  auc {rec['auc']}{extra_d}")
        say(f"  done {model_name} {group} {hold}m · {time.time() - t0:.0f}s")
        _dump(results, prod_before, smoke, time.time() - t_all)

    prod_after = {name: sha(ROOT / name) for name in rv_prod()}
    same = prod_before == prod_after
    _dump(results, prod_before, smoke, time.time() - t_all, prod_same=same)
    say(f"\nwrote {OUT.name} · production files unchanged: {same} · {time.time() - t_all:.0f}s")
    _headline(results)


def fit_one(kind: str, X: np.ndarray, y: np.ndarray, seed: int):
    if kind == "logit":
        return fit_logit(X, y)
    if kind == "bins":
        return lab._fit_bins(X, y)
    if kind == "net":
        if len(X) > NET_CAP:
            rng = np.random.default_rng(seed)
            take = np.sort(rng.choice(len(X), NET_CAP, replace=False))
            X, y = X[take], y[take]
        return lab._fit_mlp(X, y)
    return fit_boost(X, y, seed)


def rv_prod() -> tuple[str, ...]:
    return (
        "ft_forward_rules_crypto_60s.json",
        "ft_forward_rules_crypto_60s.v1.json",
        ".ot_lab_data/frozen_crypto_60s.pkl",
        "ft_rule_runner.py",
        "ot_demo_trader.py",
        "ft_forward_test.py",
    )


def _dump(results, hashes, smoke, elapsed, prod_same=True) -> None:
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(elapsed),
        "smoke": smoke,
        "window": {"start": "2025-08-21", "end": "2026-12-03",
                   "why": "Olymp's own price feed. Stored bars before 21 Aug 2025 match the exchange candles."},
        "protocol": {"folds": FOLDS, "embargo_days": 1, "payout_pct": 80.0,
                     "breakeven_pct": round(100 / 1.8, 2),
                     "net_row_cap": NET_CAP, "boost": {"trees": BOOST_TREES, "depth": 3, "rows": BOOST_CAP}},
        "primary": PRIMARY,
        "extra_features": {"cross": CROSS_NAMES, "volume": VOLUME_NAMES, "basis": BASIS_NAMES},
        "prod_hashes": hashes, "prod_unchanged": prod_same,
        "results": results,
    }, indent=1), encoding="utf-8")


def _headline(results) -> None:
    def find(model, group, hold, cut, entry="now"):
        return next((r for r in results if r["model"] == model and r["group"] == group
                     and r["horizon_m"] == hold and r["cutoff"] == cut and r["entry"] == entry), None)
    a = find("logit", "volume", 5, "top5")
    b = find("logit", "base", 5, "top5")
    if not a or not b or not a.get("n") or not b.get("n"):
        return
    say("\nHEADLINE (set before the run): logistic, 5-minute, top 5%")
    say(f"  lab features only              {rv.fmt(b)}")
    say(f"  plus other coins and volume    {rv.fmt(a)}")
    if "versus_base" in a:
        d = a["versus_base"]
        say(f"  day-by-day difference          {d['delta_pp']:+.2f} percentage points "
            f"[{d['lo']:+.2f}, {d['hi']:+.2f}] over {d['days']} days")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "features":
        build_features()
    elif cmd == "smoke":
        run(smoke=True)
    elif cmd == "run":
        run(False)
    else:
        say(__doc__)
