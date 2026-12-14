# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Sandbox rules for the three crypto pairs. Does not place trades and does not
edit the locked production list or the frozen production models.

The families below were written down before any of their results were read.
A rule is allowed a look at the holdout only after it clears discovery and
validation. The older block of bars (before the lab's first day) and the days
after the freeze are exams, not a place to go fishing.

  .venv/bin/python ft_sandbox.py
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "ft_sandbox_crypto.json"
PAYOUT = 80.0
BE = lab.breakeven(PAYOUT)
BE_PCT = 100 * BE
# Gates, fixed before the run. Discovery is stricter than a 20-in-N chance
# bar would be for a search this size, so a pass is not a coin-flip survivor.
MIN_N_DISC, MIN_N_VAL, MIN_N_HOLD, MIN_N_BACK = 300, 100, 200, 200
Z_DISC, Z_VAL, Z_HOLD = 2.5, 1.645, 2.0
EXPIRY_MIN = {"Bitcoin": 5, "ETHUSD": 5, "LTCUSD": 1}  # platform minimum, minutes
HORIZONS = (1, 5, 10, 15)  # minutes, which is also the bar count on 1m data
LEAD_K = (5, 15, 60)
SPREAD_N = (60, 240)
AGREE_K = (2, 3, 4)
AGREE_EXP = (5, 10)
SESSIONS = (("asia", 0, 8), ("london", 8, 16), ("ny", 16, 24))
SESSION_BASES = ("z120_snap3.0", "donch_break_240", "ml_net_5m_top5", "ml_bins_5m_top5")
SESSION_EXP = (5, 10)
NEW_FILTERS = ("all", "adx_hi", "vol_hi")
PC_KINDS = ("logit", "bins", "net")
PC_HOLDS = (5, 10)
PC_QUANTS = (("top5", 0.95), ("top1", 0.99))
PROD_FILES = (
    "ft_forward_rules_crypto_60s.json",
    "ft_forward_rules_crypto_60s.v1.json",
    ".ot_lab_data/frozen_crypto_60s.pkl",
    "ft_rule_runner.py",
    "ot_demo_trader.py",
    "ft_forward_test.py",
)


def _say(msg: str) -> None:
    print(msg, flush=True)


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _ev(wr_pct: float) -> float:
    wr = wr_pct / 100.0
    return wr * PAYOUT / 100.0 - (1.0 - wr)


def _impulse(close: np.ndarray, atr: np.ndarray, k: int) -> np.ndarray:
    d = np.zeros(len(close))
    d[k:] = close[k:] - close[:-k]
    scale = atr * math.sqrt(k)
    z = np.zeros(len(close))
    good = np.isfinite(scale) & (scale > 0)
    z[good] = d[good] / scale[good]
    return z


def _rolling_z(x: np.ndarray, n: int) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    sd = s.rolling(n).std()
    z = (s - s.rolling(n).mean()) / sd.where(sd > 0)
    return np.nan_to_num(z.to_numpy(), nan=0.0, posinf=0.0, neginf=0.0)


def _agree(arrs: list[np.ndarray], k: int) -> np.ndarray:
    s = np.stack([np.asarray(a) for a in arrs])
    pos, neg = (s > 0).sum(0), (s < 0).sum(0)
    out = np.zeros(s.shape[1], np.int8)
    out[(pos >= k) & (neg == 0)] = 1
    out[(neg >= k) & (pos == 0)] = -1
    return out


def _labels(j: int, hold: int) -> tuple[np.ndarray, np.ndarray]:
    """Same ticket as the lab: signal on bar i, enter at the next open, settle H bars later."""
    g = lab._G
    o, c, present = g["o"][:, j], g["c"][:, j], g["present"][:, j]
    t = len(c)
    cs = np.concatenate([[0], np.cumsum(present)])
    ok, diff = np.zeros(t, bool), np.zeros(t)
    lo, hi = lab.LOOKBACK, t - hold
    i = np.arange(lo, hi)
    ok[i] = (cs[i + hold + 1] - cs[i - lab.LOOKBACK]) == (lab.LOOKBACK + hold + 1)
    diff[i] = c[i + hold] - o[i + 1]
    return ok, diff


def _window(n_day: np.ndarray, w_day: np.ndarray, sl: slice, n_cal: int) -> dict:
    n = n_day[sl].astype(np.float64)
    w = w_day[sl].astype(np.float64)
    tn, tw = float(n.sum()), float(w.sum())
    wr = 100.0 * tw / tn if tn else 0.0
    z = float(np.asarray(lab.robust_z(w, n)[1]).reshape(-1)[0]) if tn else 0.0
    return {
        "n": int(tn),
        "wins": int(tw),
        "wr": round(wr, 2),
        "z": round(z, 2),
        "per_day": round(tn / n_cal, 2) if n_cal else 0.0,
        "ev_per_1": round(_ev(wr), 4) if tn else None,
    }


def _disc_ok(d: dict) -> bool:
    return d["n"] >= MIN_N_DISC and d["wr"] >= BE_PCT and d["z"] >= Z_DISC


def _val_ok(d: dict) -> bool:
    return d["n"] >= MIN_N_VAL and d["wr"] >= BE_PCT and d["z"] >= Z_VAL


def _hold_ok(d: dict) -> bool:
    return d["n"] >= MIN_N_HOLD and d["wr"] >= BE_PCT and d["z"] >= Z_HOLD


def _live() -> dict:
    path = ROOT / "ft_rule_runner_crypto.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    starts = [i for i, r in enumerate(rows) if r.get("event") == "start" and r.get("mode") == "demo"]
    sess = rows[starts[-1]:]
    sigs = [r for r in sess if r.get("event") == "signal"]
    res = {r["jid"]: r for r in sess if r.get("event") == "result"}
    mod = {r["jid"]: r for r in sess if r.get("event") == "model"}
    placed = [s for s in sigs if s.get("placed")]
    done = [s for s in placed if s["jid"] in res]
    wins = [s for s in done if res[s["jid"]]["result"] == "win"]
    losses = [s for s in done if res[s["jid"]]["result"] == "loss"]
    net = sum(float(res[s["jid"]].get("balance_change") or 0) for s in done)
    by_rule: dict[str, list] = {}
    for s in placed:
        rec = by_rule.setdefault(s["rule"], [0, 0, 0, 0.0])
        if s["jid"] not in res:
            rec[2] += 1
            continue
        rr = res[s["jid"]]
        rec[0] += rr["result"] == "win"
        rec[1] += rr["result"] == "loss"
        rec[3] += float(rr.get("balance_change") or 0)
    by_pair: dict[str, list] = {}
    for s in done:
        rec = by_pair.setdefault(s["pair"], [0, 0, 0.0])
        rr = res[s["jid"]]
        rec[0] += rr["result"] == "win"
        rec[1] += rr["result"] == "loss"
        rec[2] += float(rr.get("balance_change") or 0)
    both = [s for s in done if mod.get(s["jid"], {}).get("model") in ("win", "loss")]
    pays = [float(res[s["jid"]]["payout"]) for s in wins if res[s["jid"]].get("payout") is not None]
    log = ROOT / "ft_rule_runner_crypto.log"
    tail = log.read_text(encoding="utf-8", errors="replace")
    tail = tail[tail.rfind("Rule runner · CRYPTO"):]
    return {
        "from_utc": sess[0]["ts_utc"],
        "rules": sess[0].get("rules"),
        "signals": len(sigs),
        "placed": len(placed),
        "open": len(placed) - len(done),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(100 * len(wins) / len(done), 2) if done else None,
        "net_settled": round(net, 2),
        "win_payout_min": min(pays) if pays else None,
        "skips": {
            "payout": sum(s.get("skip") == "payout" for s in sigs),
            "open_limit": sum(s.get("skip") == "open_limit" for s in sigs),
        },
        "by_pair": {k: {"w": v[0], "l": v[1], "net": round(v[2], 2)} for k, v in sorted(by_pair.items())},
        "by_rule": {
            k: {"w": v[0], "l": v[1], "open": v[2], "net": round(v[3], 2)}
            for k, v in sorted(by_rule.items(), key=lambda kv: -(kv[1][0] + kv[1][1]))
        },
        "bar_model_agree": f"{sum(res[s['jid']]['result'] == mod[s['jid']]['model'] for s in both)}/{len(both)}",
        "reconnect_lines_in_log": tail.count("reconnect"),
    }


def main() -> None:
    t0 = time.time()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    hashes = {name: _sha(ROOT / name) for name in PROD_FILES}
    _say("Sandbox only. Production rules, frozen models, and the running DEMO bot are not written.")

    g = lab.load_grid(60, None, 86400, "crypto")
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    pairs = [p.replace("_OTC", "") for p in g["pairs"]]
    if pairs != ["Bitcoin", "ETHUSD", "LTCUSD"]:
        raise SystemExit(f"expected the three cryptos, found {pairs}")
    d_start = int(g["day"][np.searchsorted(g["ts"], frozen["data_start_ts"])])
    d1 = int(g["day"][np.searchsorted(g["ts"], frozen["discovery_end_ts"])])
    d_freeze = int(g["day"][np.searchsorted(g["ts"], frozen["freeze_ts"])])
    d2 = d1 + 51
    if d1 - d_start != 100 or (d_freeze + 1) - d2 != 50:
        raise SystemExit(
            f"split does not match the lab that locked production "
            f"(disc {d1 - d_start} days, hold {(d_freeze + 1) - d2} days)"
        )
    d = int(g["day"].max()) + 1
    sl = {
        "back": (slice(0, d_start), d_start),
        "disc": (slice(d_start, d1), d1 - d_start),
        "val": (slice(d1, d2), d2 - d1),
        "hold": (slice(d2, d_freeze + 1), d_freeze + 1 - d2),
        "forward": (slice(d_freeze + 1, d), d - (d_freeze + 1)),
    }
    g.update({
        "D": d, "d1": d1, "d2": d2, "horizons": lab.HORIZONS_BY_SIZE[60],
        "xfeat": lab.cross_pair_features(g),
    })
    g["ml_h"] = sorted({0, min(3, len(g["horizons"]) - 1), min(4, len(g["horizons"]) - 1), min(6, len(g["horizons"]) - 1)})

    def stamp(day_i: int) -> str:
        k = int(np.searchsorted(g["day"], day_i, side="left"))
        k = min(k, len(g["ts"]) - 1)
        return datetime.fromtimestamp(int(g["ts"][k]), timezone.utc).strftime("%Y-%m-%d")

    _say(
        f"data {stamp(0)} → {stamp(int(g['day'][-1]))} · back {sl['back'][1]}d · "
        f"discovery {stamp(d_start)} ({sl['disc'][1]}d) · validation {stamp(d1)} ({sl['val'][1]}d) · "
        f"holdout {stamp(d2)} ({sl['hold'][1]}d) · forward {stamp(d_freeze + 1)} ({sl['forward'][1]}d)"
    )

    _say("features and the frozen production models…")
    parts = [lab._feature_worker(j) for j in range(3)]
    if parts[0][1] != frozen["features"]:
        raise SystemExit("feature list changed — refusing to score against the production models")
    x_all = np.concatenate([p[2] for p in parts])
    scores, thr = {}, {}
    for name, m in frozen["models"].items():
        sc = lab._ml_raw_score(m["kind"], m["params"], x_all) - np.float32(m["median"])
        scores[name] = sc.reshape(3, len(g["ts"])).T.astype(np.float32)
        thr[name] = m["thr"]
    g["ml_scores"], g["ml_thr"] = scores, thr

    # Per-coin models. Fit on that coin's discovery rows only; thresholds from those rows only.
    _say("per-coin models, discovery rows only…")
    disc_bars = (g["day"] >= d_start) & (g["day"] < d1)
    pc: dict[int, dict[str, np.ndarray]] = {j: {} for j in range(3)}
    pc_names: list[str] = []
    for j, coin in enumerate(pairs):
        xj = parts[j][2]
        for hold in PC_HOLDS:
            ok, diff = _labels(j, hold)
            rows = np.flatnonzero(disc_bars & ok & (diff != 0))
            y = (diff[rows] > 0).astype(np.float64)
            _say(f"  {coin} {hold}m · {len(rows)} discovery tickets")
            fits = {
                "logit": lab._fit_logit(xj[rows], y),
                "bins": lab._fit_bins(xj[rows], y),
                "net": lab._fit_mlp(xj[rows], y),
            }
            for kind, params in fits.items():
                train = lab._ml_raw_score(kind, params, xj[rows])
                med = float(np.median(train))
                centered = train - med
                full = lab._ml_raw_score(kind, params, xj) - np.float32(med)
                for label, q in PC_QUANTS:
                    cut = float(np.quantile(np.abs(centered), q))
                    pc[j][f"pc_{kind}_{hold}m_{label}_{coin}"] = lab._sig(full > cut, full < -cut)
        pc_names.extend(pc[j])

    j_btc, j_eth, j_ltc = 0, 1, 2
    ind_btc = lab.pair_indicators(j_btc)
    btc_close = ind_btc["c"].to_numpy(dtype=float)
    btc_atr = ind_btc["atr"].to_numpy(dtype=float)
    lead = {k: lab._sig(_impulse(btc_close, btc_atr, k) > 1.0, _impulse(btc_close, btc_atr, k) < -1.0) for k in LEAD_K}
    logc = np.log(g["c"])
    spread = {
        (j_eth, n): lab._sig(_rolling_z(logc[:, j_eth] - logc[:, j_btc], n) < -2.0, _rolling_z(logc[:, j_eth] - logc[:, j_btc], n) > 2.0)
        for n in SPREAD_N
    }
    spread.update({
        (j_ltc, n): lab._sig(_rolling_z(logc[:, j_ltc] - logc[:, j_btc], n) < -2.0, _rolling_z(logc[:, j_ltc] - logc[:, j_btc], n) > 2.0)
        for n in SPREAD_N
    })
    hour = (g["ts"] % 86400) // 3600
    sess_mask = {name: (hour >= lo) & (hour < hi) for name, lo, hi in SESSIONS}

    def spec(family: str, name: str, inv: int, filt: str, expiry: int, group: str, idxs: tuple[int, ...]) -> dict:
        return {
            "family": family, "name": name, "inv": inv, "filt": filt, "expiry": expiry,
            "group": group, "pairs": idxs,
            "id": f"{name}{'~inv' if inv else ''}|{filt}|{expiry}m|{group}",
            "tradable": expiry >= max(EXPIRY_MIN[pairs[i]] for i in idxs),
        }

    specs: list[dict] = []
    for k in LEAD_K:
        name = f"btc_lead_{k}"
        for inv in (0, 1):
            for filt in NEW_FILTERS:
                for expiry in (5, 10, 15):
                    for group, idxs in (("ETHUSD", (j_eth,)), ("LTCUSD", (j_ltc,)), ("ALL", (j_eth, j_ltc))):
                        specs.append(spec("btc_lead", name, inv, filt, expiry, group, idxs))
                specs.append(spec("btc_lead", name, inv, filt, 1, "LTCUSD", (j_ltc,)))
    for alt, coin in ((j_eth, "ETHUSD"), (j_ltc, "LTCUSD")):
        for n in SPREAD_N:
            name = f"{'eth' if alt == j_eth else 'ltc'}_btc_z{n}"
            for inv in (0, 1):
                for filt in NEW_FILTERS:
                    for expiry in (5, 10, 15):
                        specs.append(spec("spread_snap", name, inv, filt, expiry, coin, (alt,)))
                    if coin == "LTCUSD":
                        specs.append(spec("spread_snap", name, inv, filt, 1, coin, (alt,)))
    for inv in (0, 1):
        for filt in NEW_FILTERS:
            for expiry in (5, 10, 15):
                for group, idxs in (
                    ("ETHUSD", (j_eth,)), ("LTCUSD", (j_ltc,)), ("ALL", (j_eth, j_ltc))
                ):
                    specs.append(spec("diverge", "toward_btc_15", inv, filt, expiry, group, idxs))
    for k in AGREE_K:
        for inv in (0, 1):
            for expiry in AGREE_EXP:
                for group, idxs in (
                    ("Bitcoin", (j_btc,)), ("ETHUSD", (j_eth,)), ("LTCUSD", (j_ltc,)), ("ALL", (j_btc, j_eth, j_ltc))
                ):
                    specs.append(spec("confluence", f"agree{k}", inv, "all", expiry, group, idxs))
    for sess, _, _ in SESSIONS:
        for base in SESSION_BASES:
            for inv in (0, 1):
                for expiry in SESSION_EXP:
                    for group, idxs in (
                        ("Bitcoin", (j_btc,)), ("ETHUSD", (j_eth,)), ("LTCUSD", (j_ltc,)), ("ALL", (0, 1, 2))
                    ):
                        specs.append(spec("session", f"{base}__{sess}", inv, "all", expiry, group, idxs))
    for name in pc_names:
        coin = name.rsplit("_", 1)[-1]
        hold = int(name.split("_")[2].removesuffix("m"))
        for inv in (0, 1):
            for filt in NEW_FILTERS:
                specs.append(spec("per_coin", name, inv, filt, hold, coin, (pairs.index(coin),)))
    if len({s["id"] for s in specs}) != len(specs):
        raise SystemExit("two sandbox specs share an id")
    kept = [s for s in specs if s["tradable"]]
    _say(f"{len(specs)} specs declared, {len(kept)} tradable on the platform · scoring those")

    reg = json.loads((ROOT / "ft_forward_rules_crypto_60s.json").read_text(encoding="utf-8"))
    prod = []
    for r in reg["rules"]:
        rule, filt, expiry, group = r["id"].split("|")
        inv = rule.endswith("~inv")
        name = rule.removesuffix("~inv")
        expiry_m = int(expiry.removesuffix("m"))
        idxs = tuple(range(3)) if group == "ALL" else (pairs.index(group),)
        prod.append({**spec("prod", name, int(inv), filt, expiry_m, group, idxs), "locked": r})

    names = list(dict.fromkeys(
        [s["name"] for s in kept] + [p["name"] for p in prod]
        + ["mom_15", "z120_snap3.0", "donch_break_240", "ml_net_5m_top5"]
    ))
    g["horizons"] = HORIZONS
    acc = {s["id"]: [np.zeros(d, np.int32), np.zeros(d, np.int32)] for s in kept + prod}
    ind_cache = {j_btc: ind_btc}

    def indicators(j: int) -> dict:
        if j not in ind_cache:
            ind_cache[j] = lab.pair_indicators(j)
        return ind_cache[j]

    for j in range(3):
        t_j = time.time()
        base = lab.pair_signals(j, indicators(j))
        extra: dict[str, np.ndarray] = {}
        for k in LEAD_K:
            extra[f"btc_lead_{k}"] = np.zeros(len(g["ts"]), np.int8) if j == j_btc else lead[k]
        for n in SPREAD_N:
            extra[f"eth_btc_z{n}"] = spread[(j_eth, n)] if j == j_eth else np.zeros(len(g["ts"]), np.int8)
            extra[f"ltc_btc_z{n}"] = spread[(j_ltc, n)] if j == j_ltc else np.zeros(len(g["ts"]), np.int8)
        if j == j_btc:
            extra["toward_btc_15"] = np.zeros(len(g["ts"]), np.int8)
        else:
            b = np.sign(_impulse(btc_close, np.ones_like(btc_close), 15))
            a = np.sign(_impulse(g["c"][:, j], np.ones(len(g["ts"])), 15))
            # _impulse with atr=1 is the raw move; sign is what we want. Zero the warmup.
            b[:15] = 0
            a[:15] = 0
            sig = np.zeros(len(g["ts"]), np.int8)
            differ = (a != 0) & (b != 0) & (a != b)
            sig[differ] = b[differ].astype(np.int8)
            extra["toward_btc_15"] = sig
        votes = [base[k] for k in ("mom_15", "z120_snap3.0", "donch_break_240", "ml_net_5m_top5")]
        for k in AGREE_K:
            extra[f"agree{k}"] = _agree(votes, k)
        for sess, _, _ in SESSIONS:
            for src in SESSION_BASES:
                extra[f"{src}__{sess}"] = np.where(sess_mask[sess], base[src], 0).astype(np.int8)
        extra.update(pc[j])
        # A per-coin model exists only on its own coin; other names stay flat so the column index still lines up.
        arrays = [extra[name] if name in extra else base.get(name, 0) for name in names]
        arrays = [a if isinstance(a, np.ndarray) else np.zeros(len(g["ts"]), np.int8) for a in arrays]
        n, w, t = lab.score_signals(arrays, lab.pair_filters(indicators(j)), *lab.trade_frames(j), g["day"], d)
        for s in kept + prod:
            if j not in s["pairs"]:
                continue
            ci, fi, hi = names.index(s["name"]), lab.FILTERS.index(s["filt"]), HORIZONS.index(s["expiry"])
            decided = n[ci, fi, hi] - t[ci, fi, hi]
            wins = decided - w[ci, fi, hi] if s["inv"] else w[ci, fi, hi]
            acc[s["id"]][0] += decided
            acc[s["id"]][1] += wins
        _say(f"  {pairs[j]} scored in {time.time() - t_j:.0f}s")

    def pack(s: dict, exams: bool) -> dict:
        n_day, w_day = acc[s["id"]]
        disc, val = _window(n_day, w_day, *sl["disc"]), _window(n_day, w_day, *sl["val"])
        out = {"id": s["id"], "family": s["family"], "disc": disc, "val": val}
        if exams:
            hold, back, fwd = (
                _window(n_day, w_day, *sl["hold"]),
                _window(n_day, w_day, *sl["back"]),
                _window(n_day, w_day, *sl["forward"]),
            )
            out.update(hold=hold, back=back, forward=fwd)
            out["worst3"] = round(min(disc["wr"], val["wr"], hold["wr"]), 2) if hold["n"] else None
        return out

    _say("production rules recomputed on this grid (sanity check against the locked file)…")
    prod_rows = []
    drifts = []
    for s in prod:
        row = pack(s, exams=True)
        locked = s["locked"]
        drifts.append(max(
            abs(row["disc"]["wr"] - locked["disc_wr"]),
            abs(row["val"]["wr"] - locked["val_wr"]),
            abs(row["hold"]["wr"] - locked["hold_wr"]),
        ))
        row["locked_lab"] = f"{locked['disc_wr']:.2f} / {locked['val_wr']:.2f} / {locked['hold_wr']:.2f}"
        prod_rows.append(row)
        _say(
            f"  {row['id']:<44} recomputed {row['disc']['wr']:.1f} / {row['val']['wr']:.1f} / "
            f"{row['hold']['wr']:.1f}  locked {row['locked_lab']}  "
            f"back {row['back']['wr']:.1f}%/{row['back']['n']}  fwd {row['forward']['wr']:.1f}%/{row['forward']['n']}"
        )
    if float(np.median(drifts)) > 1.0:
        raise SystemExit("production recomputation drifted by more than 1 point — split or scoring is wrong, no sandbox file written")

    _say("sandbox, family by family…")
    tested = [s for s in kept]
    disc_pass, val_pass, hold_pass, hold_fail = [], [], [], []
    near = []
    for s in tested:
        n_day, w_day = acc[s["id"]]
        disc, val = _window(n_day, w_day, *sl["disc"]), _window(n_day, w_day, *sl["val"])
        if not _disc_ok(disc):
            continue
        disc_pass.append(s)
        if not _val_ok(val):
            near.append((val["wr"], s, disc, val))
            continue
        val_pass.append(s)
        row = pack(s, exams=True)
        if _hold_ok(row["hold"]):
            hold_pass.append(row)
        else:
            hold_fail.append(row)
    near.sort(key=lambda item: -item[0])
    near_rows = [{"id": s["id"], "family": s["family"], "disc": disc, "val": val} for _, s, disc, val in near[:20]]
    by_id_hold = {r["id"] for r in hold_pass}
    val_ids = {s["id"] for s in val_pass} | by_id_hold
    disc_ids = {s["id"] for s in disc_pass} | val_ids
    families = []
    for family in ("btc_lead", "spread_snap", "diverge", "confluence", "session", "per_coin"):
        ids = [s["id"] for s in tested if s["family"] == family]
        rec = {
            "family": family,
            "tested": len(ids),
            "cleared_discovery": sum(i in disc_ids for i in ids),
            "cleared_validation": sum(i in val_ids for i in ids),
            "cleared_holdout": sum(i in by_id_hold for i in ids),
        }
        families.append(rec)
        _say(
            f"  {family:<12} tested {rec['tested']:>4} · discovery {rec['cleared_discovery']:>3} · "
            f"validation {rec['cleared_validation']:>3} · holdout {rec['cleared_holdout']:>3}"
        )

    weakest = min(prod_rows, key=lambda r: r["worst3"])
    for row in hold_pass:
        back_ok = row["back"]["n"] >= MIN_N_BACK and row["back"]["wr"] >= BE_PCT
        row["back_ok"] = back_ok
        row["better_than"] = [p["id"] for p in prod_rows if row["worst3"] > p["worst3"]]
        row["would_enter_locked_list"] = bool(row["worst3"] > weakest["worst3"])
        row["rating"] = (
            "clears the lab bar and the older data, and ranks above a locked rule"
            if back_ok and row["would_enter_locked_list"]
            else "clears the lab bar and the older data, ranks below every locked rule"
            if back_ok
            else "clears the lab bar; the older data does not confirm it"
            if row["back"]["n"] >= MIN_N_BACK
            else "clears the lab bar; the older window is too thin to confirm"
        )
        _say(
            f"  PASS {row['id']}  {row['disc']['wr']:.1f} / {row['val']['wr']:.1f} / {row['hold']['wr']:.1f} "
            f"(worst {row['worst3']:.1f})  back {row['back']['wr']:.1f}%/{row['back']['n']}  "
            f"fwd {row['forward']['wr']:.1f}%/{row['forward']['n']}  · {row['rating']}"
        )
    if not hold_pass:
        _say("  no sandbox rule cleared discovery, validation and holdout")
    _say(f"  {len(hold_fail)} cleared validation and then failed the holdout")
    for row in sorted(hold_fail, key=lambda r: -r["hold"]["wr"])[:8]:
        _say(
            f"  fail {row['id']}  {row['disc']['wr']:.1f} / {row['val']['wr']:.1f} / {row['hold']['wr']:.1f} "
            f"n={row['hold']['n']} z={row['hold']['z']:.2f}"
        )

    def pooled(rows: list[dict], key: str) -> dict:
        if not rows:
            return {"n": 0, "wr": None}
        # Re-sum the daily tickets so two rules on the same minute both count, as they do live.
        n_day = np.zeros(d, np.float64)
        w_day = np.zeros(d, np.float64)
        for row in rows:
            n_i, w_i = acc[row["id"]]
            n_day += n_i
            w_day += w_i
        return _window(n_day, w_day, *sl[key])

    hold_pass.sort(key=lambda r: -r["worst3"])
    same = {name: _sha(ROOT / name) == digest for name, digest in hashes.items()}
    if not all(same.values()):
        raise SystemExit(f"a production file changed during the run: {same}")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Sandbox. Not loaded by the DEMO runner. Production files were not modified.",
        "payout_pct": PAYOUT,
        "breakeven_pct": round(BE_PCT, 2),
        "gates": {
            "discovery": f"n>={MIN_N_DISC}, win rate>={BE_PCT:.2f}%, z>={Z_DISC}",
            "validation": f"n>={MIN_N_VAL}, win rate>={BE_PCT:.2f}%, z>={Z_VAL}",
            "holdout": f"n>={MIN_N_HOLD}, win rate>={BE_PCT:.2f}%, z>={Z_HOLD}",
            "seen_only_after_the_previous_gate": True,
        },
        "windows": {k: {"days": v[1]} for k, v in sl.items()},
        "declared": len(specs),
        "tradable_tested": len(tested),
        "families": families,
        "prod_recomputed": prod_rows,
        "prod_pooled": {k: pooled(prod_rows, k) for k in ("disc", "val", "hold", "back", "forward")},
        "weakest_locked_worst3": weakest["worst3"],
        "sandbox_pass": hold_pass,
        "sandbox_failed_holdout": hold_fail,
        "sandbox_pooled_of_passes": {k: pooled(hold_pass, k) for k in ("disc", "val", "hold", "back", "forward")},
        "validation_near_misses_no_holdout": near_rows,
        "prod_files_unchanged": same,
        "live_session": _live(),
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT_PATH.write_text(json.dumps(report, indent=1), encoding="utf-8")
    _say(f"wrote {OUT_PATH.name} in {report['runtime_s']:.0f}s · production hashes unchanged")


if __name__ == "__main__":
    main()
