# AI-Generated Code - 2026-12-05 - Claude Fable 5.2
"""
Sandbox book: the 12 live rules plus a ticket-quality gate, against the live book.

Sandbox only. Reads bars and the frozen production models. Writes nothing the
USD runner loads, places no trades, and does not touch the locked rule file.

Why the earlier sandbox tests said "no edit is worth keeping"
  1. They kept a cut only when it removed more losses than wins. At an 80%
     payout a ticket loses money below 55.56%, not below 50%, so cuts that
     removed 52-55% tickets were thrown away although they add profit.
  2. They confirmed every cut on 16 May 2026 onward. The 12 rules were chosen
     on those days, so the live rules look about two points better there than
     anywhere else and any cut looks bad.

What this does instead
  Every signal of the 12 rules gets a win probability from one small logistic
  model (how stretched the price is, how many rules agree, which coin, which
  rule, which weekday, the frozen model scores). The sandbox book takes a
  signal only when that probability clears a cutoff. A skipped signal does not
  lock the rule, so it may fire again on the next bar.

Honest test: walk forward. The model that scores a block of days is fitted
only on days before that block, and the cutoff is fixed from those earlier
days too. Nothing is tuned on the days it is scored on.

Both books run through the same simulator as the runner: one ticket per rule
and coin at a time, the 30-minute crash guard, at most 10 tickets open.

Result (5 Dec 2026): the gate ranks tickets the right way round on every
period, but it is a small lever. Letting the best 80% through is the only
setting that adds money on the days the live rules never saw. The larger gain
came from picking the rule list again: see ft_sandbox_rescan.py, which also
uses this file's cache, simulator and book statistics.

  nice -n 15 .venv/bin/python -u ft_sandbox_book.py prep      # bars on disk → cache (about 2 minutes)
  nice -n 15 .venv/bin/python -u ft_sandbox_book.py events    # every signal with its features
  nice -n 15 .venv/bin/python -u ft_sandbox_book.py compare   # gated book vs live, writes the report
"""

from __future__ import annotations

import heapq
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".ot_lab_data" / "sbx_book"
EVENTS = CACHE / "events.pkl"
OUT = ROOT / "ft_sandbox_book.json"
MODEL_OUT = ROOT / "ft_sandbox_book_model.json"
RULES_PATH = ROOT / "ft_forward_rules_crypto_60s.json"

PAY = 0.8
BE = 100 / (1 + PAY)
MAX_OPEN = 10
CRASH_MIN, CRASH_THR = 30, 0.015  # the runner's move_block


def utc(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())


# Periods. A and B were never used to fit the frozen models or to pick the 12 rules.
A_END = utc(2025, 8, 21)   # before this the stored bars are the exchange's candles
B_END = utc(2026, 5, 16)   # lab window starts: models fitted, rules chosen
PERIOD_NOTE = {
    "A": "18 Jun 2024 - 21 Aug 2025. Never used for the live rules. Exchange candles.",
    "B": "21 Aug 2025 - 16 May 2026. Never used for the live rules. Olymp's own feed.",
    "C": "16 May 2026 - 2 Dec 2026. The lab window: the live rules were picked here, so they are flattered.",
    "D": "after the 2 Dec 2026 freeze. New bars for both books.",
}

# Walk forward: first fit needs this much history, then refit every BLOCK_DAYS.
WF_FIRST_DAYS = 240
WF_BLOCK_DAYS = 60
L2 = 500.0
KEEPS = (0.80, 0.67, 0.50, 0.33, 0.20)  # share of earlier signals the cutoff lets through

NUM = (
    "z20", "z60", "z120", "z240",
    "ret1", "ret5", "ret15", "ret30", "ret60", "ret120", "ret240", "ret1440",
    "body_atr", "rng_atr", "m5_atr", "m30_atr", "m120_atr", "pos24",
    "atr_rel", "adx", "atr_pct",
    "s_logit_1m", "s_bins_1m", "s_net_1m", "s_logit_5m", "s_bins_5m", "s_net_5m",
    "s_logit_10m", "s_bins_10m", "s_net_10m", "s_logit_30m", "s_bins_30m", "s_net_30m",
    "n_same", "n_same_oth",
    "btc_ret5", "btc_ret30", "btc_ret120", "btc_z120",
    "mkt_ret5", "mkt_ret30", "mkt_ret120", "mkt_z120",
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def stamp(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d %H:%M")


# ── bars and signals, cached ─────────────────────────────────────────────
def prep() -> None:
    """Same cache as ft_sandbox_review.py, in its own folder, from the bars on disk now."""
    CACHE.mkdir(parents=True, exist_ok=True)
    rv.CACHE = CACHE
    rv.prep()
    big = CACHE / "X_base.npy"  # the 50-feature matrix is not needed again
    if big.is_file():
        big.unlink()


def load() -> dict:
    rv.CACHE = CACHE
    G = rv.load()
    G["scores"] = dict(np.load(CACHE / "frozen_scores.npz"))
    return G


def crash_mask(close: np.ndarray) -> np.ndarray:
    """+1 where an UP ticket is blocked, -1 where a DOWN ticket is blocked."""
    r = np.zeros_like(close)
    r[CRASH_MIN:] = close[CRASH_MIN:] / close[:-CRASH_MIN] - 1.0
    out = np.zeros(close.shape, np.int8)
    out[r <= -CRASH_THR] = 1
    out[r >= CRASH_THR] = -1
    return out


# ── features ─────────────────────────────────────────────────────────────
def bar_features(G: dict) -> list[dict[str, np.ndarray]]:
    """Per coin, per bar. Everything uses bars up to and including that bar's close."""
    c, o, h, l, day = G["c"], G["o"], G["h"], G["l"], G["day"]
    T = len(day)
    out = []
    for j in range(c.shape[1]):
        cs = pd.Series(c[:, j])
        f: dict[str, np.ndarray] = {}
        for n in (20, 60, 120, 240):
            m, s = cs.rolling(n).mean(), cs.rolling(n).std()
            f[f"z{n}"] = ((cs - m) / s.where(s > 0)).to_numpy()
        for k in (1, 5, 15, 30, 60, 120, 240, 1440):
            r = np.zeros(T)
            r[k:] = c[k:, j] / c[:-k, j] - 1.0
            f[f"ret{k}"] = 100 * r
        atr = G["atr"][:, j]
        with np.errstate(all="ignore"):
            f["body_atr"] = (c[:, j] - o[:, j]) / atr
            f["rng_atr"] = (h[:, j] - l[:, j]) / atr
            f["atr_pct"] = 100 * atr / c[:, j]
            for k in (5, 30, 120):
                d = np.zeros(T)
                d[k:] = c[k:, j] - c[:-k, j]
                f[f"m{k}_atr"] = d / (atr * np.sqrt(k))
            hi = pd.Series(h[:, j]).rolling(1440, min_periods=240).max().to_numpy()
            lo = pd.Series(l[:, j]).rolling(1440, min_periods=240).min().to_numpy()
            f["pos24"] = (c[:, j] - lo) / (hi - lo) - 0.5
        f["atr_rel"], f["adx"] = G["atr_rel"][:, j], G["adx"][:, j]
        out.append({k: np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for k, v in f.items()})
    return out


SIGNED = ("z", "ret", "body_atr", "m5_atr", "m30_atr", "m120_atr", "pos24")


def build_events() -> None:
    """Every bar on which a live rule fires on a tradable coin, with outcome and features."""
    G = load()
    ts, day, o = G["ts"], G["day"], G["o"]
    T = len(ts)
    rules = [r["id"] for r in G["meta"]["rules"]]
    feat = bar_features(G)
    block = crash_mask(G["c"])
    sig, holds = {}, {}
    nup, ndn = np.zeros((T, 3), np.int8), np.zeros((T, 3), np.int8)
    for k, rid in enumerate(rules):
        sig[k], holds[k] = rv.rule_signal(G, rid)
        for j, s in sig[k].items():
            nup[:, j] += s > 0
            ndn[:, j] += s < 0
    parts = []
    for k, rid in enumerate(rules):
        hold = holds[k]
        for j, s in sig[k].items():
            ok, diff = rv.labels(G, j, hold)
            idx = np.flatnonzero((s != 0) & ok)
            sg = s[idx].astype(np.int8)
            move = diff[idx] * sg
            d: dict[str, np.ndarray] = {
                "rule": np.full(len(idx), k, np.int8), "coin": np.full(len(idx), j, np.int8),
                "bar": idx.astype(np.int32), "ts": ts[idx], "day": day[idx], "sgn": sg,
                "hold": np.full(len(idx), hold, np.int8),
                "pnl": np.where(move > 0, PAY, np.where(move < 0, -1.0, 0.0)),
                "crash": ((sg > 0) & (block[idx, j] > 0)) | ((sg < 0) & (block[idx, j] < 0)),
            }
            for name, v in feat[j].items():
                d[name] = v[idx] * sg if name.startswith(SIGNED) else v[idx]
            for name, v in G["scores"].items():
                d["s_" + name.removeprefix("ml_")] = v[idx, j] * sg
            d["n_same"] = np.where(sg > 0, nup[idx, j], ndn[idx, j])
            d["n_same_oth"] = sum(np.where(sg > 0, nup[idx, x], ndn[idx, x]) for x in range(3) if x != j)
            for name in ("ret5", "ret30", "ret120", "z120"):
                d["btc_" + name] = feat[0][name][idx] * sg
                d["mkt_" + name] = np.mean([feat[x][name][idx] for x in range(3)], axis=0) * sg
            parts.append(pd.DataFrame(d))
    df = pd.concat(parts, ignore_index=True)
    df["dow"] = (((df.ts // 86400) + 3) % 7).astype(np.int8)  # 0 = Monday
    df["hour"] = ((df.ts % 86400) // 3600).astype(np.int8)
    df = df.sort_values(["bar", "rule", "coin"], kind="stable").reset_index(drop=True)
    # The tickets the live book takes when nothing else interferes: one per rule and coin at a time.
    df["first"] = False
    for (_k, _j), g in df.groupby(["rule", "coin"], sort=False):
        keep = rv.thin(g.bar.to_numpy(), int(g.hold.iloc[0]))
        df.loc[g.index[np.isin(g.bar.to_numpy(), keep)], "first"] = True
    df.to_pickle(EVENTS)
    (CACHE / "events_meta.json").write_text(json.dumps({
        "rules": rules, "freeze_ts": int(G["meta"]["freeze_ts"]),
        "first_ts": int(ts[0]), "last_ts": int(ts[-1]), "days": int(day.max()) + 1,
    }), encoding="utf-8")
    say(f"{len(df):,} signal bars, {int(df['first'].sum()):,} of them are live-book tickets · "
        f"{stamp(ts[0])} → {stamp(ts[-1])} UTC · wrote {EVENTS.name}")


def load_events() -> tuple[pd.DataFrame, dict]:
    if not EVENTS.is_file():
        raise SystemExit("run `ft_sandbox_book.py events` first")
    return pd.read_pickle(EVENTS), json.loads((CACHE / "events_meta.json").read_text(encoding="utf-8"))


# ── the quality model ────────────────────────────────────────────────────
def design(d: pd.DataFrame, norm: dict | None = None) -> tuple[np.ndarray, dict]:
    x = d[list(NUM)].to_numpy(np.float64)
    if norm is None:
        lo, hi = np.quantile(x, 0.005, axis=0), np.quantile(x, 0.995, axis=0)
        xc = np.clip(x, lo, hi)
        norm = {"lo": lo, "hi": hi, "mu": xc.mean(0), "sd": xc.std(0) + 1e-9}
    x = (np.clip(x, norm["lo"], norm["hi"]) - norm["mu"]) / norm["sd"]
    hr = 2 * np.pi * d.hour.to_numpy() / 24
    cat = [
        np.eye(12)[d.rule.to_numpy()], np.eye(3)[d.coin.to_numpy()], np.eye(7)[d.dow.to_numpy()],
        np.column_stack([np.sin(hr), np.cos(hr), np.sin(2 * hr), np.cos(2 * hr)]),
        (d.sgn.to_numpy() > 0).astype(float)[:, None],
        (d.n_same.to_numpy() == 1).astype(float)[:, None],
    ]
    return np.column_stack([x] + cat), norm


COLS = list(NUM) + [f"rule{k}" for k in range(12)] + ["btc", "eth", "ltc"] + \
    ["mon", "tue", "wed", "thu", "fri", "sat", "sun"] + ["hour_s1", "hour_c1", "hour_s2", "hour_c2", "is_up", "single"]


def fit(train: pd.DataFrame) -> dict:
    """Logistic model on the live book's own tickets (decided ones) of the training days."""
    tr = train[train["first"] & (train.pnl != 0)]
    x, norm = design(tr)
    w = lab._fit_logit(x, (tr.pnl.to_numpy() > 0).astype(np.float64), l2=L2)
    model = {"w": w, "norm": norm, "n": int(len(tr))}
    model["train_scores"] = np.sort(score(model, tr))
    return model


def score(model: dict, d: pd.DataFrame) -> np.ndarray:
    x, _ = design(d, model["norm"])
    return 1.0 / (1.0 + np.exp(-(np.column_stack([x, np.ones(len(x))]) @ model["w"])))


def cutoff(model: dict, keep: float) -> float:
    """Probability that the best `keep` share of the training tickets reach."""
    return float(np.quantile(model["train_scores"], 1.0 - keep))


def walk_forward(df: pd.DataFrame, n_days: int) -> tuple[pd.DataFrame, list[dict]]:
    """Adds p (win probability) and one cutoff column per keep share, all fitted on earlier days only."""
    df = df.copy()
    df["p"] = np.nan
    for keep in KEEPS:
        df[f"cut{int(keep * 100)}"] = np.nan
    fits = []
    for d0 in range(WF_FIRST_DAYS, n_days, WF_BLOCK_DAYS):
        d1 = min(d0 + WF_BLOCK_DAYS, n_days)
        train = df[df.day < d0 - 1]  # one day left out between fit and use
        m = fit(train)
        rows = (df.day >= d0) & (df.day < d1)
        df.loc[rows, "p"] = score(m, df[rows])
        for keep in KEEPS:
            df.loc[rows, f"cut{int(keep * 100)}"] = cutoff(m, keep)
        fits.append({"from_day": d0, "to_day": d1, "train_tickets": m["n"]})
    return df, fits


# ── the runner, simulated ────────────────────────────────────────────────
def simulate(ev: pd.DataFrame, gate: np.ndarray | None, by_score: bool,
             min_agree: int = 1, max_stack: int | None = None) -> pd.DataFrame:
    """
    The runner's book: one ticket per rule and coin at a time, the crash
    guard, at most 10 open.

    gate       signals the book is willing to take. A gated-out signal does
               not lock its rule.
    min_agree  take a signal only when this many rules of the list fire on
               that coin in that direction on the same bar (column n_same).
               A signal short of it does not lock its rule either.
    max_stack  most tickets open on one coin in one direction. A signal over
               it is refused and locks its rule, like the 10-ticket limit.
    Returns the tickets that were placed.
    """
    bar = ev.bar.to_numpy()
    rule, coin, hold = ev.rule.to_numpy(), ev.coin.to_numpy(), ev.hold.to_numpy()
    sgn, crash = ev.sgn.to_numpy(), ev.crash.to_numpy()
    p = ev.p.to_numpy() if by_score else None
    allow = np.ones(len(ev), bool) if gate is None else gate.copy()
    if min_agree > 1:
        allow &= ev.n_same.to_numpy() >= min_agree
    order = np.lexsort((coin, rule, bar)) if not by_score else np.lexsort((coin, rule, -np.nan_to_num(p), bar))
    nxt: dict[tuple[int, int], int] = {}
    heap: list[tuple[int, int, int]] = []  # settle bar, coin, direction
    side: dict[tuple[int, int], int] = {}  # tickets open per coin and direction
    taken = []
    for i in order:
        b = int(bar[i])
        while heap and heap[0][0] <= b:
            _b, c, d = heapq.heappop(heap)
            side[(c, d)] -= 1
        key = (int(rule[i]), int(coin[i]))
        if nxt.get(key, 0) > b or crash[i] or not allow[i]:
            continue
        nxt[key] = b + int(hold[i])  # a refused order still locks the rule, as in the runner
        cd = (int(coin[i]), int(sgn[i]))
        if len(heap) >= MAX_OPEN or (max_stack is not None and side.get(cd, 0) >= max_stack):
            continue
        heapq.heappush(heap, (b + int(hold[i]), cd[0], cd[1]))
        side[cd] = side.get(cd, 0) + 1
        taken.append(i)
    return ev.iloc[np.array(taken, dtype=np.int64)]


def floor_risk(t: pd.DataFrame, day_lo: int, day_hi: int, buffer: float, horizon: int = 30) -> float | None:
    """
    Share (%) of `horizon`-day stretches in which the book is, at some point,
    `buffer` dollars under where the stretch began. Tickets count when they
    settle. With about $3.50 of real cash above the $20 floor and real cash
    carrying about a sixth of each ticket, the runner stops near -$20.
    """
    t = t[(t.day >= day_lo) & (t.day < day_hi)]
    if day_hi - day_lo < horizon or not len(t):
        return None
    order = np.argsort((t.bar + t.hold).to_numpy(), kind="stable")
    d, p = t.day.to_numpy()[order], t.pnl.to_numpy()[order]
    starts = range(day_lo, day_hi - horizon + 1)
    hit = 0
    for s in starts:
        run = np.cumsum(p[(d >= s) & (d < s + horizon)])
        hit += bool(len(run) and run.min() <= -buffer)
    return round(100 * hit / len(starts), 1)


def stats(t: pd.DataFrame, day_lo: int, day_hi: int) -> dict:
    """Book numbers on days [day_lo, day_hi). Days without a ticket count as $0 days."""
    t = t[(t.day >= day_lo) & (t.day < day_hi) & (t.pnl != 0)]
    n_days = max(day_hi - day_lo, 1)
    n = int(len(t))
    if n == 0:
        return {"n": 0, "days": n_days}
    win = (t.pnl.to_numpy() > 0)
    r = rv.rate(t.day.to_numpy() - day_lo, win)
    daily = np.bincount(t.day.to_numpy() - day_lo, weights=t.pnl.to_numpy(), minlength=n_days)
    cum = np.cumsum(daily)
    dd = float((np.maximum.accumulate(np.r_[0.0, cum]) - np.r_[0.0, cum]).max())
    sd = float(daily.std(ddof=1)) if n_days > 1 else 0.0
    return {
        "n": n, "wins": int(win.sum()), "wr": r["wr"], "wr_lo": r["lo"], "wr_hi": r["hi"],
        "dollars": round(float(daily.sum()), 2), "per_ticket": round(float(daily.sum()) / n, 4),
        "tickets_per_day": round(n / n_days, 1), "per_day": round(float(daily.mean()), 3),
        "day_sd": round(sd, 2), "sharpe_day": round(float(daily.mean()) / sd, 3) if sd else None,
        "worst_day": round(float(daily.min()), 2), "max_drawdown": round(dd, 2),
        "losing_days_pct": round(100 * float((daily < 0).mean()), 1),
        "days_below_minus_15": int((daily <= -15).sum()), "days": n_days,
    }


def paired(a: pd.DataFrame, b: pd.DataFrame, day_lo: int, day_hi: int) -> dict:
    """Daily dollars of book a minus book b, with a 95% range that gives each day one vote."""
    n_days = max(day_hi - day_lo, 1)

    def daily(t):
        t = t[(t.day >= day_lo) & (t.day < day_hi)]
        return np.bincount(t.day.to_numpy() - day_lo, weights=t.pnl.to_numpy(), minlength=n_days)

    x = daily(a) - daily(b)
    se = float(x.std(ddof=1) / np.sqrt(n_days)) if n_days > 1 else 0.0
    return {"dollars": round(float(x.sum()), 2), "lo": round(float(x.sum()) - 1.96 * se * n_days, 2),
            "hi": round(float(x.sum()) + 1.96 * se * n_days, 2)}


def wr_gap(a: pd.DataFrame, b: pd.DataFrame, day_lo: int, day_hi: int, reps: int = 2000) -> dict:
    """Win rate of book a minus book b, in points. The 95% range redraws whole days."""
    n_days = max(day_hi - day_lo, 1)

    def daily(t):
        t = t[(t.day >= day_lo) & (t.day < day_hi) & (t.pnl != 0)]
        d = t.day.to_numpy() - day_lo
        return np.bincount(d, minlength=n_days).astype(float), np.bincount(d, weights=t.pnl.to_numpy() > 0, minlength=n_days)

    (na, wa), (nb, wb) = daily(a), daily(b)
    if na.sum() == 0 or nb.sum() == 0:
        return {"points": None, "lo": None, "hi": None}
    pick = np.random.default_rng(7).integers(0, n_days, size=(reps, n_days))
    with np.errstate(divide="ignore", invalid="ignore"):
        gaps = 100 * (wa[pick].sum(1) / na[pick].sum(1) - wb[pick].sum(1) / nb[pick].sum(1))
    gaps = gaps[np.isfinite(gaps)]
    return {"points": round(100 * float(wa.sum() / na.sum() - wb.sum() / nb.sum()), 2),
            "lo": round(float(np.quantile(gaps, 0.025)), 2), "hi": round(float(np.quantile(gaps, 0.975)), 2)}


def dropped(live: pd.DataFrame, book: pd.DataFrame, day_lo: int, day_hi: int) -> dict:
    """What happened to the live tickets the sandbox did not take."""
    key = lambda t: set(zip(t.rule.to_numpy(), t.coin.to_numpy(), t.bar.to_numpy()))  # noqa: E731
    lv = live[(live.day >= day_lo) & (live.day < day_hi) & (live.pnl != 0)]
    kept = key(book)
    m = np.array([k not in kept for k in zip(lv.rule.to_numpy(), lv.coin.to_numpy(), lv.bar.to_numpy())], bool)
    d = lv[m]
    n, w = int(len(d)), int((d.pnl > 0).sum())
    return {"n": n, "wr": round(100 * w / n, 2) if n else None, "dollars": round(float(d.pnl.sum()), 2)}


def line(name: str, st: dict) -> str:
    if not st.get("n"):
        return f"  {name:<22} no tickets"
    return (
        f"  {name:<22} {st['wr']:5.2f}% [{st['wr_lo']:.1f}-{st['wr_hi']:.1f}] {st['n']:>6} tickets ({st['tickets_per_day']:>5.1f}/day)"
        f"  ${st['dollars']:>+8.0f}  {100 * st['per_ticket']:+5.1f}c/ticket  day ${st['per_day']:+.2f} ± {st['day_sd']:.1f}"
        f"  sharpe {'—' if st['sharpe_day'] is None else format(st['sharpe_day'], '.3f')}"
        f"  worst ${st['worst_day']:.0f}  drawdown ${st['max_drawdown']:.0f}"
        f"  losing days {st['losing_days_pct']:.0f}%"
    )


# ── report ───────────────────────────────────────────────────────────────
def periods(df: pd.DataFrame, meta: dict) -> dict[str, tuple[int, int]]:
    def day_of(ts_cut: int) -> int:
        d = df.day[df.ts >= ts_cut]
        return int(d.min()) if len(d) else int(df.day.max()) + 1

    a_end, b_end, d_start, end = day_of(A_END), day_of(B_END), day_of(meta["freeze_ts"]) + 1, meta["days"]
    return {"A": (WF_FIRST_DAYS, a_end), "B": (a_end, b_end), "C": (b_end, d_start), "D": (d_start, end),
            "A+B": (WF_FIRST_DAYS, b_end), "all": (WF_FIRST_DAYS, end)}


def compare() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    df, meta = load_events()
    rules = meta["rules"]
    say(f"{len(df):,} signal bars · {stamp(meta['first_ts'])} → {stamp(meta['last_ts'])} UTC")
    say(f"walk forward: first fit after {WF_FIRST_DAYS} days, refit every {WF_BLOCK_DAYS} days, ridge {L2:g}")
    df, fits = walk_forward(df, meta["days"])
    scored = df[df.p.notna()].reset_index(drop=True)
    per = periods(df, meta)
    report: dict = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Sandbox. Nothing here is loaded by the USD runner. The locked rule file was not written.",
        "payout_pct": 100 * PAY, "breakeven_pct": round(BE, 2), "periods": PERIOD_NOTE,
        "walk_forward": {"first_fit_after_days": WF_FIRST_DAYS, "refit_every_days": WF_BLOCK_DAYS, "ridge": L2, "fits": fits},
        "span_utc": [stamp(meta["first_ts"]), stamp(meta["last_ts"])], "books": {}, "versus_live": {},
    }
    live = simulate(scored, None, by_score=False)
    books: dict[str, pd.DataFrame] = {"live": live}
    for keep in KEEPS:
        tag = f"sandbox top {int(keep * 100)}%"
        gate = scored.p.to_numpy() >= scored[f"cut{int(keep * 100)}"].to_numpy()
        books[tag] = simulate(scored, gate, by_score=True)
    for name, (lo, hi) in per.items():
        if hi <= lo:
            continue
        say(f"\n{name}  ({hi - lo} days)" + (f"  {PERIOD_NOTE[name]}" if name in PERIOD_NOTE else ""))
        report["books"][name], report["versus_live"][name] = {}, {}
        for tag, t in books.items():
            st = stats(t, lo, hi)
            report["books"][name][tag] = st
            say(line(tag, st))
            if tag != "live":
                gap = paired(t, live, lo, hi)
                drop = dropped(live, t, lo, hi)
                report["versus_live"][name][tag] = {"gap": gap, "live_tickets_not_taken": drop}
        for tag in books:
            if tag == "live":
                continue
            v = report["versus_live"][name][tag]
            d = v["live_tickets_not_taken"]
            say(f"    {tag} − live: ${v['gap']['dollars']:+.0f} [{v['gap']['lo']:+.0f} to {v['gap']['hi']:+.0f}]"
                + (f" · live tickets it skipped won {d['wr']}% of {d['n']} (${d['dollars']:+.0f})" if d["n"] else ""))
    # The model a runner would load: fitted on every day in the file.
    final = fit(df)
    MODEL_OUT.write_text(json.dumps({
        "generated_utc": report["generated_utc"],
        "note": "Sandbox quality model for the 12 live crypto rules. Not loaded by the runner.",
        "fitted_through_utc": stamp(meta["last_ts"]), "train_tickets": final["n"], "ridge": L2,
        "rules": rules, "columns": COLS + ["bias"], "weights": [round(float(x), 6) for x in final["w"]],
        "numeric": list(NUM),
        "clip_lo": [float(x) for x in final["norm"]["lo"]], "clip_hi": [float(x) for x in final["norm"]["hi"]],
        "mean": [float(x) for x in final["norm"]["mu"]], "sd": [float(x) for x in final["norm"]["sd"]],
        "cutoffs": {f"top{int(k * 100)}": round(cutoff(final, k), 5) for k in KEEPS},
    }, indent=1), encoding="utf-8")
    report["model_file"] = MODEL_OUT.name
    report["final_cutoffs"] = {f"top{int(k * 100)}": round(cutoff(final, k), 5) for k in KEEPS}
    report["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name} and {MODEL_OUT.name} in {report['runtime_s']:.0f}s")


if __name__ == "__main__":
    {"prep": prep, "events": build_events, "compare": compare}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: say(__doc__)
    )()
