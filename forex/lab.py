# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Walk isolated Forex cache: every setup × TF, SL/TP path, hunt snapshot."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from forex.config import (
    EXIT_MODE,
    HUNT_SETUP_IDS,
    HUNT_TF_RULES,
    MAX_COST_R,
    MIN_WARM_1M,
    SETUP_IDS,
    TIMEFRAMES,
)
from forex.indicators import htf_bias_series
from forex.risk import is_toxic
from forex.scan import hunt_snapshot
from forex.walk import walk_combo, walk_ticker  # noqa: F401  (walk_combo: sweep, tests)

# Tapes past this many 1m bars are walked on several cores.
PARALLEL_MIN_BARS = 400_000


def _walk_job(job: tuple) -> list[dict[str, Any]]:
    ticker, df, manage, mode, with_costs = job
    return walk_ticker(
        ticker,
        df,
        tuple(SETUP_IDS),
        tuple(TIMEFRAMES),
        manage=manage,
        mode=mode,
        with_costs=with_costs,
    )


def walk_book(
    histories: dict[str, pd.DataFrame],
    *,
    manage: bool = True,
    mode: str = EXIT_MODE,
    with_costs: bool = True,
    workers: int | None = None,
) -> list[dict[str, Any]]:
    """Every setup × timeframe on every pair, in pair order."""
    import os

    jobs = [
        (ticker, df, manage, mode, with_costs)
        for ticker, df in histories.items()
        if not is_toxic(ticker) and df is not None and len(df) > 0
    ]
    total = sum(len(j[1]) for j in jobs)
    n_workers = workers if workers is not None else min(6, max(1, (os.cpu_count() or 2) - 2))
    taps: list[dict[str, Any]] = []
    if total < PARALLEL_MIN_BARS or n_workers <= 1 or len(jobs) < 2:
        for job in jobs:
            taps.extend(_walk_job(job))
        return taps
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for part in pool.map(_walk_job, jobs):
            taps.extend(part)
    return taps


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


# Session helpers live in forex.memory (the live gate needs them without
# importing the lab); re-exported here for existing callers.
from forex.config import SESSIONS_UTC  # noqa: E402,F401
from forex.memory import session_bucket  # noqa: E402


def wilson_lower(wins: int, n: int, z: float = 1.645) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100.0 * max(0.0, (centre - spread) / denom)


def pack(xs: list[dict[str, Any]]) -> dict[str, Any]:
    w = sum(1 for t in xs if t["result"] == "win")
    l = sum(1 for t in xs if t["result"] == "loss")
    s = w + l
    wr = 100.0 * w / s if s else 0.0
    ev = sum(float(t["r"]) for t in xs) / len(xs) if xs else 0.0
    return {
        "n": len(xs),
        "wins": w,
        "losses": l,
        "be": sum(1 for t in xs if t["result"] == "be"),
        "time_stops": sum(1 for t in xs if t["result"] == "time"),
        "market_close": sum(1 for t in xs if t["result"] == "close"),
        "stagnant": sum(1 for t in xs if t["result"] == "stag"),
        "settled": s,
        "wr_pct": round(wr, 2),
        "wilson90_lower_pct": round(wilson_lower(w, s), 2),
        "expectancy_r": round(ev, 4),
        "r_sum": round(sum(float(t["r"]) for t in xs), 3),
        "avg_cost_r": round(
            sum(float(t.get("cost_r") or 0.0) for t in xs) / len(xs), 4
        )
        if xs
        else 0.0,
    }


def _htf_map(df_1m: pd.DataFrame, rule: str) -> pd.Series:
    """HTF bias per 1m stamp from HTF bars that closed before it."""
    bias = htf_bias_series(df_1m, rule)
    if bias.empty:
        return pd.Series("flat", index=df_1m.index)
    return bias.reindex(df_1m.index, method="ffill").fillna("flat")


def _fit_gate(
    taps: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]]]:
    """The live gate (admitted rows, session vetoes) as these taps alone fit it."""
    from forex.memory import preferred_combos, session_vetoes

    by_c: dict[str, list] = defaultdict(list)
    by_k: dict[tuple[str, str], list] = defaultdict(list)
    by_s: dict[tuple[str, str, str], list] = defaultdict(list)
    for t in taps:
        combo = f"{t['setup_id']}@{t['tf']}"
        klass = str(t.get("asset_class") or "other")
        by_c[combo].append(t)
        by_k[(combo, klass)].append(t)
        by_s[(combo, klass, t["_sess"])].append(t)
    session_rows = [
        {"combo": a, "asset_class": b, "session": c, **pack(v)}
        for (a, b, c), v in by_s.items()
    ]
    memory = preferred_combos(
        ranked_rows=[{"combo": k, **pack(v)} for k, v in by_c.items()],
        class_rows=[{"combo": a, "asset_class": b, **pack(v)} for (a, b), v in by_k.items()],
        session_rows=session_rows,
    )
    return memory, session_vetoes(session_rows=session_rows)


def _gate_takes(
    tap: dict[str, Any],
    memory: list[dict[str, Any]],
    veto: set[tuple[str, str, str]],
) -> bool:
    want = f"{tap['setup_id']}@{tap['tf']}"
    klass = str(tap.get("asset_class") or "other")
    sess = tap["_sess"]
    if (want, klass, sess) in veto:
        return False
    for row in memory:
        if row.get("combo") != want:
            continue
        rc = str(row.get("asset_class") or "*")
        rs = row.get("session")
        if rc == klass and (rs is None or rs == sess):
            return True
        if rc == "*" and rs is None:
            return True
    return False


def gate_check(
    taps: list[dict[str, Any]],
    *,
    shuffles: int = 200,
    folds: int = 5,
    seed: int = 7,
) -> dict[str, Any]:
    """Is the gate better than picking the best rows out of noise?

    Choosing the +EV rows out of ~100 setup × class × session cells always
    shows a positive book on the trades it was chosen from. Two controls:

    - forward: fit the gate on the past only, score the trades after it;
    - shuffle: deal the same results to the trades at random, refit the
      gate, and see how good a book with no edge looks.

    On 2026-11-23 the gate read +0.13R on its own trades, shuffled tapes
    averaged +0.14R, and the forward trades were −0.19R.
    """
    import random

    pool = [
        {**t, "_sess": session_bucket(str(t.get("ts") or ""))}
        for t in taps
        if t.get("tf") in HUNT_TF_RULES and t.get("setup_id") in HUNT_SETUP_IDS
    ]
    pool.sort(key=lambda t: str(t.get("ts") or ""))
    out: dict[str, Any] = {"n_book": len(pool), "passes": False}
    if len(pool) < 100:
        out["verdict"] = "too few trades to check the gate"
        return out

    def mean_r(xs: list[dict[str, Any]]) -> float:
        return sum(float(x["r"]) for x in xs) / len(xs) if xs else 0.0

    memory, veto = _fit_gate(pool)
    inside = [t for t in pool if _gate_takes(t, memory, veto)]
    fwd: list[dict[str, Any]] = []
    step = len(pool) // folds
    for i in range(1, folds):
        m, v = _fit_gate(pool[: step * i])
        test = pool[step * i : step * (i + 1)] if i < folds - 1 else pool[step * i :]
        fwd.extend(t for t in test if _gate_takes(t, m, v))

    rng = random.Random(seed)
    labels = [(t["r"], t["result"]) for t in pool]
    sims: list[float] = []
    for _ in range(max(1, int(shuffles))):
        rng.shuffle(labels)
        dealt = [{**t, "r": r, "result": res} for t, (r, res) in zip(pool, labels)]
        m, v = _fit_gate(dealt)
        sims.append(mean_r([t for t in dealt if _gate_takes(t, m, v)]))
    real = mean_r(inside)
    p_luck = sum(1 for s in sims if s >= real) / len(sims)
    fwd_ev = mean_r(fwd)
    passes = len(fwd) >= 30 and fwd_ev > 0 and p_luck <= 0.05
    if passes:
        verdict = "gate holds on trades it was not fitted to"
    elif len(fwd) >= 30 and fwd_ev <= 0:
        verdict = "gate loses on the trades that came after the ones it was fitted to"
    elif p_luck > 0.05:
        verdict = "gate is not distinguishable from picking rows out of noise"
    else:
        verdict = "too few later trades to confirm the gate"
    out.update(
        {
            "book_ev_r": round(mean_r(pool), 4),
            "gate_n": len(inside),
            "gate_ev_r": round(real, 4),
            "forward_n": len(fwd),
            "forward_ev_r": round(fwd_ev, 4),
            "shuffle_mean_ev_r": round(sum(sims) / len(sims), 4),
            "shuffle_p": round(p_luck, 3),
            "passes": passes,
            "verdict": verdict,
        }
    )
    return out


def run_lab(
    histories: dict[str, pd.DataFrame],
    *,
    manage: bool = True,
    mode: str = EXIT_MODE,
    with_costs: bool = True,
) -> dict[str, Any]:
    pair_hours = sum(
        max(0, len(df) - MIN_WARM_1M) / 60.0
        for ticker, df in histories.items()
        if not is_toxic(ticker)
    )
    all_taps = walk_book(histories, manage=manage, mode=mode, with_costs=with_costs)

    by_combo: dict[str, list] = defaultdict(list)
    by_combo_class: dict[tuple[str, str], list] = defaultdict(list)
    by_setup: dict[str, list] = defaultdict(list)
    by_tf: dict[str, list] = defaultdict(list)
    by_side: dict[str, list] = defaultdict(list)
    by_class: dict[str, list] = defaultdict(list)
    by_session: dict[str, list] = defaultdict(list)
    by_combo_class_session: dict[tuple[str, str, str], list] = defaultdict(list)
    for t in all_taps:
        combo = f"{t['setup_id']}@{t['tf']}"
        klass = str(t.get("asset_class") or "other")
        sess = session_bucket(str(t.get("ts") or ""))
        by_combo[combo].append(t)
        by_combo_class[(combo, klass)].append(t)
        by_setup[t["setup_id"]].append(t)
        by_tf[t["tf"]].append(t)
        by_side[t["side"]].append(t)
        by_class[klass].append(t)
        by_session[sess].append(t)
        by_combo_class_session[(combo, klass, sess)].append(t)

    ranked = sorted(
        ((k, pack(v)) for k, v in by_combo.items()),
        key=lambda kv: (-kv[1]["expectancy_r"], -kv[1]["n"]),
    )
    by_combo_ranked = [{"combo": k, **b} for k, b in ranked]
    # Per-class rows: the same setup can be +EV on stocks/metals and bleeding
    # on FX (2026-10-20 tape: stocks +0.15R n=424, FX −0.19R n=1769). Gating
    # on the all-class aggregate hid the edge and admitted the losers.
    ranked_cls = sorted(
        ((k, pack(v)) for k, v in by_combo_class.items()),
        key=lambda kv: (-kv[1]["expectancy_r"], -kv[1]["n"]),
    )
    by_combo_class_ranked = [
        {"combo": combo, "asset_class": klass, **b} for (combo, klass), b in ranked_cls
    ]
    # Session rows: FX is −0.46R in London but engulfing/ema_pullback are +EV
    # in the 12–16 overlap — the gate may admit a combo for one session only.
    ranked_cls_sess = sorted(
        ((k, pack(v)) for k, v in by_combo_class_session.items()),
        key=lambda kv: (-kv[1]["expectancy_r"], -kv[1]["n"]),
    )
    by_combo_class_session_ranked = [
        {"combo": combo, "asset_class": klass, "session": sess, **b}
        for (combo, klass, sess), b in ranked_cls_sess
    ]
    # Gate the printed hunt off THIS run's ranks (not the previous report file).
    from forex.memory import preferred_combos

    live_memory = preferred_combos(
        ranked_rows=by_combo_ranked,
        class_rows=by_combo_class_ranked,
        session_rows=by_combo_class_session_ranked,
    )
    # The rows above are candidates. They become the live gate only when they
    # hold on trades that came after the ones they were picked from.
    from forex.config import HUNT_REQUIRE_GATE_CHECK

    chk = gate_check(all_taps)
    candidates = list(live_memory)
    gate_open = bool(chk.get("passes")) or not HUNT_REQUIRE_GATE_CHECK
    if not gate_open:
        live_memory = []
    hunt = hunt_snapshot(histories, lab_memory=live_memory)
    ot_ports = (
        "duet",
        "two_d",
        "ichimoku_lines",
        "macd_power",
        "trend_hunter",
        "u_turn",
    )
    ot_ranked = [
        {"combo": k, **b}
        for k, b in ranked
        if k.split("@", 1)[0] in ot_ports
    ]
    return {
        "generated_at": _ts(),
        "pair_hours": round(pair_hours, 2),
        "cache_pairs": len(histories),
        "n_taps": len(all_taps),
        "exit_mode": mode,
        "costs_applied": with_costs,
        "avg_cost_r": round(
            sum(float(t.get("cost_r") or 0) for t in all_taps) / max(1, len(all_taps)), 4
        ),
        "isolation": {
            "token": "forex/.ot_access_token",
            "cache": "forex/.ot_fx_cache",
            "reports": "forex/data/",
        },
        "overall": pack(all_taps),
        "by_setup": {k: pack(v) for k, v in sorted(by_setup.items())},
        "by_tf": {k: pack(v) for k, v in sorted(by_tf.items())},
        "by_side": {k: pack(v) for k, v in sorted(by_side.items())},
        "by_class": {k: pack(v) for k, v in sorted(by_class.items())},
        "by_session": {k: pack(v) for k, v in sorted(by_session.items())},
        "by_combo_ranked": by_combo_ranked,
        "by_combo_class_ranked": by_combo_class_ranked,
        "by_combo_class_session_ranked": by_combo_class_session_ranked,
        "ot_ports_ranked": ot_ranked,
        "best_positive": [
            {"combo": k, **b}
            for k, b in ranked
            if b["n"] >= 20 and b["expectancy_r"] > 0
        ],
        "gate_check": chk,
        "gate_open": gate_open,
        "gate_candidates": candidates,
        "taps": all_taps,
        "hunter": hunt,
        "note": (
            "Expectancy is R (risk units), net of Olymp Trade's published "
            "commission per pair (the whole cost on the measured demo fills). "
            "A lab trade is the runner's decision: same score on the closed "
            "bar, HTF bias from closed HTF bars, entry at the open of the "
            "first 1m bar after the close, one stop/target/clock "
            "(risk.BASE_PROFILE) planned at that price. "
            "At ~2R, Turtle/breakout systems historically clear edge near 30–40% WR — "
            "hit rate alone is the wrong scoreboard; EV(R) is. "
            "Structural cost gate: a setup is skipped when OT's commission "
            f"exceeds {MAX_COST_R}R of the stop. The whole tape stays negative; "
            "only the gated slice is a candidate, and each move is counted once "
            "(no new sample while that trade is still open). A trade ends at "
            "the last bar before the tape stops; nothing is walked across a "
            "close or a hole in the data. "
            "Live hunt: 5m only, lab +EV combos; rsi_reclaim and 15m blocked. "
            "HTF must agree (not merely 'not opposed'). "
            f"Exit: {EXIT_MODE} (breakeven floor at 1R, then ATR trail). "
            "Olymp Trade Forex/CFD book — not FT OTC. "
            "Scores stored under forex/data/ for the next hunt."
        ),
    }
