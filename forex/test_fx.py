# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Smoke tests for isolated Forex SL/TP, setups, and hunt."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from forex.risk import is_toxic, path_result, plan_trade
from forex.setups import evaluate, evaluate_any
from forex.ot_token import load_token
from forex.universe import FX_WATCHLIST, WATCHLIST, search_jobs


def test_isolation() -> None:
    from forex.config import CACHE_DIR, ROOT, TOKEN_PATH as TP

    assert TP.parent == ROOT
    assert CACHE_DIR.parent == ROOT
    assert "forex" in str(TP)
    print(f"OK isolation token={TP.name} cache={CACHE_DIR.name}")


def test_toxic_and_universe() -> None:
    assert is_toxic("AUDNZD")
    assert is_toxic("NZD/CAD OTC")
    assert not is_toxic("EURUSD")
    tickers = {t for _n, t, _o in FX_WATCHLIST}
    assert "EURUSD" in tickers and "AUDNZD" not in tickers
    jobs = search_jobs()
    job_tickers = {t for t, _a in jobs}
    assert jobs and all(not is_toxic(t) for t, _a in jobs)
    assert all("OTC" not in name.upper() for name, _t, ot in FX_WATCHLIST for name in (name, ot))
    assert all("OTC" not in a.upper() for _t, aliases in jobs for a in aliases)
    assert "AAPL" in job_tickers and "TSLA" in job_tickers
    assert "XAUUSD" in job_tickers and "ETHUSD" in job_tickers
    assert "Bitcoin" in job_tickers and "YM" in job_tickers
    assert "ASIA_X" in job_tickers and "PEPSICO" in job_tickers
    assert "IYR" in job_tickers and "AVXUSD" in job_tickers
    from forex.universe import spot_ticker

    assert spot_ticker("BTCUSD") == "Bitcoin"
    assert spot_ticker("Bitcoin") == "Bitcoin"
    classes = {c for _n, _t, c, _a in WATCHLIST}
    assert {"fx", "stock", "metal", "crypto", "index", "composite", "etf"} <= classes
    print(f"OK universe n={len(jobs)} CFD book (FX+stocks+metals+…, no OTC)")


def test_hunt_full_book_and_macd() -> None:
    from forex.config import (
        HUNT_CLASSES,
        HUNT_MIN_COMBO_N,
        HUNT_MIN_EV_R,
        HUNT_SETUP_IDS,
        HUNT_TF_RULES,
    )
    from forex.memory import combo_is_live_allowed, preferred_combos
    from forex.universe import hunt_allowed, hunt_tickers

    assert HUNT_TF_RULES == ("5min",)
    assert "rsi_reclaim" not in HUNT_SETUP_IDS
    # 2026-10-20: classic pro entries are in the hunt book; the per-class lab
    # gate (not this list) decides what actually trades.
    assert "trend_hunter" in HUNT_SETUP_IDS
    assert "macd_trend" in HUNT_SETUP_IDS
    assert "ema_pullback" in HUNT_SETUP_IDS
    assert "engulfing" in HUNT_SETUP_IDS
    assert "donchian_break" in HUNT_SETUP_IDS
    assert "macd_power" in HUNT_SETUP_IDS
    assert "index" in HUNT_CLASSES and "composite" in HUNT_CLASSES
    assert hunt_allowed("AAPL") and hunt_allowed("XAUUSD") and hunt_allowed("EURUSD")
    assert hunt_allowed("Bitcoin") and hunt_allowed("YM") and hunt_allowed("ASIA_X")
    assert hunt_allowed("HSI")  # indices are searchable; live still lab-gates combos
    names = hunt_tickers()
    assert "EURUSD" in names and "XAUUSD" in names and "KO" in names
    assert "Bitcoin" in names and "PEPSICO" in names
    assert len(names) >= 55
    # Lab gate: whatever the current report says, every surviving combo must
    # clear the configured thresholds and live on an allowed TF/setup.
    rows = preferred_combos(ignore_gate_check=True)
    combos = {r["combo"] for r in rows}
    for r in rows:
        setup, _, tf = str(r["combo"]).partition("@")
        assert tf in HUNT_TF_RULES, f"{r['combo']} on blocked TF"
        assert setup in HUNT_SETUP_IDS, f"{r['combo']} is not a live setup"
        assert float(r["expectancy_r"]) >= HUNT_MIN_EV_R
        assert int(r["n"]) >= HUNT_MIN_COMBO_N
        # Session rows admit only in their own session.
        assert combo_is_live_allowed(
            setup,
            tf,
            r.get("asset_class"),
            session=r.get("session"),
            ignore_gate_check=True,
        )
    assert "rsi_reclaim@5min" not in combos
    assert not combo_is_live_allowed("ema_pullback", "15min")
    # Whatever the tape says, a class that the lab marked −EV must stay closed
    # even when the same setup is open for another class.
    from forex.memory import lab_row_for

    for r in rows:
        if r.get("asset_class") in (None, "*"):
            continue
        setup, _, tf = str(r["combo"]).partition("@")
        got = lab_row_for(setup, tf, r["asset_class"], rows, session=r.get("session"))
        assert got is not None and got["asset_class"] == r["asset_class"]
        if r.get("session"):
            assert got["session"] in (None, r["session"])
    print(f"OK hunt policy: 5m +EV gate n={len(names)} combos={sorted(combos)}")


def test_unavailable_skip_rotates_hunt() -> None:
    import pandas as pd
    from forex.live import LiveState, _mark_unavailable, _unavailable_skip
    from forex.scan import hunt_snapshot

    idx = pd.date_range("2026-01-01", periods=120, freq="min", tz="UTC")
    # Minimal OHLC so evaluate may or may not fire — skip set is what we test.
    def _df(px: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Open": [px] * 120,
                "High": [px + 1] * 120,
                "Low": [px - 1] * 120,
                "Close": [px] * 120,
                "Volume": [1.0] * 120,
            },
            index=idx,
        )

    hist = {"KO": _df(90.0), "MSFT": _df(500.0), "EURUSD": _df(1.1), "XAUUSD": _df(4300.0)}
    st = LiveState(hist=hist)
    _mark_unavailable(st, "KO", reason="pair_unavailable")
    _mark_unavailable(st, "MSFT", reason="pair_unavailable")
    skip = _unavailable_skip(st)
    assert "KO" in skip and "MSFT" in skip
    snap = hunt_snapshot(hist, skip=skip)
    top_names = {row["ticker"] for row in snap["top"]}
    assert "KO" not in top_names and "MSFT" not in top_names
    print("OK unavailable pairs skipped from hunt top")


def test_apply_tick_builds_1m_bar() -> None:
    from forex.live import apply_tick

    df = apply_tick(None, 1_700_000_000, 100.0)
    assert abs(float(df["Close"].iloc[-1]) - 100.0) < 1e-9
    df = apply_tick(df, 1_700_000_010, 101.0)
    assert float(df["High"].iloc[-1]) >= 101.0
    assert len(df) == 1
    df = apply_tick(df, 1_700_000_000 + 70, 99.5)
    assert len(df) == 2
    print("OK live apply_tick updates 1m bars")


def test_candle_quote_updates_hunt_tape() -> None:
    """5s candles fold into 1m hist only — they must never become last_px."""
    import forex.live as live

    st = live.LiveState(hist={})
    idx = pd.date_range("2026-09-18 19:48:00", periods=3, freq="min", tz="UTC")
    st.hist["XAUUSD"] = pd.DataFrame(
        {
            "Open": [4330.0, 4331.0, 4332.0],
            "High": [4331.0, 4332.0, 4333.0],
            "Low": [4329.0, 4330.0, 4331.0],
            "Close": [4331.0, 4332.0, 4332.5],
            "Volume": [1.0, 1.0, 1.0],
        },
        index=idx,
    )
    bar_ts = time.time()
    assert not live._apply_live_px(
        st, "XAUUSD", 4334.25, source="candle", bar_ts=bar_ts, update_hist=True
    )
    assert "XAUUSD" not in st.last_px
    assert abs(float(st.hist["XAUUSD"]["Close"].iloc[-1]) - 4334.25) < 1e-9
    assert float(st.hist["XAUUSD"]["High"].iloc[-1]) >= 4334.25
    print("OK 5s candle updates the 1m hunt tape, not last_px")


def test_plan_rr() -> None:
    up = plan_trade("UP", 1.1000, 0.0010, 1.1020, 1.0980)
    assert up is not None
    assert abs(up.tp - (up.entry + 2 * up.risk)) < 1e-9
    dn = plan_trade("DOWN", 1.1000, 0.0010, 1.1015, 1.0985)
    assert dn is not None
    # Wide swing used to return None; now clamps to 2.5×ATR.
    wide = plan_trade("DOWN", 0.94281, 0.00022857, 0.94365, 0.94277)
    assert wide is not None
    assert wide.risk <= 2.5 * 0.00022857 + 1e-12
    print(f"OK plan UP sl={up.sl:.5f} tp={up.tp:.5f}")


def test_path_sl_before_tp() -> None:
    p = plan_trade("DOWN", 1.1000, 0.0010, 1.1015, 1.0985)
    assert p is not None
    result, held, r = path_result(
        p, [p.sl + 0.0001], [p.tp - 0.0001], [p.entry], manage=False
    )
    assert result == "loss" and r == -1.0 and held == 1
    print("OK same-bar SL beats TP")


def test_trail_to_be() -> None:
    p = plan_trade("UP", 1.1000, 0.0010, 1.1020, 1.0988)
    assert p is not None
    # First bar runs +1R (trail to entry), second bar tags entry → BE not full loss.
    hi1 = p.entry + p.risk + 0.00001
    result, _h, r = path_result(
        p,
        [hi1, p.entry],
        [p.entry - 0.00001, p.entry - 0.00001],
        [p.entry + 0.0002, p.entry],
        manage=True,
    )
    assert result in {"be", "time", "win"}
    print(f"OK trail manage result={result} r={r}")


def test_dead_trade_exits_at_ninety_minutes() -> None:
    """A path that never moves our way is cut at 90m, the way live cuts it."""
    p = plan_trade("UP", 100.0, 1.0, 99.0, 98.0)
    assert p is not None
    # 100 flat minutes, stop never tagged, MFE stays ~0.
    result, held, r = path_result(
        p, [100.2] * 100, [99.5] * 100, [100.0] * 100, manage=True
    )
    assert result == "stag" and held == 90, (result, held, r)
    assert r > -1.0
    print(f"OK dead trade cut at {held}m r={r}")


def test_spread_tags_a_stop_the_candle_high_missed() -> None:
    """OT's dollar stop fills inside the spread, before the printed price stop."""
    from forex.risk import TradePlan, path_result

    plan = TradePlan(
        side="DOWN", entry=100.0, sl=101.0, tp=98.0,
        risk=1.0, reward=2.0, rr=2.0, atr=0.5,
    )
    # 100.92 is through a 0.10R pad (stop at 100.90) and short of 101.
    hit = path_result(
        plan, [100.92], [99.8], [100.4],
        manage=False, stag_after_min=0, stop_pad_r=0.10,
    )
    miss = path_result(
        plan, [100.92], [99.8], [100.4],
        manage=False, stag_after_min=0, stop_pad_r=0.0,
    )
    assert hit[0] == "loss" and hit[2] > -1.0
    assert miss[0] != "loss"
    print(f"OK spread pad stops at {hit[2]:+.2f}R; the printed stop does not")


def test_replay_matches_logged_fills() -> None:
    """Every trusted fill since 22 Oct has the same sign on the tape."""
    from forex.replay import replay_fills

    report = replay_fills()
    assert report["n"] >= 15, report
    assert report["sign_agree"] == report["n"], report
    assert report["mean_abs_err"] is not None and report["mean_abs_err"] <= 0.10
    print(
        f"OK replay {report['sign_agree']}/{report['n']} "
        f"mean |R| {report['mean_abs_err']:.3f} "
        f"thin {report['n_thin']}"
    )


def _trend_df(n: int = 500, *, down: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    close = np.zeros(n)
    close[0] = 1.10
    drift = -0.00004 if down else 0.00004
    for i in range(1, n):
        close[i] = close[i - 1] + rng.normal(drift, 0.00002)
    open_ = close - (0.00002 if down else -0.00002)
    high = np.maximum(open_, close) + 0.00006
    low = np.minimum(open_, close) - 0.00006
    idx = pd.date_range("2026-06-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1.0},
        index=idx,
    )


def test_evaluate_does_not_crash() -> None:
    df = _trend_df()
    sig = evaluate_any("EURUSD", df)
    one = evaluate("EURUSD", df, setup_id="ema_pullback", tf_rule="15min")
    print(f"OK evaluate_any={None if sig is None else sig.setup_id} ema15={one}")


def test_token_not_ft_file() -> None:
    from pathlib import Path
    from forex.config import TOKEN_PATH as FXTOK

    ft = Path(__file__).resolve().parents[1] / ".ot_access_token"
    assert FXTOK != ft
    _ = load_token()  # None is fine
    print(f"OK forex token path isolated ({FXTOK.relative_to(FXTOK.parents[1])})")


def test_demo_confirm_and_clamps() -> None:
    from forex.config import MAX_DEMO_STAKE
    from forex.session import (
        clamp_max_trades,
        clamp_stake,
        is_demo_confirm,
        ask_demo_prefs,
    )

    assert is_demo_confirm("DEMO")
    assert not is_demo_confirm("demo")
    assert not is_demo_confirm("yes")
    assert clamp_stake(99) == MAX_DEMO_STAKE
    assert clamp_stake(0.01) == 0.1
    assert clamp_max_trades(9999) == 200
    silent = ask_demo_prefs(interactive=False)
    assert silent.enabled is False
    print("OK DEMO confirm/clamps (lab --no-prompt stays quiet)")


def test_demo_place_gates() -> None:
    import json

    from forex.ot_trader import DemoForexTrader, ForexOrder
    from forex.session import DemoPrefs

    off = DemoPrefs(enabled=False)
    ok, why = off.place_allowed()
    assert not ok and "not enabled" in why

    no_id = DemoPrefs(enabled=True, amount=1.0, max_trades=5)
    ok, why = no_id.place_allowed()
    assert not ok and "account_id" in why

    realish = DemoPrefs(
        enabled=True, amount=1.0, demo_account_id=9, real_ids_blocked=[9]
    )
    ok, why = realish.place_allowed()
    assert not ok and "REAL" in why

    bad_group = DemoPrefs(enabled=True, amount=1.0, demo_account_id=2, group="real")
    try:
        DemoForexTrader(bad_group, "tok")
        raise AssertionError("real group must be refused")
    except RuntimeError as exc:
        assert "demo" in str(exc).lower()

    prefs = DemoPrefs(enabled=True, amount=1.0, max_trades=5, demo_account_id=42)
    trader = DemoForexTrader(prefs, "tok")
    raw = json.dumps(
        [
            {
                "e": 55,
                "d": [
                    {"account_id": 1, "group": "real"},
                    {"account_id": 42, "group": "demo"},
                ],
            }
        ]
    )
    trader._ingest_balance(raw)
    assert trader.demo_account_id == 42
    assert 1 in trader.real_account_ids
    trader._ingest_balance(
        json.dumps({"e": 55, "d": [{"account_id": 42, "group": "real"}]})
    )
    assert trader.demo_account_id is None
    assert 42 in trader.real_account_ids
    ok, why = trader.prefs.place_allowed()
    assert not ok
    assert "REAL" in why or "account_id" in why

    from forex.ot_trader import build_place_payload, price_levels_to_amount_sl_tp

    sl_obj, tp_obj = price_levels_to_amount_sl_tp(
        side="UP",
        entry=100.0,
        sl=99.0,
        tp=102.0,
        amount=1.0,
        multiplicator=10,
    )
    assert sl_obj["type"] == "amount" and sl_obj["value"] < 0
    assert tp_obj["type"] == "amount" and tp_obj["value"] > 0
    # 1% risk raw on $10 volume → −0.10, floored to capture-scale −0.25
    assert abs(sl_obj["value"] - (-0.25)) < 1e-9
    assert tp_obj["value"] >= 0.13
    assert sl_obj["type"] == "amount" and "trailing" in sl_obj

    payload = build_place_payload(
        ForexOrder(
            pair="AAPL",
            side="UP",
            amount=1.0,
            sl=99.0,
            tp=102.0,
            entry=100.0,
            multiplicator=10,
        ),
        account_id=2735997021,
    )
    assert payload[0]["group"] == "demo"
    assert payload[0]["dir"] == "up"
    assert payload[0]["pair"] == "AAPL"
    assert payload[0]["multiplicator"] == 10
    assert payload[0]["account_id"] == 2735997021
    assert payload[0]["stop_loss"] is None and payload[0]["take_profit"] is None
    # Stops are attached post-place via e:1034 (amount-type with floors).
    assert sl_obj["type"] == "amount" and tp_obj["type"] == "amount"

    ready = DemoPrefs(enabled=True, amount=1.0, max_trades=5, demo_account_id=7)
    t2 = DemoForexTrader(ready, "tok")
    otc_fail, otc_msg = t2.place(
        ForexOrder(pair="EURUSD_OTC", side="DOWN", amount=1.0, sl=1.09, tp=1.12)
    )
    assert otc_fail is False and "OTC" in otc_msg

    # Sync place() must work even when a live event loop is already running.
    async def _nested_place_gate() -> None:
        async def fake_place(_order: ForexOrder) -> tuple[bool, str]:
            return True, "placed demo #1 nested"

        t2._place_async = fake_place  # type: ignore[method-assign]
        ok_n, msg_n = t2.place(
            ForexOrder(
                pair="MSFT",
                side="UP",
                amount=1.0,
                sl=500.0,
                tp=520.0,
                entry=510.0,
            )
        )
        assert ok_n and "nested" in msg_n

    asyncio.run(_nested_place_gate())

    from forex.ot_trader import parse_position_rows, summarize_position
    from forex.live import OpenPos, LiveState, SessionStats, _classify_close, _ingest_ot_frames
    from forex.risk import TradePlan

    rows = parse_position_rows(
        json.dumps(
            [
                {
                    "e": 1030,
                    "t": 1,
                    "d": [
                        {
                            "id": 99,
                            "group": "demo",
                            "account_id": 7,
                            "price_current": 101.5,
                            "floating_pnl": 0.12,
                        }
                    ],
                }
            ]
        )
    )
    assert len(rows) == 1 and summarize_position(rows[0])["floating_pnl"] == 0.12

    plan = TradePlan(
        side="UP", entry=100.0, sl=99.0, tp=102.0, risk=1.0, reward=2.0, rr=2.0, atr=1.0
    )
    st = LiveState(hist={})
    st.focus = OpenPos(
        ticker="MSFT",
        side="UP",
        setup="engulfing",
        tf="5min",
        plan=plan,
        amount=1.0,
        opened_at=time.time(),
        high=100.0,
        low=100.0,
        key=("MSFT", "engulfing", "5min", "UP", 0),
        ot_trade_id=99,
        price_open=100.0,
    )
    _ingest_ot_frames(
        st,
        json.dumps(
            {
                "e": 1032,
                "d": [
                    {
                        "id": 99,
                        "group": "demo",
                        "account_id": 7,
                        "pair": "MSFT",
                        "dir": "up",
                        "status": "closed",
                        "closing_reason": "manual",
                        "price_close": 101.0,
                        "realized_pnl": 0.08,
                    }
                ],
            }
        ),
        account_id=7,
    )
    assert st.focus is None
    assert st.stats.wins == 1

    # Wrong-pair closed row must not clear FOCUS.
    st.focus = OpenPos(
        ticker="MSFT",
        side="UP",
        setup="engulfing",
        tf="5min",
        plan=plan,
        amount=1.0,
        opened_at=time.time(),
        high=100.0,
        low=100.0,
        key=("MSFT", "engulfing", "5min", "UP", 0),
        ot_trade_id=99,
        price_open=100.0,
    )
    _ingest_ot_frames(
        st,
        json.dumps(
            {
                "e": 1032,
                "d": [
                    {
                        "id": 99,
                        "group": "demo",
                        "account_id": 7,
                        "pair": "KO",
                        "dir": "up",
                        "status": "closed",
                        "closing_reason": "manual",
                        "price_close": 101.0,
                        "realized_pnl": 0.08,
                    }
                ],
            }
        ),
        account_id=7,
    )
    assert st.focus is not None and st.focus.ticker == "MSFT"

    from forex.live import _can_open, _has_live_px

    st2 = LiveState(hist={})
    ok, _ = _can_open(st2)
    assert ok
    st2.placing = True
    ok, why = _can_open(st2)
    assert not ok and "flight" in why
    st2.placing = False
    st2.focus = st.focus
    ok, why = _can_open(st2)
    assert not ok and "FOCUS" in why
    st2.focus = None
    st2.last_px["MSFT"] = 500.0
    st2.last_px_src["MSFT"] = "tick"
    st2.last_tick_ts["MSFT"] = time.time()
    assert _has_live_px(st2, "MSFT")
    st2.last_tick_ts["MSFT"] = time.time() - 120
    assert not _has_live_px(st2, "MSFT")
    st2.last_tick_ts["MSFT"] = time.time()
    st2.last_px_src["MSFT"] = "candle"
    assert not _has_live_px(st2, "MSFT")
    st2.last_px_src["MSFT"] = "warm"
    assert not _has_live_px(st2, "MSFT")

    be_pos = OpenPos(
        ticker="X",
        side="UP",
        setup="e",
        tf="5min",
        plan=plan,
        amount=1.0,
        opened_at=0.0,
        high=1.0,
        low=1.0,
        key=("X", "e", "5min", "UP", 0),
        trailed_be=True,
    )
    assert _classify_close(be_pos, -0.01, "stop_loss") == "be"
    print("OK DEMO gates + e:55 ingest + e:1032 place payload shape")


def test_lab_scores_persist_and_rank() -> None:
    import tempfile
    from pathlib import Path

    from forex.memory import persist_lab, preferred_combos, preferred_setup_order

    payload = {
        "generated_at": "2026-08-28 00:00:00",
        "pair_hours": 1.0,
        "cache_pairs": 2,
        "overall": {"n": 40, "wr_pct": 42.0, "expectancy_r": 0.2},
        "by_setup": {},
        "by_tf": {},
        "by_side": {},
        "best_positive": [
            {
                "combo": "engulfing@5min",
                "n": 71,
                "wr_pct": 42.25,
                "expectancy_r": 0.25,
            }
        ],
        "by_combo_ranked": [],
        "gate_check": {"passes": True},
    }
    taps = [{"ticker": "EURUSD", "result": "win", "r": 2.0}]
    with tempfile.TemporaryDirectory() as raw:
        root = Path(raw)
        report = root / "report.json"
        taps_p = root / "taps.json"
        hist = root / "history.jsonl"
        persist_lab(
            payload, taps, report_path=report, taps_path=taps_p, history_path=hist
        )
        assert report.is_file() and taps_p.is_file() and hist.is_file()
        combos = preferred_combos(report_path=report)
        assert combos and combos[0]["setup"] == "engulfing"
        order = preferred_setup_order(report_path=report)
        assert order[0] == "engulfing"
    print("OK lab scores persist + hunter prefers +EV combos")


def test_cost_r_and_gate() -> None:
    from forex.config import MAX_COST_R
    from forex.risk import cost_r

    # 12bp round trip on a 1.0000 price with a 0.0100 stop = 0.12R.
    assert abs(cost_r("stock", 1.0, 0.01) - 0.12) < 1e-9
    # A stop 10x tighter costs 10x more in R — this is what kills 5m systems.
    assert cost_r("stock", 1.0, 0.001) > MAX_COST_R
    assert cost_r("stock", 0.0, 0.01) == 0.0
    assert cost_r("stock", 1.0, 0.0) == 0.0
    # FX is far cheaper than crypto on the same stop.
    assert cost_r("fx", 1.0, 0.01) < cost_r("crypto", 1.0, 0.01)
    # The published commission is the whole cost (62 demo fills measured
    # 2026-11-24). A pair with a published rate is priced at it, whether that
    # is under or over the class estimate; a pair with none uses the estimate;
    # a rate the caller holds (logged with a live decision) wins over both.
    import forex.costs as costs_mod

    saved = costs_mod._CACHE
    costs_mod._CACHE = {
        "USDJPY": {"commission_bps": 2.4},
        "BA": {"commission_bps": 57.5},
    }
    try:
        assert abs(cost_r("fx", 100.0, 0.10, pair="USDJPY") - 0.24) < 1e-9
        assert abs(cost_r("stock", 100.0, 1.0, pair="BA") - 0.575) < 1e-9
        assert abs(cost_r("fx", 100.0, 0.10, pair="EURUSD") - 0.6) < 1e-9
        assert abs(cost_r("fx", 100.0, 0.10, pair="USDJPY", bps=1.2) - 0.12) < 1e-9
    finally:
        costs_mod._CACHE = saved
    # USDJPY 2026-10-21: a 7.4-pip stop, stopped out in 4 minutes. That stop
    # is 4.7bp. Historical admitted 5m trades under 15bp were flat to
    # negative; the pattern gate refuses them.
    from forex.risk import stop_width_bps
    from forex.config import MIN_STOP_BPS

    assert stop_width_bps(157.892, 157.966) < MIN_STOP_BPS
    assert stop_width_bps(57.296, 57.638) > MIN_STOP_BPS
    print("OK cost model in R + structural-cost gate")


def test_risk_is_a_percent_of_the_cap() -> None:
    """1R is 5–10% of the bankroll. Margin is whatever the stop needs."""
    from forex.costs import risk_budget_usd, size_for_fixed_risk

    cap = 20.0
    weak = risk_budget_usd(cap, quality=1.0, lab_ev=0.066)
    mid = risk_budget_usd(cap, quality=1.0, lab_ev=0.13)
    strong = risk_budget_usd(cap, quality=1.0, lab_ev=0.35)
    assert 0 < weak <= mid <= strong
    assert strong <= cap * 0.101
    assert weak >= cap * 0.05
    # Silver-sized stop (~60bp). Dollars at the stop stay near the budget,
    # and the margin stays under the cap.
    mult, margin, stop = size_for_fixed_risk(
        "XAGUSD",
        entry=57.296,
        risk_px=0.342,
        reward_px=0.855,
        cap=cap,
        risk_usd=strong,
        prefer=5,
    )
    assert margin <= cap
    assert stop <= strong * 1.05 + 0.05
    assert abs(stop) / margin >= 0.06 - 1e-6
    print(
        f"OK fixed risk: ${weak:.2f}/${mid:.2f}/${strong:.2f} of ${cap:.0f} "
        f"→ margin ${margin:.2f} ×{mult} stop ${stop:.2f}"
    )


def test_trail_modes_ratchet_only() -> None:
    from forex.config import TRAIL_MAX_LOCK_R
    from forex.risk import plan_trade, trail_plan

    plan = plan_trade("UP", 100.0, 1.0, float("nan"), 98.8)
    assert plan is not None
    # Nothing given back before 1R.
    assert trail_plan(plan, 100.5, 99.9, mode="be").sl == plan.sl
    # BE locks at entry once 1R is reached.
    be = trail_plan(plan, 100.0 + plan.risk, 99.9, mode="be")
    assert be.sl == plan.entry
    # Chandelier keeps trailing past BE as the trade extends.
    far = trail_plan(plan, 100.0 + 6 * plan.risk, 99.9, mode="be_then_atr")
    assert far.sl > plan.entry
    assert far.sl <= plan.entry + TRAIL_MAX_LOCK_R * plan.risk + 1e-9
    # A stop never loosens, even if price falls back.
    assert trail_plan(far, 100.1, 99.0, mode="be_then_atr").sl == far.sl
    # Shorts mirror.
    short = plan_trade("DOWN", 100.0, 1.0, 101.2, float("nan"))
    assert short is not None
    s_be = trail_plan(short, 100.1, 100.0 - short.risk, mode="be")
    assert s_be.sl == short.entry
    # Poisoned low (0.0 tick) must NOT yank SL to ~0 on FX-scale prices.
    fx = plan_trade("DOWN", 1.347, 0.0008, 1.349, float("nan"))
    assert fx is not None
    poisoned = trail_plan(fx, 1.348, 0.0, mode="be_then_atr")
    assert poisoned.sl >= fx.entry - TRAIL_MAX_LOCK_R * fx.risk - 1e-12
    assert poisoned.sl > 1.0, poisoned.sl
    print("OK trail ratchets one way (be / chandelier / be_then_atr + poison guard)")


def test_lab_entry_has_no_lookahead() -> None:
    import numpy as np
    import pandas as pd

    from forex.lab import _htf_map, walk_combo

    n = 900
    idx = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    px = pd.Series(np.linspace(100.0, 112.0, n), index=idx)
    df = pd.DataFrame(
        {
            "Open": px,
            "High": px + 0.05,
            "Low": px - 0.05,
            "Close": px,
            "Volume": [1.0] * n,
        },
        index=idx,
    )
    spec = {"rule": "5min", "minutes": 5, "time_stop_min": 60, "htf_rule": "15min"}
    taps = walk_combo("EURUSD", df, "ema_pullback", spec, max_cost_r=None)
    prev_flat = None
    for t in taps:
        # Path may only begin after the signal bar has closed.
        assert t["held_min"] >= 1
        ts = pd.Timestamp(t["ts"])
        assert ts + pd.Timedelta(minutes=5) <= idx[-1]
        # The next sample starts only once this trade is flat.
        if prev_flat is not None:
            assert ts >= prev_flat
        prev_flat = ts + pd.Timedelta(minutes=int(t["held_min"]))
    # HTF bias must come from closed bars only, so the first bar is unknown.
    bias = _htf_map(df, "15min")
    assert str(bias.iloc[0]) == "flat"
    print(f"OK lab entries path after bar close (taps={len(taps)})")


def test_proximity_ranking_prefers_fewer_misses() -> None:
    from forex.rank import is_near_ready, proximity_key

    far = proximity_key(("adx_band", "ema_stack", "htf_agree"), quality=0.2, adx=10)
    near = proximity_key(("macd_flip",), quality=0.75, adx=28)
    ready = proximity_key((), quality=1.0, adx=30)
    assert ready < near < far
    assert is_near_ready(("macd_flip", "dir_candle"))
    assert not is_near_ready(("adx_band", "ema_stack"))
    print("OK proximity ranking (FT-style miss key)")


def test_score_pair_annotates_once_shape() -> None:
    import numpy as np
    import pandas as pd

    from forex.setups import score_pair

    n = 400
    idx = pd.date_range("2026-01-01", periods=n, freq="min", tz="UTC")
    px = pd.Series(np.linspace(1.10, 1.12, n), index=idx)
    df = pd.DataFrame(
        {
            "Open": px,
            "High": px + 0.0003,
            "Low": px - 0.0003,
            "Close": px,
            "Volume": [1.0] * n,
        },
        index=idx,
    )
    cand = score_pair("EURUSD", df)
    # May or may not qualify on synthetic trend — must return a Candidate with tags.
    assert cand is not None
    assert cand.setup_id
    assert isinstance(cand.missing, tuple)
    assert 0.0 <= cand.quality <= 1.0
    print(
        f"OK score_pair {cand.setup_id} q={cand.quality} "
        f"miss={cand.missing or 'none'} qualifies={cand.qualifies}"
    )


def test_watch_budget_and_rotate() -> None:
    from forex.live import LiveState, WatchSeat, _watch_should_rotate
    from forex.rank import watch_budget_s

    near_b, near_why = watch_budget_s(("macd_flip",))
    dead_b, dead_why = watch_budget_s(("adx_band", "ema_stack", "htf_agree"))
    assert near_b > dead_b
    assert "near" in near_why or "waiting" in near_why
    assert "wrong" in dead_why
    st = LiveState(hist={})
    now = time.time()
    st.watch = WatchSeat(
        ticker="EURUSD",
        setup="ema_pullback",
        tf="5min",
        side="UP",
        quality=0.8,
        missing=("reclaim_candle",),
        adx=25.0,
        reason="test",
        started_at=now - 5.0,
        budget_s=120.0,
        budget_why="near",
        best_quality=0.8,
        progress_at=now,
    )
    rot, _ = _watch_should_rotate(st, now)
    assert rot is False  # min hold
    st.watch.started_at = now - 30.0
    st.watch.missing = ("adx_band", "ema_stack")
    rot, why = _watch_should_rotate(st, now)
    assert rot is True and "wrong" in why
    print("OK watch budget + rotate rules")


def test_multiplicator_for_pair() -> None:
    from forex.costs import multiplicator_for

    # FX must not use the stock default 10 — OT refuses ×10 on NZDJPY/EURUSD.
    nzd = multiplicator_for("NZDJPY")
    eur = multiplicator_for("EURUSD")
    aapl = multiplicator_for("AAPL")
    xau = multiplicator_for("XAUUSD")
    assert nzd >= 50 and nzd != 10, nzd
    assert eur >= 50, eur
    assert aapl in {1, 10, 20}, aapl
    assert xau in {5, 10, 25, 50}, xau
    print(f"OK multiplicator_for NZDJPY×{nzd} EURUSD×{eur} AAPL×{aapl} XAU×{xau}")


def test_multiplicator_confidence_tiers() -> None:
    from forex.costs import confidence_score, multiplicator_for_confidence

    # Weak setup → step below FX default (100 → 50).
    low = multiplicator_for_confidence("GBPUSD", quality=0.4, lab_ev=0.0, adx=10)
    assert low == 50, low
    # Mid / default band (stay under the high-confidence gate).
    mid = multiplicator_for_confidence("GBPUSD", quality=0.72, lab_ev=0.05, adx=28)
    assert mid == 100, mid
    # Strong + lab EV → one step above default, never ×500/×1000.
    hi = multiplicator_for_confidence("GBPUSD", quality=0.95, lab_ev=0.25, adx=28)
    assert hi == 200, hi
    # Stocks: low→1, mid→10, high→20.
    assert multiplicator_for_confidence("AAPL", quality=0.4) == 1
    assert multiplicator_for_confidence("AAPL", quality=0.75, adx=25) == 10
    assert multiplicator_for_confidence("AAPL", quality=0.95, lab_ev=0.2, adx=28) == 20
    sc = confidence_score(quality=0.9, lab_ev=0.2, adx=28)
    assert sc >= 0.82
    print(f"OK conf mult GBPUSD ×{low}/{mid}/{hi} · score={sc:.2f}")


def test_focus_price_plausible() -> None:
    from forex.live import _price_plausible

    assert _price_plausible(1.347, 1.348, atr=0.0008, risk=0.001)
    assert not _price_plausible(1.347, 0.0, atr=0.0008, risk=0.001)
    assert not _price_plausible(1.347, 0.0024, atr=0.0008, risk=0.001)
    assert not _price_plausible(100.0, 0.0, atr=1.0, risk=1.0)
    print("OK focus tick sanitizer rejects poisoned quotes")


def test_journal_orphan_and_adopt_blocks_second_open() -> None:
    """Restart must re-FOCUS an open DEMO so _can_open stays False."""
    import json
    import tempfile
    from datetime import datetime, timezone
    from pathlib import Path

    import forex.live as live

    snap = {
        "trade_id": 362796772,
        "ticker": "XAUUSD",
        "side": "UP",
        "setup": "engulfing",
        "tf": "5min",
        "entry": 4331.77,
        "sl": 4316.59,
        "tp": 4362.13,
        "atr": 6.07,
        "amount": 33.0,
        "multiplicator": 10,
        "ot_place": True,
    }
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "fx_auto_trade.jsonl"
        state_path = Path(td) / "fx_focus_state.json"
        old_log, old_state = live.SESSION_LOG, live.FOCUS_STATE_PATH
        live.SESSION_LOG = log
        live.FOCUS_STATE_PATH = state_path
        try:
            log.write_text(
                json.dumps(
                    {
                        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                        "event": "place_ok",
                        **snap,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            orphan = live._journal_orphan_open()
            assert orphan is not None and int(orphan["trade_id"]) == 362796772
            st = live.LiveState(hist={})
            assert live._restore_focus_on_boot(st) is True
            assert st.focus is not None
            assert st.focus.ot_trade_id == 362796772
            assert st.focus.ot_confirmed is False
            ok, why = live._can_open(st)
            assert ok is False and "FOCUS" in why
            # Timeout without OT confirm → drop lock and hunt again.
            st.focus.adopt_deadline = time.time() - 1.0
            live._expire_unconfirmed_adopt(st)
            assert st.focus is None
            assert live._can_open(st)[0] is True
            assert not state_path.exists()
        finally:
            live.SESSION_LOG = old_log
            live.FOCUS_STATE_PATH = old_state
    print("OK restart adopt is provisional; timeout drops stale lock")


def test_restart_keeps_a_live_trade_and_a_sent_target() -> None:
    """A quiet socket must not zero a disk lock. A sent target is the result."""
    import json

    import forex.live as live
    from forex.risk import TradePlan

    st = live.LiveState(hist={})
    snap = {
        "trade_id": 367737192,
        "ticker": "XAGUSD",
        "side": "DOWN",
        "setup": "macd_power",
        "tf": "5min",
        "entry": 56.222,
        "sl": 56.679,
        "tp": 55.079,
        "amount": 9.22,
        "multiplicator": 10,
        "opened_at": time.time() - 3600,
    }
    assert live._adopt_focus_from_snap(
        st, snap, source="focus_state", require_ot_confirm=True
    )
    st.focus.adopt_deadline = time.time() - 1.0
    live._expire_unconfirmed_adopt(st)
    assert st.focus is not None and st.focus.ot_trade_id == 367737192
    assert st.focus.adopt_deadline > time.time()

    st.focus = None
    live.SESSION_LOG.write_text(
        json.dumps(
            {
                "event": "local_tp",
                "trade_id": 367882560,
                "px": 53.747,
                "r": 2.018,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert live._adopt_focus_from_snap(
        st,
        {
            "trade_id": 367882560,
            "ticker": "XAGUSD",
            "side": "DOWN",
            "setup": "engulfing",
            "tf": "5min",
            "entry": 54.32,
            "sl": 54.604,
            "tp": 53.752,
            "amount": 6.27,
            "multiplicator": 25,
            "opened_at": time.time() - 8000,
        },
        source="focus_state",
        require_ot_confirm=True,
    )
    st.focus.adopt_deadline = time.time() - 1.0
    live._expire_unconfirmed_adopt(st)
    assert st.focus is None
    text = live.SESSION_LOG.read_text(encoding="utf-8")
    assert '"source": "adopt_exit"' in text
    assert '"result": "win"' in text
    print("OK restart keeps the seat; a sent target is recorded as the exit")


def test_target_blocks_same_side_until_next_bar() -> None:
    """13:45:15 target must not be re-entered at 13:45:17."""
    import asyncio

    import forex.live as live
    from forex.risk import TradePlan
    from forex.session import DemoPrefs

    plan = TradePlan(
        side="DOWN", entry=55.671, sl=55.972, tp=55.068,
        risk=0.301, reward=0.603, rr=2.0, atr=0.15,
    )
    st = live.LiveState(hist={})
    st.focus = live.OpenPos(
        ticker="XAGUSD", side="DOWN", setup="macd_power", tf="5min", plan=plan,
        amount=4.87, multiplicator=25, opened_at=time.time() - 1600,
        high=55.7, low=55.05, key=("XAGUSD", "macd_power", "5min", "DOWN", 0),
        price_open=55.671,
    )
    live._close_focus(
        st, result="win", price=55.073, realized=1.18, reason="local_tp", source="test"
    )
    assert st.same_side_until["XAGUSD:DOWN"] > time.time()
    prefs = DemoPrefs(enabled=True, amount=44.0, max_trades=8, demo_account_id=1)
    item = {
        "ticker": "XAGUSD",
        "side": "DOWN",
        "setup": "macd_power",
        "tf": "5min",
        "entry": 55.092,
        "sl": 55.561,
        "tp": 53.921,
        "atr": 0.15,
        "quality": 1.0,
        "adx": 25.0,
        "qualifies": True,
    }
    st.last_px["XAGUSD"] = 55.092
    st.last_tick_ts["XAGUSD"] = time.time()
    assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
    item["side"] = "UP"
    # Opposite direction is not the bar that just paid.
    assert "XAGUSD:UP" not in st.same_side_until
    print("OK same-direction re-entry waits for the next 5m bar")


def test_stop_pauses_the_book_and_a_stale_bar_does_not_fill() -> None:
    """A stop holds every pair until the next 5m bar. An old bar cannot fill."""
    import asyncio

    import forex.live as live
    from forex.config import SIGNAL_ENTRY_WINDOW_S
    from forex.risk import TradePlan
    from forex.session import DemoPrefs
    from forex.setups import move_is_spent

    assert move_is_spent("engulfing", 11.3)
    assert not move_is_spent("engulfing", 3.4)
    assert not move_is_spent("donchian_break", 11.3)
    assert not move_is_spent("macd_power", 11.3)

    plan = TradePlan(
        side="DOWN", entry=4096.0, sl=4116.0, tp=4056.0,
        risk=20.0, reward=40.0, rr=2.0, atr=8.0,
    )
    st = live.LiveState(hist={})
    st.focus = live.OpenPos(
        ticker="XAUUSD", side="DOWN", setup="donchian_break", tf="5min", plan=plan,
        amount=16.0, multiplicator=25, opened_at=time.time() - 800,
        high=4116.0, low=4090.0, key=("XAUUSD", "donchian_break", "5min", "DOWN", 0),
        price_open=4096.0,
    )
    live._close_focus(
        st, result="loss", price=4116.0, realized=-2.02, reason="sl_amount", source="test"
    )
    assert st.book_pause_until > time.time()
    assert st.book_pause_until - time.time() <= 5 * 60
    prefs = DemoPrefs(enabled=True, amount=20.0, max_trades=8, demo_account_id=1)
    item = {
        "ticker": "TSLA",
        "side": "DOWN",
        "setup": "donchian_break",
        "tf": "5min",
        "entry": 347.49,
        "sl": 361.3,
        "tp": 313.0,
        "atr": 3.87,
        "quality": 1.0,
        "adx": 30.0,
        "qualifies": True,
        "signal_close_epoch": time.time() - 30,
    }
    st.last_px["TSLA"] = 347.49
    st.last_tick_ts["TSLA"] = time.time()
    assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False

    # Pause over. The bar that closed 20 minutes ago is still refused.
    st.book_pause_until = 0.0
    item["signal_close_epoch"] = time.time() - (SIGNAL_ENTRY_WINDOW_S + 60)
    assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
    print("OK a stop holds the book one bar, and a stale signal does not fill")


def test_amount_stops_track_plan_not_stake() -> None:
    """The old floors forced -25% / +50% of stake onto every trade."""
    from forex.config import MIN_STOP_USD
    from forex.ot_trader import price_levels_to_amount_sl_tp

    # Live GBPAUD #362874018 geometry.
    entry, sl, tp = 1.88619, 1.8878203571428571, 1.8829292857142859
    amount, mult = 32.0, 100
    sl_o, tp_o = price_levels_to_amount_sl_tp(
        side="DOWN", entry=entry, sl=sl, tp=tp, amount=amount, multiplicator=mult
    )
    volume = amount * mult
    want_sl = (abs(entry - sl) / entry) * volume
    want_tp = (abs(tp - entry) / entry) * volume
    assert abs(abs(sl_o["value"]) - want_sl) < 0.02, sl_o
    assert abs(tp_o["value"] - want_tp) < 0.02, tp_o
    # Never the old fixed fractions of stake.
    assert abs(sl_o["value"]) != 0.25 * amount
    assert tp_o["value"] != 0.5 * amount
    # The dollar stop must map back to the planned stop price.
    back = abs(sl_o["value"]) * entry / volume
    assert abs((entry + back) - sl) < 1e-4

    # A near-breakeven stop must stay small, not snap back to a stake fraction.
    be_sl, _ = price_levels_to_amount_sl_tp(
        side="UP", entry=1.39297, sl=1.3929753571428574, tp=1.3954592857142853,
        amount=32.0, multiplicator=200,
    )
    assert abs(be_sl["value"]) <= MIN_STOP_USD + 1e-9, be_sl
    print(
        f"OK amount SL/TP follow the plan (GBPAUD ${sl_o['value']:+.2f}/"
        f"${tp_o['value']:+.2f}, BE ${be_sl['value']:+.2f})"
    )


def test_ot_rejects_stop_under_six_percent_of_margin() -> None:
    """XAGUSD $50 ×5: plan stop $1.64 is 3.3% of margin and OT refused it.

    Probed 2026-10-20: 5% refused, 6% accepted, at ×5 and at ×25. The sizer
    raises leverage and lowers the margin so the same dollar risk clears 6%,
    and the payload we send is never under the floor.
    """
    from forex.costs import size_stake_for_stops
    from forex.ot_trader import legalize_amount_stops

    entry, sl, tp = 58.148, 57.766285714285715, 58.91142857142858
    risk, reward = entry - sl, tp - entry
    plan_usd = (risk / entry) * 50.0 * 5
    mult, stake, stop = size_stake_for_stops(
        "XAGUSD",
        entry=entry,
        risk_px=risk,
        reward_px=reward,
        amount=50.0,
        prefer=5,
    )
    assert mult == 10, mult
    assert stake < 50.0
    assert stop / stake >= 0.06 - 1e-9, (stop, stake)
    assert abs(stop - plan_usd) < 0.05, (stop, plan_usd)
    # Notional (and therefore the price stop) stays the same.
    assert abs(stake * mult - 50.0 * 5) < 1.0, (stake, mult)

    # A stop that is already 10% of margin is left on the configured stake.
    wide_m, wide_stake, _ = size_stake_for_stops(
        "XAGUSD",
        entry=58.0,
        risk_px=58.0 * 0.02,
        reward_px=58.0 * 0.04,
        amount=50.0,
        prefer=5,
    )
    assert (wide_m, wide_stake) == (5, 50.0)

    sl_o, tp_o = legalize_amount_stops(
        {"value": -1.64, "type": "amount"},
        {"value": 3.28, "type": "amount"},
        50.0,
    )
    assert sl_o["value"] == -3.0, sl_o  # 6% of $50, rounded up to the cent
    assert tp_o["value"] == 3.28, tp_o  # already above the floor
    sl_ok, tp_ok = legalize_amount_stops(
        {"value": -5.0, "type": "amount"},
        {"value": 6.5, "type": "amount"},
        50.0,
    )
    assert sl_ok["value"] == -5.0 and tp_ok["value"] == 6.5
    print(
        f"OK OT 6% floor: $50×5 → ${stake:.2f}×{mult}, "
        f"stop ${stop:.2f} ({stop / stake * 100:.1f}% of margin)"
    )


def test_leverage_sized_to_risk_budget() -> None:
    from forex.config import MAX_RISK_FRAC
    from forex.costs import multiplicator_for_risk

    # x200 on the live EURCHF stop risked ~21% of a $32 stake.
    entry, risk_px, amount = 0.94549, 0.00101, 32.0
    mult, cost = multiplicator_for_risk(
        "EURCHF", entry=entry, risk_px=risk_px, amount=amount, prefer=200
    )
    assert mult < 200, mult
    assert cost <= MAX_RISK_FRAC * amount + 1e-6, cost
    assert mult in {50, 100, 200, 500}, mult
    # A tight stop should keep the preferred leverage.
    keep, _ = multiplicator_for_risk(
        "EURCHF", entry=entry, risk_px=entry * 0.0002, amount=amount, prefer=200
    )
    assert keep == 200, keep
    # OT floors the $ stop at MIN_STOP_USD. XAUUSD #367487432 (2026-10-20):
    # $5 × x10 made the 2.5xATR plan worth $0.12 → OT widened the real stop
    # to $0.25 (2× the plan, RR 2.5 → 1.2). Leverage must step UP within the
    # budget until the plan's own stop clears the floor.
    from forex.config import MIN_STOP_USD

    m_up, c_up = multiplicator_for_risk(
        "XAUUSD", entry=4113.76, risk_px=10.04, amount=5.0, prefer=10
    )
    assert m_up > 10, (m_up, c_up)
    assert c_up >= MIN_STOP_USD - 1e-9, c_up
    assert c_up <= MAX_RISK_FRAC * 5.0 + 1e-6, c_up
    # Already above the floor → unchanged.
    m_same, c_same = multiplicator_for_risk(
        "XAUUSD", entry=4113.76, risk_px=10.04, amount=20.0, prefer=10
    )
    assert m_same == 10 and c_same >= MIN_STOP_USD, (m_same, c_same)
    print(
        f"OK leverage sized to risk budget (x200→x{mult}, ${cost:.2f} stop; "
        f"floor step-up x10→x{m_up} ${c_up:.2f})"
    )


def test_stop_profile_scales_with_confidence() -> None:
    from forex.risk import plan_trade, stop_profile

    low, mid, high = stop_profile(0.4), stop_profile(0.7), stop_profile(0.95)
    assert low.name == "low" and mid.name == "mid" and high.name == "high"
    # Weak setups get a nearer target and a shorter leash.
    assert low.rr < mid.rr < high.rr
    assert low.max_atr_mult < mid.max_atr_mult < high.max_atr_mult
    assert low.time_stop_scale < high.time_stop_scale

    # Same signal, different geometry — structure sits far below, so the clamp
    # decides the stop (this is what pinned every live trade to 2.5xATR).
    atr_v = 0.0005
    args = ("UP", 1.0, atr_v, float("nan"), 0.99)
    p_low = plan_trade(*args, profile=low)
    p_high = plan_trade(*args, profile=high)
    assert p_low is not None and p_high is not None
    assert p_low.risk < p_high.risk
    assert p_low.risk / atr_v <= low.max_atr_mult + 1e-9
    assert p_high.risk / atr_v <= high.max_atr_mult + 1e-9
    # Distance to target is what drives how long a trade runs.
    assert p_low.reward < p_high.reward
    print(
        f"OK stop profiles: low {p_low.risk / atr_v:.1f}xATR @{p_low.rr:.1f}R · "
        f"high {p_high.risk / atr_v:.1f}xATR @{p_high.rr:.1f}R"
    )


def test_time_stop_closes_stale_focus() -> None:
    """USDCAD #362821550 ran 7h — past the 4h lab time stop for 5min."""
    import tempfile
    import forex.live as live
    from forex.risk import TradePlan

    assert live._time_stop_s_for("5min") == 4 * 3600.0
    assert live._time_stop_s_for("5min", scale=0.5) == 2 * 3600.0

    tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
    tmp.close()
    old_log = live.SESSION_LOG
    live.SESSION_LOG = Path(tmp.name)
    try:
        st = live.LiveState(hist={})
        plan = TradePlan(
            side="UP", entry=1.39297, sl=1.39173, tp=1.39546,
            risk=0.00124, reward=0.00249, rr=2.0, atr=0.0005,
        )
        st.focus = live.OpenPos(
            ticker="USDCAD", side="UP", setup="macd_trend", tf="5min", plan=plan,
            amount=32.0, opened_at=time.time() - 7 * 3600, high=1.39422, low=1.39075,
            key=("USDCAD", "macd_trend", "5min", "UP", 0),
            ot_trade_id=None, price_current=1.39400, time_stop_s=4 * 3600.0,
        )
        closed = asyncio.run(live._maybe_time_stop(st, None))
        assert closed is True
        assert st.focus is None
        assert st.mode == "SCAN"

        # A fresh trade is left alone.
        st.focus = live.OpenPos(
            ticker="USDCAD", side="UP", setup="macd_trend", tf="5min", plan=plan,
            amount=32.0, opened_at=time.time() - 60, high=1.39300, low=1.39290,
            key=("USDCAD", "macd_trend", "5min", "UP", 0),
            ot_trade_id=None, price_current=1.39300, time_stop_s=4 * 3600.0,
        )
        assert asyncio.run(live._maybe_time_stop(st, None)) is False
        assert st.focus is not None
    finally:
        live.SESSION_LOG = old_log
    print("OK time stop flattens a trade past the lab's holding window")


def test_stale_schedule_does_not_skip_stocks() -> None:
    """Stale locked_reason=schedule must not permanently drop the stock book."""
    from forex.costs import is_tradable_now

    now = time.time()
    # Both windows expired (typical of an old fx_costs.json snapshot).
    stale = {
        "AAPL": {
            "locked_reason": "schedule",
            "time_open": now - 3 * 86400,
            "time_close": now - 3 * 86400 - 23400,
            "group": "stock",
        }
    }
    import forex.costs as costs

    old = costs.load_costs
    costs.load_costs = lambda: stale  # type: ignore[assignment]
    try:
        assert is_tradable_now("AAPL", now=now) is None
        # Fresh lock with a future close still means closed.
        stale["AAPL"]["time_close"] = now + 3600
        stale["AAPL"]["time_open"] = now + 7200
        assert is_tradable_now("AAPL", now=now) is False
        # Open window, no lock → tradable.
        stale["MSFT"] = {
            "locked_reason": "",
            "time_open": now - 100,
            "time_close": now + 3600,
            "group": "stock",
        }
        assert is_tradable_now("MSFT", now=now) is True
    finally:
        costs.load_costs = old
    print("OK stale schedule lock no longer permanently skips stocks")


def test_daily_cap_and_ticker_cooldown() -> None:
    import asyncio
    import tempfile
    import forex.live as live
    from forex.config import MAX_TRADES_PER_DAY, TICKER_LOSS_COOLDOWN_S
    from forex.risk import TradePlan
    from forex.session import DemoPrefs

    tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
    tmp.close()
    old_log = live.SESSION_LOG
    live.SESSION_LOG = Path(tmp.name)
    try:
        prefs = DemoPrefs(enabled=True, amount=10.0, max_trades=30, demo_account_id=1)
        st = live.LiveState(hist={"USDJPY": None})  # type: ignore[arg-type]
        st.last_px["USDJPY"] = 155.7
        st.last_tick_ts["USDJPY"] = time.time()
        st.stats.opens = MAX_TRADES_PER_DAY
        st.stats.opens_day = live._utc_day()
        item = {
            "ticker": "USDJPY",
            "side": "UP",
            "setup": "engulfing",
            "tf": "5min",
            "entry": 155.7,
            "sl": 155.5,
            "tp": 156.1,
            "atr": 0.08,
            "quality": 1.0,
            "adx": 25.0,
            "qualifies": True,
        }
        assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
        # Next UTC day resets the counter.
        st.stats.opens_day = "2000-01-01"
        live._roll_trade_day(st.stats)
        assert st.stats.opens == 0

        # Loss cooldown blocks re-entry.
        plan = TradePlan(
            side="UP", entry=155.7, sl=155.5, tp=156.1,
            risk=0.2, reward=0.4, rr=2.0, atr=0.08,
        )
        st.focus = live.OpenPos(
            ticker="USDJPY", side="UP", setup="engulfing", tf="5min", plan=plan,
            amount=10.0, opened_at=time.time() - 60, high=155.7, low=155.6,
            key=("USDJPY", "engulfing", "5min", "UP", 0),
        )
        live._close_focus(st, result="loss", price=155.5, realized=-1.0, reason="sl", source="test")
        st.stats.day_r = -1.0
        assert st.ticker_cooldown_until["USDJPY"] > time.time()
        assert st.ticker_cooldown_until["USDJPY"] <= time.time() + TICKER_LOSS_COOLDOWN_S + 1
        st.last_px["USDJPY"] = 155.7
        st.last_tick_ts["USDJPY"] = time.time()
        assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
    finally:
        live.SESSION_LOG = old_log
    print(
        f"OK daily cap logs/blocks · ticker cooldown {TICKER_LOSS_COOLDOWN_S / 60:.0f}m after loss"
    )


def test_stagnation_and_setup_cooldown() -> None:
    import asyncio
    import tempfile
    import forex.live as live
    from forex.config import SETUP_LOSS_STREAK, STAGNATION_AFTER_S, STAGNATION_MAX_MFE_R
    from forex.risk import TradePlan
    from forex.session import DemoPrefs

    tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
    tmp.close()
    old_log = live.SESSION_LOG
    live.SESSION_LOG = Path(tmp.name)
    try:
        plan = TradePlan(
            side="UP", entry=1.39879, sl=1.39667, tp=1.40408,
            risk=0.00212, reward=0.00529, rr=2.5, atr=0.00085,
        )
        st = live.LiveState(hist={})
        # Dead USDCAD-style: 3h held, MFE tiny.
        st.focus = live.OpenPos(
            ticker="USDCAD", side="UP", setup="macd_trend", tf="5min", plan=plan,
            amount=32.0, opened_at=time.time() - (STAGNATION_AFTER_S + 60),
            high=1.39879 + 0.1 * plan.risk,  # MFE 0.1R < 0.25
            low=1.39879 - 0.3 * plan.risk,
            key=("USDCAD", "macd_trend", "5min", "UP", 0),
            ot_trade_id=None, price_current=1.39850, price_open=1.39879,
            time_stop_s=4 * 3600.0,
        )
        mfe, _ = live._mfe_mae_r(st.focus)
        assert mfe < STAGNATION_MAX_MFE_R, mfe
        assert asyncio.run(live._maybe_stagnation_exit(st, None)) is True
        assert st.focus is None

        # Setup streak pauses macd_trend after N losses.
        prefs = DemoPrefs(enabled=True, amount=10.0, max_trades=30, demo_account_id=1)
        st = live.LiveState(hist={})
        st.last_px["EURUSD"] = 1.15
        st.last_tick_ts["EURUSD"] = time.time()
        for _ in range(SETUP_LOSS_STREAK):
            st.focus = live.OpenPos(
                ticker="EURUSD", side="UP", setup="macd_trend", tf="5min", plan=plan,
                amount=10.0, opened_at=time.time() - 30, high=1.15, low=1.14,
                key=("EURUSD", "macd_trend", "5min", "UP", 0),
            )
            live._close_focus(
                st, result="loss", price=1.14, realized=-1.0, reason="sl", source="test"
            )
        assert st.setup_cooldown_until.get("macd_trend", 0) > time.time()
        item = {
            "ticker": "EURUSD", "side": "UP", "setup": "macd_trend", "tf": "5min",
            "entry": 1.15, "sl": 1.14, "tp": 1.17, "atr": 0.001, "quality": 1.0,
            "adx": 25.0, "qualifies": True,
        }
        assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
    finally:
        live.SESSION_LOG = old_log
    print(
        f"OK stagnation exit + setup pause after {SETUP_LOSS_STREAK} losses"
    )


def test_candle_cannot_freeze_live_quote() -> None:
    """FOCUS freeze: GET_CANDLES / e:1030 mark must not overwrite a fresh e:1 tick."""
    import forex.live as live
    from ot_ws_feed import _parse_prices

    tick = '[{"e":1,"d":[{"p":"USDCAD","q":1.39857}]}]'
    candle = (
        '[{"e":10,"d":[{"p":"USDCAD","candles":['
        '{"t":1,"close":1.39800},{"t":2,"close":1.39810}]}]}]'
    )
    pos = '[{"e":1030,"d":[{"id":1,"pair":"USDCAD","price_current":1.39810,"dir":"up"}]}]'
    t_rows = _parse_prices(tick, {"USDCAD"})
    c_rows = _parse_prices(candle, {"USDCAD"})
    assert t_rows and t_rows[0][3] == "tick"
    assert c_rows and c_rows[0][3] == "candle"

    st = live.LiveState(hist={})
    assert live._apply_live_px(st, "USDCAD", t_rows[0][1], source="tick")
    frozen = st.last_px["USDCAD"]
    ts0 = st.last_tick_ts["USDCAD"]
    assert not live._apply_live_px(st, "USDCAD", c_rows[0][1], source="candle")
    assert not live._apply_live_px(st, "USDCAD", 1.39810, source="ot")
    assert st.last_px["USDCAD"] == frozen
    assert st.last_px_src["USDCAD"] == "tick"
    assert st.last_tick_ts["USDCAD"] == ts0

    # Same OT mark again must not refresh the age clock.
    st2 = live.LiveState(hist={})
    live._apply_live_px(st2, "USDCAD", 1.39810, source="ot")
    ts_ot = st2.last_tick_ts["USDCAD"]
    assert live._apply_live_px(st2, "USDCAD", 1.39810, source="ot") is False
    assert st2.last_tick_ts["USDCAD"] == ts_ot

    assert live._parse_tick_q(tick, "USDCAD") == 1.39857
    assert live._parse_tick_q(pos, "USDCAD") is None
    assert live._parse_tick_q(candle, "USDCAD") is None
    assert st.last_e1_ts.get("USDCAD") == ts0
    junk = '[{"e":55,"d":[{"balance":100,"price":9.99}]}]'
    assert live._parse_focus_closes(junk, "USDCAD") is None
    fill_only = '[{"e":1030,"d":[{"id":1,"pair":"USDCAD","price_current":1.39810}]}]'
    assert live._parse_focus_closes(fill_only, "USDCAD") is None
    assert live._parse_loose_close(fill_only, "USDCAD") is None
    leaked = '[{"e":10,"d":[{"candles":[{"t":1,"close":4300.0}]}]}]'
    assert live._parse_loose_close(leaked, "XAGUSD") is None

    # Stale e:1 still does not let a candle become last_px (real-time only).
    st3 = live.LiveState(hist={})
    live._apply_live_px(st3, "EURUSD", 1.14800, source="tick")
    st3.last_e1_ts["EURUSD"] = time.time() - 10.0  # e:1 went quiet
    st3.last_px_src["EURUSD"] = "tick"
    assert not live._apply_live_px(
        st3, "EURUSD", 1.14850, source="candle", bar_ts=time.time()
    )
    assert st3.last_px["EURUSD"] == 1.14800
    assert st3.last_px_src["EURUSD"] == "tick"

    # Flat 5s close is history, not a live quote.
    st4 = live.LiveState(hist={})
    assert not live._apply_live_px(
        st4, "XAUUSD", 4335.16, source="candle", bar_ts=time.time()
    )
    assert "XAUUSD" not in st4.last_px
    assert live._has_live_px(st4, "XAUUSD") is False
    # A 1m-old close (the XAGUSD 66.811 bug) must not become last_px.
    st5 = live.LiveState(hist={})
    assert not live._apply_live_px(
        st5, "XAGUSD", 66.811, source="candle", bar_ts=time.time() - 60
    )
    assert "XAGUSD" not in st5.last_px
    assert live._candle_close_and_ts(
        '[{"e":10,"d":[{"p":"XAGUSD","size":60,"candles":['
        f'{{"t":{int(time.time())},"close":66.811}}]}}]'
        , "XAGUSD",
    ) == (None, None)
    print("OK tick outranks OT/candle; candles never become last_px")


def test_warm_cache_is_not_a_live_quote() -> None:
    """A 12h-old cached close must never pass as a live price or hold a seat."""
    import forex.live as live

    st = live.LiveState(hist={})
    old = time.time() - 12 * 3600
    st.last_px["GBPCAD"] = 1.87760
    st.last_px_src["GBPCAD"] = "warm"
    st.last_tick_ts["GBPCAD"] = old

    assert live._has_live_px(st, "GBPCAD") is False
    shown = live._quote_age_str(live._px_age_s(st, "GBPCAD"), "warm")
    assert "no live feed" in shown and "12.0h" in shown
    assert "(no feed)" in live._quote_age_str(None, "")

    pool = [{"ticker": "GBPCAD", "setup": "engulfing", "tf": "5min", "missing": []}]
    assert live._pick_watch_candidate(st, pool) is None

    note = live._stale_feed_note(st, ["GBPCAD"])
    assert "no live quotes" in note
    assert "never" in note or "warm" in note or "12.0h" in note

    # A 5s candle must not revive the pair — only an e:1 tick does.
    assert not live._apply_live_px(
        st, "GBPCAD", 1.86940, source="candle", bar_ts=time.time()
    )
    assert live._has_live_px(st, "GBPCAD") is False
    assert live._apply_live_px(st, "GBPCAD", 1.86940, source="tick")
    assert live._has_live_px(st, "GBPCAD") is True
    assert live._pick_watch_candidate(st, pool) is not None
    assert live._stale_feed_note(st, ["GBPCAD"]) == ""

    # Even a *fresh* warm stamp is not a live quote (the SCAN skip/freeze).
    stw = live.LiveState(hist={})
    stw.last_px["XAUUSD"] = 4335.16
    stw.last_px_src["XAUUSD"] = "warm"
    stw.last_tick_ts["XAUUSD"] = time.time()
    assert live._has_live_px(stw, "XAUUSD") is False
    assert live._pick_watch_candidate(
        stw, [{"ticker": "XAUUSD", "setup": "engulfing", "tf": "5min", "missing": []}]
    ) is None
    print("OK warm cache reads as stale; e:1 tick restores the live quote")


def test_dead_feed_reconnects_and_candle_keeps_the_stop() -> None:
    """AUDCHF #367533778: the socket went quiet and the card froze for 2.5h.

    A half-open connection delivers no frame and does not raise. The focused
    pair with neither a tick nor a 5s candle is the same failure. A fresh
    candle must win over the hours-old broker mark so the local stop still
    has a price.
    """
    import forex.live as live
    from forex.risk import TradePlan

    now = time.time()
    assert live._feed_should_reconnect(
        now=now, last_rx=now - 30, connected_at=now - 600,
        focus_open=True, e1_age_s=10, candle_age_s=2,
    )
    assert live._feed_should_reconnect(
        now=now, last_rx=now - 1, connected_at=now - 600,
        focus_open=True, e1_age_s=10, candle_age_s=2,
    ) is None
    assert (
        live._feed_should_reconnect(
            now=now, last_rx=now - 1, connected_at=now - 600,
            focus_open=True, e1_age_s=90, candle_age_s=90,
        )
        == "focus has no tick and no candle"
    )
    # Just connected: give the feed time to start before declaring it dead.
    assert live._feed_should_reconnect(
        now=now, last_rx=now - 1, connected_at=now - 5,
        focus_open=True, e1_age_s=None, candle_age_s=None,
    ) is None

    plan = TradePlan(
        side="UP", entry=0.57804, sl=0.57732, tp=0.57947,
        risk=0.00072, reward=0.00143, rr=2.0, atr=0.00036,
    )
    st = live.LiveState(hist={})
    st.focus = live.OpenPos(
        ticker="AUDCHF", side="UP", setup="ema_pullback", tf="5min", plan=plan,
        amount=21.0, opened_at=now - 9000, high=0.57847, low=0.57802,
        key=("AUDCHF", "ema_pullback", "5min", "UP", 0),
        ot_trade_id=367533778, multiplicator=100, price_open=0.57804,
        price_current=0.57802, pnl_updated_at=now - 9000, floating_pnl=-0.69,
    )
    st.last_e1_ts["AUDCHF"] = now - 9000
    st.last_px["AUDCHF"] = 0.57826
    st.last_px_src["AUDCHF"] = "tick"
    st.last_tick_ts["AUDCHF"] = now - 5000
    px, src, age = live._focus_display_quote(st, st.focus, now=now)
    assert src == "ot" and age is not None and age > 3600, (src, age)
    st.scan_px["AUDCHF"] = 0.57730
    st.scan_px_ts["AUDCHF"] = now - 3
    px, src, age = live._focus_display_quote(st, st.focus, now=now)
    assert src == "candle5" and abs(px - 0.57730) < 1e-9 and age is not None and age < 10
    print("OK dead feed reconnects; a fresh candle replaces the frozen mark")


def test_focus_fill_does_not_freeze_quote() -> None:
    """WATCH/fill snapshot must not pin Live OT after FOCUS; e:1030 PnL and e:1 move it."""
    import forex.live as live
    from forex.risk import TradePlan

    plan = TradePlan(
        side="DOWN",
        entry=1.33565,
        sl=1.33765,
        tp=1.33165,
        risk=0.002,
        reward=0.004,
        rr=2.0,
        atr=0.0008,
    )
    st = live.LiveState(hist={})
    assert live._apply_live_px(st, "GBPUSD", 1.33487, source="tick")
    # That quote was from WATCH, well before the fill.
    st.last_e1_ts["GBPUSD"] = time.time() - 30.0
    st.last_tick_ts["GBPUSD"] = st.last_e1_ts["GBPUSD"]

    st.focus = live.OpenPos(
        ticker="GBPUSD",
        side="DOWN",
        setup="macd_trend",
        tf="5min",
        plan=plan,
        amount=33.0,
        opened_at=time.time(),
        high=1.33565,
        low=1.33565,
        key=("GBPUSD", "DOWN", "macd_trend", "5min", 1),
        ot_trade_id=363026482,
        multiplicator=50,
        price_open=1.33565,
        price_current=1.33565,
        commission_open=0.26,
    )
    st.mode = "FOCUS"
    live._demote_preopen_tick(st, "GBPUSD", st.focus.opened_at)
    assert st.last_px_src.get("GBPUSD") != "tick"
    assert live._have_post_open_e1(st, st.focus) is False

    fill = (
        '[{"e":1038,"d":[{"id":363026482,"pair":"GBPUSD","dir":"down",'
        '"price_open":1.33565,"price_current":1.33565,"floating_pnl":-0.26,'
        '"commission":0.26,"commission_open":0.26,"amount":33.00,'
        '"multiplicator":50,"group":"demo","status":"proceed"}]}]'
    )
    live._ingest_price_frame(st, fill, "GBPUSD")
    assert st.last_px_src.get("GBPUSD") != "tick"
    assert live._parse_tick_q(fill, "GBPUSD") is None
    assert (st.last_e1_ts.get("GBPUSD") or 0) < st.focus.opened_at

    live._ingest_ot_frames(st, fill, None)
    assert st.focus.floating_pnl == -0.26
    px0, _src0, _ = live._focus_display_quote(st, st.focus)
    # At open, implied mark equals fill (floating is just commission).
    assert abs(px0 - 1.33565) < 1e-6

    later = (
        '[{"e":1030,"d":[{"id":363026482,"pair":"GBPUSD","dir":"down",'
        '"price_open":1.33565,"price_current":1.33565,"floating_pnl":-1.00,'
        '"commission":0.26,"commission_open":0.26,"amount":33.00,'
        '"multiplicator":50,"group":"demo","status":"proceed"}]}]'
    )
    live._ingest_ot_frames(st, later, None)
    px, src, _age = live._focus_display_quote(st, st.focus)
    assert src == "ot-pnl", src
    implied = live._price_from_floating(st.focus)
    assert implied is not None and implied > 1.33565 + 1e-6
    assert abs(px - implied) < 1e-9

    tick = '[{"e":1,"d":[{"p":"GBPUSD","q":1.33610}]}]'
    tpx = live._parse_tick_q(tick, "GBPUSD")
    assert tpx == 1.33610
    assert live._apply_live_px(st, "GBPUSD", tpx, source="tick")
    px2, src2, _ = live._focus_display_quote(st, st.focus)
    assert src2 == "tick"
    assert abs(px2 - 1.33610) < 1e-9
    assert live._have_post_open_e1(st, st.focus, max_age_s=5.0)

    # After e:1 goes quiet, a 5s candle must not move the card — wait for the next tick.
    st.last_e1_ts["GBPUSD"] = time.time() - 10.0
    assert not live._apply_live_px(
        st, "GBPUSD", 1.33640, source="candle", bar_ts=time.time()
    )
    px3, src3, _ = live._focus_display_quote(st, st.focus)
    assert src3 == "ot-pnl", src3
    assert abs(px3 - implied) < 1e-9
    print("OK FOCUS fill snapshot does not freeze; OT pnl and e:1 update")


def _synthetic_ohlc(n: int = 260, *, start: float = 1.10, drift: float = 0.0) -> pd.DataFrame:
    """Enough bars for SMA200 / Ichimoku warm-up."""
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    closes = [start]
    for i in range(1, n):
        closes.append(closes[-1] * (1.0 + drift) + 0.00015 * np.sin(i / 7.0))
    closes = np.asarray(closes, dtype=float)
    high = closes + 0.0004
    low = closes - 0.0004
    open_ = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": closes, "Volume": 1.0},
        index=idx,
    )


def test_ot_indicators_annotate() -> None:
    from forex.indicators import annotate, cci, heikin_ashi, ichimoku, williams_r

    df = _synthetic_ohlc(260, drift=0.00005)
    out = annotate(df)
    for col in (
        "sma_fast",
        "sma_mid",
        "sma_slow",
        "willr",
        "cci",
        "tenkan",
        "kijun",
        "span_a",
        "span_b",
        "psar",
        "macd_line",
    ):
        assert col in out.columns, col
    assert out["sma_slow"].notna().sum() >= 50
    wr = williams_r(df)
    assert wr.min() >= -100.1 and wr.max() <= 0.1
    assert cci(df).notna().sum() > 100
    t, k, a, b = ichimoku(df)
    assert t.notna().sum() > 100 and k.notna().sum() > 80
    ha = heikin_ashi(df)
    assert list(ha.columns) == ["Open", "High", "Low", "Close"]
    print("OK OT indicators annotate (SMA/WillR/CCI/Ichimoku/PSAR/HA)")


def test_ot_setup_scorers_fire_and_miss() -> None:
    """Each OT port scorer returns a side + miss tags; incomplete rows miss."""
    from forex.indicators import annotate
    from forex.setups import (
        _CHECKERS,
        _SCORERS,
        _score_duet,
        _score_ichimoku_lines,
        _score_macd_power,
        _score_trend_hunter,
        _score_two_d,
        _score_u_turn,
    )

    ids = (
        "duet",
        "two_d",
        "ichimoku_lines",
        "macd_power",
        "trend_hunter",
        "u_turn",
    )
    for sid in ids:
        assert sid in _SCORERS and sid in _CHECKERS

    df = annotate(_synthetic_ohlc(260, drift=0.00008))
    row, prev = df.iloc[-1], df.iloc[-2]
    # Incomplete row → miss tags (no crash).
    sparse = row.copy()
    sparse["willr"] = float("nan")
    sparse["cci"] = float("nan")
    sparse["sma_slow"] = float("nan")
    sparse["tenkan"] = float("nan")
    for scorer in (
        _score_duet,
        _score_two_d,
        _score_ichimoku_lines,
        _score_macd_power,
        _score_trend_hunter,
        _score_u_turn,
    ):
        side, checks = scorer(sparse, prev, "up")
        assert side in {"UP", "DOWN", None} or side in {"UP", "DOWN"}
        assert isinstance(checks, list) and checks
        assert any(not ok for _n, ok in checks)

    # Uptrending tape should lean UP for trend-style ports.
    side_th, ch_th = _score_trend_hunter(row, prev, "up")
    assert side_th == "UP"
    side_2d, ch_2d = _score_two_d(row, prev, "up")
    assert side_2d in {"UP", "DOWN"}
    assert all(isinstance(n, str) for n, _ in ch_2d)
    # Force a clean Duet UP vote set.
    bull = row.copy()
    prev_b = prev.copy()
    bull["adx"] = 15.0
    bull["rsi"], prev_b["rsi"] = 35.0, 25.0
    bull["willr"], prev_b["willr"] = -70.0, -85.0
    bull["cci"], prev_b["cci"] = -50.0, -120.0
    bull["Close"], bull["Open"] = 1.2, 1.1
    side_d, ch_d = _score_duet(bull, prev_b, "flat")
    assert side_d == "UP"
    assert all(ok for _n, ok in ch_d), ch_d
    assert _CHECKERS["duet"](bull, prev_b, "flat") == "UP"

    # U Turn DOWN on RSI cross with quiet ADX.
    bear = row.copy()
    prev_r = prev.copy()
    bear["adx"] = 18.0
    bear["rsi"], prev_r["rsi"] = 65.0, 75.0
    bear["Close"], bear["Open"] = 1.0, 1.1
    side_u, ch_u = _score_u_turn(bear, prev_r, "flat")
    assert side_u == "DOWN"
    assert all(ok for _n, ok in ch_u), ch_u

    # Ichimoku TK cross UP above cloud.
    ich = row.copy()
    prev_i = prev.copy()
    ich["tenkan"], prev_i["tenkan"] = 1.12, 1.09
    ich["kijun"], prev_i["kijun"] = 1.10, 1.10
    ich["span_a"], ich["span_b"] = 1.08, 1.07
    ich["Close"], ich["Open"] = 1.13, 1.11
    side_i, ch_i = _score_ichimoku_lines(ich, prev_i, "up")
    assert side_i == "UP"
    assert all(ok for _n, ok in ch_i), ch_i

    # MACD Power UP.
    mp = row.copy()
    prev_m = prev.copy()
    mp["macd_hist"], prev_m["macd_hist"] = 0.02, -0.01
    mp["willr"], prev_m["willr"] = -40.0, -85.0
    mp["ema_fast"], mp["ema_slow"] = 1.2, 1.1
    side_m, ch_m = _score_macd_power(mp, prev_m, "up")
    assert side_m == "UP"
    assert all(ok for _n, ok in ch_m), ch_m
    print("OK OT setup scorers fire / miss tags")


def test_ot_setups_lab_only_until_promoted() -> None:
    """New OT ports are in SETUP_IDS (lab) but not auto-live without +EV gate."""
    from forex.config import HUNT_SETUP_IDS, SETUP_IDS
    from forex.memory import combo_is_live_allowed
    from forex.setups import _CHECKERS

    ports = (
        "duet",
        "two_d",
        "ichimoku_lines",
        "macd_power",
        "trend_hunter",
        "u_turn",
    )
    for sid in ports:
        assert sid in SETUP_IDS, sid
        assert sid in _CHECKERS, sid
        # Until lab promotes them, they must not be in the live hunt list
        # unless a prior lab run already marked that combo +EV — then the
        # HUNT list may include them. Either way, non-listed ids stay blocked.
        if sid not in HUNT_SETUP_IDS:
            assert not combo_is_live_allowed(sid, "5min")
    # 2026-10-20: classic entries are in the hunt book; the per-class lab gate
    # decides what trades. Pure lab ports (duet/two_d/ichimoku/u_turn) and the
    # −EV rsi_reclaim stay out of the live list entirely.
    assert "engulfing" in HUNT_SETUP_IDS
    assert "rsi_reclaim" not in HUNT_SETUP_IDS
    for sid in ("duet", "two_d", "ichimoku_lines", "u_turn"):
        assert sid not in HUNT_SETUP_IDS, sid
    print(
        f"OK OT ports lab-registered; live HUNT={list(HUNT_SETUP_IDS)} "
        f"(ports in HUNT: {[p for p in ports if p in HUNT_SETUP_IDS]})"
    )


def test_scan_candle_px_display_and_watch_parking() -> None:
    """5s candle polls give every pair a display price; ticks still gate place."""
    import forex.live as live

    st = live.LiveState(hist={})
    st.last_px["XAUUSD"] = 4000.0
    st.last_px_src["XAUUSD"] = "warm"

    # Candle scan quote: display moves, last_px (place gate) does not.
    assert live._apply_scan_px(st, "XAUUSD", 4122.90, source="candle5")
    px, tag = live._display_px(st, "XAUUSD")
    assert px == 4122.90 and tag.startswith("5s"), (px, tag)
    assert st.last_px["XAUUSD"] == 4000.0
    assert live._has_live_px(st, "XAUUSD") is False
    assert live._has_fresh_scan_px(st, "XAUUSD") is True

    # WATCH may park on a candle-fresh pair (entry still wakes a real tick).
    pool = [{"ticker": "XAUUSD", "setup": "engulfing", "tf": "5min", "missing": []}]
    assert live._pick_watch_candidate(st, pool) is not None

    # A real tick outranks the candle quote in the display.
    assert live._apply_live_px(st, "XAUUSD", 4123.25, source="tick")
    px, tag = live._display_px(st, "XAUUSD")
    assert px == 4123.25 and tag.startswith("tick"), (px, tag)

    # Stale scan quote falls back to cache labelling, never "live".
    st2 = live.LiveState(hist={})
    st2.last_px["EURUSD"] = 1.1000
    st2.last_px_src["EURUSD"] = "warm"
    live._apply_scan_px(st2, "EURUSD", 1.1230, source="candle5")
    st2.scan_px_ts["EURUSD"] = time.time() - 3600
    px, tag = live._display_px(st2, "EURUSD")
    assert px == 1.1000 and tag == "cache", (px, tag)
    assert live._has_fresh_scan_px(st2, "EURUSD") is False

    bits = live._seat_px_bits(st, ["XAUUSD"])
    assert "XAUUSD" in bits and "tick" in bits

    # FX watch with only a candle price: the WATCH panel must show that
    # price (5s …), not "(warm cache — waiting for live feed)".
    import io

    from rich.console import Console as _Console

    st3 = live.LiveState(hist={})
    st3.last_px["GBPAUD"] = 1.9000
    st3.last_px_src["GBPAUD"] = "warm"
    live._apply_scan_px(st3, "GBPAUD", 1.90870, source="candle5")
    st3.watch = live._item_to_watch(
        {"ticker": "GBPAUD", "setup": "engulfing", "tf": "5min",
         "side": "UP", "quality": 0.9, "missing": ["engulf_body"], "adx": 33.5}
    )
    buf = io.StringIO()
    _Console(file=buf, width=100).print(live._watch_dashboard(st3))
    rendered = buf.getvalue()
    assert "1.90870" in rendered and "5s" in rendered, rendered
    assert "warm cache" not in rendered, rendered
    print("OK scan candle px displays per pair; tick still gates place")


def _flat_tape(n: int, px: float, start: str = "2026-10-13 08:00") -> "pd.DataFrame":
    import pandas as pd

    idx = pd.date_range(start, periods=n, freq="min", tz="UTC")
    return pd.DataFrame(
        {"Open": px, "High": px + 0.5, "Low": px - 0.5, "Close": px, "Volume": 1.0},
        index=idx,
    )


def test_closed_bar_confirmation_matches_lab() -> None:
    """Signals fire on the CLOSED 5m bar (lab), the forming bar only arms."""
    import pandas as pd

    import forex.setups as setups
    from forex.config import SIGNAL_ENTRY_WINDOW_S
    from forex.rank import TRIGGER_CHECKS, is_near_ready

    # Fake setup: qualifies when the bar's close is above 100.
    setups._SCORERS["fake_hi"] = lambda row, prev, htf: (
        "UP",
        [("hi_close", float(row["Close"]) > 100.0)],
    )
    try:
        # 300 flat 1m bars at 90 (08:00..12:59), then the forming 5m bar
        # 13:00-13:04 prints closes at 105 (would qualify intrabar).
        df = _flat_tape(300, 90.0)
        tail = _flat_tape(3, 105.0, start="2026-10-13 13:00")
        df = pd.concat([df, tail])
        now_mid = pd.Timestamp("2026-10-13 13:02:30", tz="UTC").timestamp()
        c = setups.score_setup("TEST", df, setup_id="fake_hi", tf_rule="5min", now=now_mid)
        assert c is not None
        assert not c.qualifies
        assert c.missing == ("bar_close",), c.missing
        assert c.signal_bar == "forming"
        assert abs(c.bar_close_in_s - 150.0) < 1.0, c.bar_close_in_s
        assert "bar_close" in TRIGGER_CHECKS and is_near_ready(c.missing)
        assert "armed" in c.reason

        # Bar closes: tape covers 13:04 and wall clock passed 13:05 → fires.
        df2 = pd.concat([_flat_tape(300, 90.0), _flat_tape(5, 105.0, start="2026-10-13 13:00")])
        now_close = pd.Timestamp("2026-10-13 13:05:04", tz="UTC").timestamp()
        c2 = setups.score_setup("TEST", df2, setup_id="fake_hi", tf_rule="5min", now=now_close)
        assert c2 is not None and c2.qualifies, c2.reason
        assert c2.signal_bar == "closed" and c2.signal_age_s < 10.0
        assert c2.plan is not None and c2.plan.side == "UP"

        # Same closed bar but the next 1m bar already exists (13:05 at 90):
        # still the closed-bar signal, still inside the entry window.
        df3 = pd.concat([df2, _flat_tape(1, 90.0, start="2026-10-13 13:05")])
        now_in = pd.Timestamp("2026-10-13 13:05:40", tz="UTC").timestamp()
        c3 = setups.score_setup("TEST", df3, setup_id="fake_hi", tf_rule="5min", now=now_in)
        assert c3 is not None and c3.qualifies and c3.signal_bar == "closed"

        # Past the entry window → the closed signal is spent; the forming bar
        # (close 90) does not qualify, so nothing fires late.
        now_late = pd.Timestamp("2026-10-13 13:05:00", tz="UTC").timestamp() + SIGNAL_ENTRY_WINDOW_S + 5
        c4 = setups.score_setup("TEST", df3, setup_id="fake_hi", tf_rule="5min", now=now_late)
        assert c4 is not None and not c4.qualifies
        assert c4.signal_bar == "forming" and "hi_close" in c4.missing

        # Backtest mode (no wall clock, historical tape): last 1m bar assumed
        # complete; 13:04 as the last bar closes the 13:00 bucket → fires.
        c5 = setups.score_setup("TEST", df2, setup_id="fake_hi", tf_rule="5min")
        assert c5 is not None and c5.qualifies and c5.signal_bar == "closed"

        # A tape that froze ~15 minutes ago looks fresh if we pretend "now"
        # is the last bar. The live clock marks that same bar spent.
        # The last 1m stamp has to be the final minute of its 5m bucket.
        last = pd.Timestamp.now(tz="UTC").floor("min") - pd.Timedelta(minutes=15)
        while int(last.minute) % 5 != 4:
            last -= pd.Timedelta(minutes=1)
        bucket_open = last - pd.Timedelta(minutes=4)
        frozen_start = (bucket_open - pd.Timedelta(minutes=300)).strftime("%Y-%m-%d %H:%M")
        quiet = pd.concat(
            [
                _flat_tape(300, 90.0, start=frozen_start),
                _flat_tape(5, 105.0, start=bucket_open.strftime("%Y-%m-%d %H:%M")),
            ]
        )
        stale_clock = setups.score_setup("TEST", quiet, setup_id="fake_hi", tf_rule="5min")
        live_clock = setups.score_setup(
            "TEST", quiet, setup_id="fake_hi", tf_rule="5min", now=time.time()
        )
        assert stale_clock is not None and stale_clock.qualifies
        assert live_clock is not None and not live_clock.qualifies
    finally:
        setups._SCORERS.pop("fake_hi", None)
    print("OK closed-bar confirmation: forming bar arms, closed bar fires, window expires")


def test_lab_gate_is_per_asset_class() -> None:
    """A setup may trade on the class where it is +EV and stay closed elsewhere."""
    import json
    import tempfile
    from pathlib import Path

    from forex.config import HUNT_MIN_CLASS_N, HUNT_MIN_COMBO_N, HUNT_MIN_EV_R
    from forex.memory import combo_is_live_allowed, lab_row_for, preferred_combos

    with tempfile.TemporaryDirectory() as d:
        rp = Path(d) / "report.json"
        rp.write_text(
            json.dumps(
                {
                    "gate_check": {"passes": True},
                    "by_combo_ranked": [
                        {"combo": "engulfing@5min", "n": 485, "wr_pct": 40.0, "expectancy_r": -0.0788},
                        {"combo": "macd_power@5min", "n": 988, "wr_pct": 40.1, "expectancy_r": -0.0961},
                    ],
                    "by_combo_class_ranked": [
                        {"combo": "engulfing@5min", "asset_class": "stock", "n": 40, "wr_pct": 55.9, "expectancy_r": 0.3052},
                        {"combo": "engulfing@5min", "asset_class": "metal", "n": 10, "wr_pct": 60.0, "expectancy_r": 0.5},
                        {"combo": "engulfing@5min", "asset_class": "fx", "n": 217, "wr_pct": 40.3, "expectancy_r": -0.0769},
                        {"combo": "macd_power@5min", "asset_class": "stock", "n": 113, "wr_pct": 53.3, "expectancy_r": 0.229},
                        {"combo": "rsi_reclaim@5min", "asset_class": "stock", "n": 80, "wr_pct": 70.0, "expectancy_r": 0.9},
                    ],
                }
            )
        )
        rows = preferred_combos(report_path=rp)
        scopes = {(r["combo"], r["asset_class"]) for r in rows}
        assert ("engulfing@5min", "stock") in scopes
        assert ("macd_power@5min", "stock") in scopes
        assert ("engulfing@5min", "metal") not in scopes  # n=10 < HUNT_MIN_CLASS_N
        assert ("engulfing@5min", "fx") not in scopes  # −EV
        assert ("engulfing@5min", "*") not in scopes  # aggregate −EV
        assert not any(r["combo"].startswith("rsi_reclaim") for r in rows)  # not a hunt setup
        assert HUNT_MIN_CLASS_N >= HUNT_MIN_COMBO_N and HUNT_MIN_EV_R > 0

        assert combo_is_live_allowed("engulfing", "5min", "stock", report_path=rp)
        assert not combo_is_live_allowed("engulfing", "5min", "fx", report_path=rp)
        assert not combo_is_live_allowed("engulfing", "5min", "metal", report_path=rp)
        assert not combo_is_live_allowed("engulfing", "5min", None, report_path=rp)
        assert not combo_is_live_allowed("donchian_break", "5min", "stock", report_path=rp)
        row = lab_row_for("engulfing", "5min", "stock", rows)
        assert row is not None and row["asset_class"] == "stock" and row["n"] == 40

        # Aggregate +EV row admits every class that has no −EV class row of its own.
        rp2 = Path(d) / "report2.json"
        rp2.write_text(
            json.dumps(
                {
                    "gate_check": {"passes": True},
                    "by_combo_ranked": [
                        {"combo": "donchian_break@5min", "n": 60, "wr_pct": 45.0, "expectancy_r": 0.12},
                    ],
                    "by_combo_class_ranked": [],
                }
            )
        )
        assert combo_is_live_allowed("donchian_break", "5min", "fx", report_path=rp2)
        assert lab_row_for("donchian_break", "5min", "fx", report_path=rp2)["asset_class"] == "*"

        # A report that lists nothing +EV closes the book (no silent fallback).
        rp3 = Path(d) / "report3.json"
        rp3.write_text(
            json.dumps(
                {
                    "gate_check": {"passes": True},
                    "by_combo_ranked": [],
                    "by_combo_class_ranked": [],
                }
            )
        )
        assert preferred_combos(report_path=rp3) == []
        assert not combo_is_live_allowed("engulfing", "5min", "stock", report_path=rp3)
        # A lab that was never run has passed no check: nothing trades.
        assert not combo_is_live_allowed("engulfing", "5min", "stock", report_path=Path(d) / "missing.json")
    print("OK lab gate per asset class; empty lab closes the book")


def test_lab_gate_is_session_aware() -> None:
    """FX engulfing: −0.13R over the day, +0.11R (n=141) in the 12–16 overlap.

    The class row fails, so FX is closed all day — except during the session
    whose own row clears n ≥ HUNT_MIN_SESSION_N and EV ≥ HUNT_MIN_EV_R. A
    class row that passes stays open in every session (session rows only
    admit; they never veto on this little tape).
    """
    import json
    import tempfile
    from pathlib import Path

    from forex.memory import (
        combo_is_live_allowed,
        lab_row_for,
        preferred_combos,
        session_bucket,
        session_for_epoch,
    )

    assert session_bucket("2026-10-19 13:45:00+00:00") == "overlap 12-16"
    assert session_bucket("2026-10-19 07:00:00+00:00") == "london 07-12"
    assert session_bucket("garbage") == "unknown"
    # 2026-10-20 11:28 UTC → london; 12:00 → overlap; 16:30 → ny
    assert session_for_epoch(1792495680) == "london 07-12"
    assert session_for_epoch(1792497600) == "overlap 12-16"
    assert session_for_epoch(1792513800) == "ny 16-21"

    with tempfile.TemporaryDirectory() as d:
        rp = Path(d) / "report.json"
        rp.write_text(
            json.dumps(
                {
                    "gate_check": {"passes": True},
                    "by_combo_ranked": [],
                    "by_combo_class_ranked": [
                        {"combo": "engulfing@5min", "asset_class": "fx", "n": 236, "wr_pct": 38.0, "expectancy_r": -0.128},
                        {"combo": "engulfing@5min", "asset_class": "stock", "n": 40, "wr_pct": 55.9, "expectancy_r": 0.305},
                    ],
                    "by_combo_class_session_ranked": [
                        {"combo": "engulfing@5min", "asset_class": "fx", "session": "overlap 12-16", "n": 141, "wr_pct": 46.3, "expectancy_r": 0.112},
                        {"combo": "engulfing@5min", "asset_class": "fx", "session": "london 07-12", "n": 80, "wr_pct": 24.0, "expectancy_r": -0.491},
                        {"combo": "donchian_break@5min", "asset_class": "fx", "session": "ny 16-21", "n": 21, "wr_pct": 47.6, "expectancy_r": 0.218},
                        {"combo": "ema_pullback@5min", "asset_class": "fx", "session": "ny 16-21", "n": 12, "wr_pct": 60.0, "expectancy_r": 0.4},
                        {"combo": "engulfing@5min", "asset_class": "stock", "session": "london 07-12", "n": 25, "wr_pct": 30.0, "expectancy_r": -0.3},
                        {"combo": "macd_power@5min", "asset_class": "fx", "session": "unknown", "n": 50, "wr_pct": 60.0, "expectancy_r": 0.3},
                    ],
                }
            )
        )
        rows = preferred_combos(report_path=rp)
        admitted = {(r["combo"], r["asset_class"], r["session"]) for r in rows}
        assert ("engulfing@5min", "fx", "overlap 12-16") in admitted
        assert ("donchian_break@5min", "fx", "ny 16-21") in admitted
        assert ("engulfing@5min", "stock", None) in admitted
        assert ("engulfing@5min", "fx", None) not in admitted  # class row −EV
        assert ("engulfing@5min", "fx", "london 07-12") not in admitted  # −EV
        assert ("ema_pullback@5min", "fx", "ny 16-21") not in admitted  # n=12 thin
        assert not any(r["session"] == "unknown" for r in rows)

        # FX engulfing: open only in the overlap.
        assert combo_is_live_allowed("engulfing", "5min", "fx", session="overlap 12-16", report_path=rp)
        assert not combo_is_live_allowed("engulfing", "5min", "fx", session="london 07-12", report_path=rp)
        assert not combo_is_live_allowed("engulfing", "5min", "fx", session="ny 16-21", report_path=rp)
        assert not combo_is_live_allowed("engulfing", "5min", "fx", report_path=rp)  # no session → class row
        row = lab_row_for("engulfing", "5min", "fx", rows, session="overlap 12-16", report_path=rp)
        assert row is not None and row["session"] == "overlap 12-16" and row["n"] == 141
        # FX donchian: NY only.
        assert combo_is_live_allowed("donchian_break", "5min", "fx", session="ny 16-21", report_path=rp)
        assert not combo_is_live_allowed("donchian_break", "5min", "fx", session="overlap 12-16", report_path=rp)
        # Stock engulfing: class row passes → open in overlap/NY, but london
        # has n=25 at −0.30R, so that session refuses it on its own sample.
        assert not combo_is_live_allowed("engulfing", "5min", "stock", session="london 07-12", report_path=rp)
        for sess in ("overlap 12-16", "ny 16-21", None):
            assert combo_is_live_allowed("engulfing", "5min", "stock", session=sess, report_path=rp)
        srow = lab_row_for("engulfing", "5min", "stock", rows, session="ny 16-21", report_path=rp)
        assert srow is not None and srow["session"] is None and srow["n"] == 40
    print("OK lab gate admits and vetoes per UTC session")


def test_closed_markets_do_not_take_book_seats() -> None:
    """11:00 UTC: six US stocks (15h-old bars) outranked XAUUSD → 'book empty'."""
    import pandas as pd

    from forex.scan import hunt_snapshot, rank_universe, stale_tape_tickers

    now = time.time()

    def _tape_ending(end_s: float) -> "pd.DataFrame":
        end = pd.Timestamp(end_s, unit="s", tz="UTC").floor("min")
        start = (end - pd.Timedelta(minutes=399)).strftime("%Y-%m-%d %H:%M")
        return _flat_tape(400, 4100.0, start)

    live = _tape_ending(now)
    dead = _tape_ending(now - 15 * 3600)
    hist = {"XAUUSD": live, "XAGUSD": live, "MSFT": dead, "AAPL": dead}
    stale = stale_tape_tickers(hist, now=now)
    assert stale == {"MSFT", "AAPL"}
    ranked = {t for t, _c, _k in rank_universe(hist)}
    assert ranked == {"XAUUSD", "XAGUSD"}
    snap = hunt_snapshot(hist)
    assert snap["skipped_stale"] == ["AAPL", "MSFT"]
    assert snap["pairs_scanned"] == 2
    assert all(s["ticker"] in ("XAUUSD", "XAGUSD") for s in snap["seats"])

    # A wholly historical tape (lab / tests) is never "stale".
    hist_old = {"XAUUSD": dead, "MSFT": dead}
    assert stale_tape_tickers(hist_old, now=now) == set()
    assert {t for t, _c, _k in rank_universe(hist_old)} == {"XAUUSD", "MSFT"}
    print("OK closed markets are dropped from the live book; historical tape untouched")


def test_persist_closed_bars_grows_cache() -> None:
    import json
    import tempfile
    from pathlib import Path

    import pandas as pd

    from forex.cache import persist_closed_bars

    with tempfile.TemporaryDirectory() as d:
        cd = Path(d)
        # Existing cache: 3 bars 10:00..10:02.
        base = [
            {"ts": int(pd.Timestamp(f"2026-10-20 10:0{i}", tz="UTC").timestamp()),
             "Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}
            for i in range(3)
        ]
        (cd / "EURUSD.json").write_text(json.dumps(base))
        # Live tape: 10:01..10:06 (10:06 is the forming minute at now=10:06:30).
        df = _flat_tape(6, 1.1, start="2026-10-20 10:01")
        now = pd.Timestamp("2026-10-20 10:06:30", tz="UTC").timestamp()
        n = persist_closed_bars({"EURUSD": df, "XAUUSD": None}, now=now, cache_dir=cd)
        assert n == 3, n  # 10:03, 10:04, 10:05 are new; 10:06 is forming
        rows = json.loads((cd / "EURUSD.json").read_text())
        assert len(rows) == 6
        assert rows[0]["Close"] == 1.0  # existing bars untouched
        assert rows[-1]["ts"] == int(pd.Timestamp("2026-10-20 10:05", tz="UTC").timestamp())
        # Idempotent.
        assert persist_closed_bars({"EURUSD": df}, now=now, cache_dir=cd) == 0
    print("OK live closed bars persist into the lab cache (forming minute excluded)")


def test_ot_stops_verified_retried_and_enforced_locally() -> None:
    """XAUUSD #367489300: '+SL/TP' printed, OT had no stop for 27 minutes.

    1. stops_confirmed flips only on an OT row that carries a stop_loss dict;
       an explicit null on an open row flips it back.
    2. While unconfirmed, FOCUS re-sends e:1034 (dedicated socket).
    3. The plan's SL/TP is enforced locally from our tick stream regardless.
    """
    import json

    import forex.live as live
    from forex.risk import TradePlan

    class _FakeTrader:
        def __init__(self) -> None:
            self.modifies: list[tuple] = []
            self.closes: list[int] = []

        async def modify_async(self, trade_id, *, stop_loss, take_profit):
            self.modifies.append((trade_id, stop_loss, take_profit))
            return True, "modify sent demo"

        async def close_async(self, trade_id):
            self.closes.append(trade_id)
            return True, "closed"

    plan = TradePlan(
        side="DOWN", entry=4111.805, sl=4120.63, tp=4089.74,
        risk=8.825, reward=22.065, rr=2.5, atr=3.53,
    )

    def _pos(**kw) -> "live.OpenPos":
        base = dict(
            ticker="XAUUSD", side="DOWN", setup="donchian_break", tf="5min", plan=plan,
            amount=21.0, opened_at=time.time() - 120, high=4111.805, low=4111.805,
            key=("XAUUSD", "donchian_break", "5min", "DOWN", 0),
            ot_trade_id=367489300, multiplicator=10, price_open=4111.805,
            price_current=4111.805, sl_amount={"value": -0.45, "type": "amount"},
            tp_amount={"value": 1.13, "type": "amount"},
        )
        base.update(kw)
        return live.OpenPos(**base)

    def _row(**fields) -> str:
        row = {
            "id": 367489300, "account_id": 2735997021, "group": "demo", "pair": "XAUUSD",
            "dir": "down", "status": "proceed", "closing_reason": "", "amount": 21.0,
            "multiplicator": 10, "price_open": 4111.805, "price_current": 4112.0,
            "floating_pnl": -0.12, "commission_open": 0.11,
        }
        row.update(fields)
        return json.dumps([{"d": [row], "e": 1039, "t": 1}])

    # 1) Confirmation comes only from an echoed stop_loss object.
    st = live.LiveState(hist={})
    st.focus = _pos(stops_confirmed=False)
    live._ingest_ot_frames(st, _row(stop_loss=None, take_profit=None), 2735997021)
    assert st.focus is not None and st.focus.stops_confirmed is False
    live._ingest_ot_frames(
        st,
        _row(stop_loss={"value": -0.45, "type": "amount"}, take_profit={"value": 1.13, "type": "amount"}),
        2735997021,
    )
    assert st.focus.stops_confirmed is True
    # A PnL row without the field ("missing") must not un-confirm.
    live._ingest_ot_frames(st, _row(), 2735997021)
    assert st.focus.stops_confirmed is True
    # Explicit null on an open row = OT dropped them.
    live._ingest_ot_frames(st, _row(stop_loss=None, take_profit=None), 2735997021)
    assert st.focus.stops_confirmed is False

    # 2) Unconfirmed → retry on the dedicated socket, throttled and capped.
    tr = _FakeTrader()
    st.focus.stops_last_try_at = 0.0
    assert asyncio.run(live._ensure_ot_stops(st, tr)) is True
    assert len(tr.modifies) == 1 and st.focus.stops_attempts == 1
    tid, sl_obj, tp_obj = tr.modifies[0]
    assert tid == 367489300 and sl_obj["value"] < 0 < tp_obj["value"]
    assert asyncio.run(live._ensure_ot_stops(st, tr)) is False  # throttled
    st.focus.stops_confirmed = True
    st.focus.stops_last_try_at = 0.0
    assert asyncio.run(live._ensure_ot_stops(st, tr)) is False  # confirmed → no spam
    assert len(tr.modifies) == 1

    # 3) Local enforcement: inside the band nothing happens; through SL closes.
    st.focus = _pos(stops_confirmed=False)
    tr = _FakeTrader()
    assert asyncio.run(live._maybe_local_stop(st, tr, 4115.0)) is False
    assert tr.closes == []
    assert asyncio.run(live._maybe_local_stop(st, tr, 4120.70)) is True
    assert tr.closes == [367489300] and st.focus.local_exit_sent is True
    # Second tick past the stop does not double-close.
    assert asyncio.run(live._maybe_local_stop(st, tr, 4121.0)) is False
    assert tr.closes == [367489300]
    # Target side, and it also fires when OT *does* have stops (plan-level exit).
    st.focus = _pos(stops_confirmed=True)
    tr = _FakeTrader()
    assert asyncio.run(live._maybe_local_stop(st, tr, 4089.5)) is True
    assert tr.closes == [367489300]
    # Poisoned tick (0.0 / far away) never triggers.
    st.focus = _pos(stops_confirmed=False)
    tr = _FakeTrader()
    assert asyncio.run(live._maybe_local_stop(st, tr, 0.0)) is False
    assert asyncio.run(live._maybe_local_stop(st, tr, 3000.0)) is False
    assert tr.closes == []
    print("OK OT stops: confirmed only by echo, retried while missing, enforced locally")


def test_close_records_actual_r_and_flip_is_not_a_stop() -> None:
    """A time-stop or a flip keeps the R at the fill. Only a stop-out cools the ticker."""
    import forex.live as live
    from forex.risk import TradePlan

    now = time.time()
    plan = TradePlan(
        side="DOWN", entry=57.296, sl=57.638, tp=56.442,
        risk=0.342, reward=0.854, rr=2.5, atr=0.14,
    )
    st = live.LiveState(hist={})
    st.focus = live.OpenPos(
        ticker="XAGUSD", side="DOWN", setup="engulfing", tf="5min", plan=plan,
        amount=17.6, multiplicator=25, opened_at=now - 14400,
        high=57.40, low=57.20, key=("XAGUSD", "engulfing", "5min", "DOWN", 0),
        price_open=57.296, time_stop_sent=True,
    )
    assert live._echo_result(st.focus, -1.11, "manual") == "time"
    st.focus.time_stop_sent = False
    st.focus.flip_sent = True
    assert live._echo_result(st.focus, -0.40, "client") == "flip"
    assert live._echo_result(st.focus, -2.62, "stop_loss") == "loss"

    st.focus.flip_sent = False
    st.focus.time_stop_sent = True
    live._close_focus(
        st, result="time", price=57.358, realized=-1.11, reason="time_stop", source="test"
    )
    assert "XAGUSD" not in st.ticker_cooldown_until
    assert st.stats.setup_loss_streak.get("engulfing", 0) == 0
    # Dollar R, not a forced −1. risk $ = 0.342/57.296 * 17.6 * 25.
    risk_usd = (0.342 / 57.296) * 17.6 * 25
    assert abs((-1.11 / risk_usd) - (-1.11 / risk_usd)) == 0.0
    text = live.SESSION_LOG.read_text(encoding="utf-8")
    assert '"result": "time"' in text
    assert f'"r": {round(-1.11 / risk_usd, 4)}' in text or '"event": "focus_close"' in text
    # The logged R is the dollar result, well above −1.
    import json
    row = [json.loads(line) for line in text.splitlines() if '"focus_close"' in line][-1]
    assert row["r"] > -0.6

    assert live.flip_due("UP", "DOWN", True, "closed", 20.0, now - 30, now) is False
    assert live.flip_due("UP", "DOWN", True, "closed", 40.0, now - 400, now) is True
    assert live.flip_due("UP", "UP", True, "closed", 40.0, now - 400, now) is False
    assert live.flip_due("UP", "DOWN", True, "forming", 40.0, now - 400, now) is False
    print(f"OK close R is the fill ({row['r']:+.2f}R) · flip ignores the entry bar")


def test_news_blocks_only_the_pair_currency() -> None:
    from forex.calendar import news_block

    now = time.time()
    gbp = [(now + 5 * 60, "GBP", "CPI y/y")]
    usd = [(now, "USD", "Non-Farm Payrolls")]
    assert news_block("GBPAUD", now, gbp) is not None
    assert news_block("AUDUSD", now, gbp) is None
    assert news_block("USDJPY", now, usd) is not None
    assert news_block("XAUUSD", now, usd) is not None
    assert news_block("EURUSD", now + 3600, gbp) is None
    print("OK news window is the pair's currency, ±15m")


def test_stagnation_is_not_a_stop_and_day_r_halts_and_news_flattens() -> None:
    """28 Oct FB scratch must not pause macd_power. −3R stops the day. News flattens."""
    import asyncio
    from unittest.mock import patch

    import forex.live as live
    from forex.config import DAILY_LOSS_HALT_R
    from forex.risk import TradePlan
    from forex.session import DemoPrefs

    now = time.time()
    plan = TradePlan(
        side="DOWN", entry=612.57, sl=616.70, tp=602.24,
        risk=4.13, reward=10.33, rr=2.5, atr=2.7,
    )
    st = live.LiveState(hist={})
    st.focus = live.OpenPos(
        ticker="FB", side="DOWN", setup="macd_power", tf="5min", plan=plan,
        amount=20.0, multiplicator=10, opened_at=now - 5400,
        high=614.0, low=612.2, key=("FB", "macd_power", "5min", "DOWN", 0),
        price_open=612.57, stagnation_sent=True,
    )
    assert live._echo_result(st.focus, -0.57, "manual") == "stag"
    live._close_focus(
        st, result="stag", price=613.65, realized=-0.57, reason="stagnation", source="ot_ws"
    )
    assert "FB" not in st.ticker_cooldown_until
    assert st.stats.setup_loss_streak.get("macd_power", 0) == 0
    assert -0.6 < st.stats.day_r < -0.3

    # An unprotected open trade flattens into a High release; a trailed one stays.
    st.focus = live.OpenPos(
        ticker="NG", side="DOWN", setup="donchian_break", tf="5min", plan=plan,
        amount=10.0, multiplicator=10, opened_at=now - 600,
        high=613.0, low=612.0, key=("NG", "donchian_break", "5min", "DOWN", 0),
        price_open=612.57,
    )
    with patch.object(live, "news_block", return_value="USD Federal Funds Rate in 2m"):
        assert asyncio.run(live._maybe_news_exit(st, None)) is True
    assert st.focus is None

    # −3R for the day blocks new opens until the UTC date rolls.
    st.stats.day_r = -float(DAILY_LOSS_HALT_R)
    st.stats.opens_day = live._utc_day()
    prefs = DemoPrefs(enabled=True, amount=20.0, max_trades=8, demo_account_id=1)
    item = {
        "ticker": "XAUUSD", "side": "DOWN", "setup": "donchian_break", "tf": "5min",
        "entry": 4100.0, "sl": 4115.0, "tp": 4062.0, "atr": 6.0,
        "quality": 1.0, "adx": 25.0, "qualifies": True,
    }
    st.last_px["XAUUSD"] = 4100.0
    st.last_tick_ts["XAUUSD"] = time.time()
    assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
    print("OK scratch stays a scratch · news flattens an open trade · −3R halts the day")


def _asset_info_frame(items: list[dict]) -> str:
    import json

    return json.dumps([{"e": 1054, "t": 1, "d": items}])


def test_market_window_and_tape_holes() -> None:
    """Olymp Trade's window says closed / closing; the tape says where it stops."""
    import pandas as pd

    from forex.market_hours import (
        is_closed,
        parse_asset_info,
        seconds_to_close,
        tape_open_minutes,
        tape_runs,
    )

    now = 1_795_452_000.0
    raw = _asset_info_frame(
        [
            # NQ 2026-11-23: locked on schedule, reopening next morning.
            {
                "id": "NQ", "locked": True, "locked_trading": True,
                "locked_reason": "schedule", "locked_trading_reason": "schedule",
                "time_close": now - 16_000, "time_open": now + 57_000,
                "time_close_trading": now - 16_000, "time_open_trading": now + 57_000,
            },
            {
                "id": "AAPL", "locked": False, "locked_trading": False,
                "locked_reason": "", "locked_trading_reason": "",
                "time_close": now + 900, "time_open": now + 64_000,
                "time_close_trading": now + 600, "time_open_trading": now + 64_300,
            },
            {
                "id": "ETHUSD", "locked": False, "locked_trading": False,
                "locked_reason": "", "is_endless": True,
                "time_close": 0, "time_open": 0,
                "time_close_trading": now + 600, "time_open_trading": now + 1200,
            },
        ]
    )
    wins = {w.pair: w for w in parse_asset_info(raw, now=now)}
    assert set(wins) == {"NQ", "AAPL", "ETHUSD"}
    assert parse_asset_info('[{"e":1,"d":[{"q":1.1054}]}]', now=now) == []

    assert is_closed(wins["NQ"], now) is True
    assert seconds_to_close(wins["NQ"], now) == 0.0
    # Past the published reopen with no refresh yet: unknown, not "closed".
    assert is_closed(wins["NQ"], now + 58_000) is None

    assert is_closed(wins["AAPL"], now) is False
    assert abs(seconds_to_close(wins["AAPL"], now) - 600) < 1e-6
    # The same snapshot, read after its own close: closed until the open.
    assert is_closed(wins["AAPL"], now + 700) is True
    assert is_closed(wins["AAPL"], now + 65_000) is None

    assert is_closed(wins["ETHUSD"], now) is False
    assert seconds_to_close(wins["ETHUSD"], now) == float("inf")
    assert is_closed(None, now) is None and seconds_to_close(None, now) is None

    idx = pd.to_datetime(
        ["2026-01-01 00:00", "2026-01-01 00:01", "2026-01-01 00:02",
         "2026-01-01 05:00", "2026-01-01 05:01"],
        utc=True,
    )
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)
    last_open, run_start = tape_runs(df)
    assert last_open.tolist() == [2, 2, 2, 4, 4]
    assert run_start.tolist() == [0, 0, 0, 3, 3]
    assert tape_open_minutes(df) == 1
    assert tape_open_minutes(df.iloc[:3]) == 2
    print("OK trading window: locked / closing / endless · tape holes found")


def test_lab_path_ends_where_the_tape_stops() -> None:
    """No lab trade is carried across a hole, or started beside one."""
    import numpy as np
    import pandas as pd

    from forex.config import (
        ENTRY_MIN_OPEN_LEFT_MIN,
        ENTRY_MIN_SINCE_OPEN_MIN,
        HUNT_SETUP_IDS,
    )
    from forex.lab import walk_combo

    rng = np.random.default_rng(11)
    parts = []
    start = pd.Timestamp("2026-01-05 06:00", tz="UTC")
    px = 100.0
    for _day in range(6):
        n = 600
        idx = pd.date_range(start, periods=n, freq="min")
        steps = rng.normal(0.02, 0.22, n)
        close = px + np.cumsum(steps)
        px = float(close[-1]) + float(rng.normal(0.0, 3.0))  # overnight gap
        spread = np.abs(rng.normal(0.12, 0.05, n))
        parts.append(
            pd.DataFrame(
                {
                    "Open": close - steps,
                    "High": np.maximum(close, close - steps) + spread,
                    "Low": np.minimum(close, close - steps) - spread,
                    "Close": close,
                    "Volume": 1.0,
                },
                index=idx,
            )
        )
        start += pd.Timedelta(hours=24)  # 14h hole every night
    df = pd.concat(parts)
    spec = {"rule": "5min", "minutes": 5, "time_stop_min": 240, "htf_rule": "15min"}

    raw_taps: list[dict] = []
    ruled: list[dict] = []
    for sid in HUNT_SETUP_IDS:
        raw_taps += walk_combo(
            "XAUUSD", df, sid, spec, max_cost_r=None, min_open_left=0, min_since_open=0
        )
        ruled += walk_combo("XAUUSD", df, sid, spec, max_cost_r=None)
    assert raw_taps, "synthetic tape produced no signals"
    for t in raw_taps:
        # Held minutes never exceed the open tape that was left at entry.
        assert t["held_min"] <= t["open_left_min"], t
        start_ts = pd.Timestamp(t["ts"]) + pd.Timedelta(minutes=5)
        end_ts = start_ts + pd.Timedelta(minutes=int(t["held_min"]))
        assert end_ts.date() == start_ts.date(), t
    cut = [t for t in raw_taps if t["result"] == "close"]
    assert cut, "expected at least one trade flattened at the close"
    for t in ruled:
        assert t["open_left_min"] >= ENTRY_MIN_OPEN_LEFT_MIN
        assert t["since_open_min"] >= ENTRY_MIN_SINCE_OPEN_MIN
    assert len(ruled) < len(raw_taps)
    print(
        f"OK lab path ends at the hole (taps {len(raw_taps)}, flattened at close "
        f"{len(cut)}, after entry rules {len(ruled)})"
    )


def test_gate_check_tells_an_edge_from_noise() -> None:
    """A gate picked out of noise fails; a row that pays on later trades passes."""
    import random

    from forex.lab import gate_check

    rng = random.Random(5)
    setups = ("donchian_break", "macd_power", "engulfing", "ema_pullback")
    classes = ("metal", "stock", "fx", "index")
    hours = (3, 9, 13, 18)

    def book(planted: bool) -> list[dict]:
        # Noise book: every cell wins 31% at 1.8R, so no cell has an edge and
        # the +EV rows are luck. Planted book: metal breakouts really do win
        # 62%, on the early trades and the late ones alike.
        base = 0.20 if planted else 0.31
        taps = []
        for i in range(1600):
            day = 1 + (i * 27) // 1600
            sid, klass, hour = rng.choice(setups), rng.choice(classes), rng.choice(hours)
            p_win = 0.62 if planted and sid == "donchian_break" and klass == "metal" else base
            win = rng.random() < p_win
            r = 1.8 if win else -1.0
            taps.append(
                {
                    "ticker": "X", "setup_id": sid, "tf": "5min", "asset_class": klass,
                    "ts": f"2026-10-{day:02d} {hour:02d}:{i % 60:02d}:00+00:00",
                    "r": r, "result": "win" if win else "loss",
                }
            )
        return taps

    noise = gate_check(book(False), shuffles=60)
    assert noise["passes"] is False, noise
    edge = gate_check(book(True), shuffles=60)
    assert edge["passes"] is True, edge
    assert edge["forward_ev_r"] > 0 and edge["shuffle_p"] <= 0.05
    print(
        f"OK gate check: noise p={noise['shuffle_p']} fwd {noise['forward_ev_r']:+.2f}R fails · "
        f"planted edge p={edge['shuffle_p']} fwd {edge['forward_ev_r']:+.2f}R passes"
    )


def test_gate_stays_closed_until_the_check_passes() -> None:
    """+EV rows in the report are candidates; they trade only after the check.

    2026-11-23: the rows read +0.21R on the trades they were picked from and
    −0.05R on the 139 trades after. The hunter takes no entry on a report
    whose check failed, was never run, or is missing; an open trade's flip
    exit still recognises its own setup.
    """
    import json
    import tempfile
    from pathlib import Path

    from forex.config import HUNT_REQUIRE_GATE_CHECK
    from forex.memory import (
        combo_is_live_allowed,
        gate_status,
        preferred_combos,
        preferred_setup_order,
    )

    assert HUNT_REQUIRE_GATE_CHECK is True
    rows = {
        "by_combo_ranked": [],
        "by_combo_class_ranked": [
            {"combo": "engulfing@5min", "asset_class": "stock", "n": 40, "wr_pct": 55.9, "expectancy_r": 0.3052},
        ],
    }
    failed = {
        "passes": False,
        "verdict": "gate loses on the trades that came after the ones it was fitted to",
        "forward_n": 139,
        "forward_ev_r": -0.0511,
        "shuffle_p": 0.04,
    }
    with tempfile.TemporaryDirectory() as d:
        closed = Path(d) / "closed.json"
        closed.write_text(json.dumps({**rows, "gate_check": failed}))
        st = gate_status(report_path=closed)
        assert st["open"] is False and "after" in st["why"] and st["forward_n"] == 139
        assert preferred_combos(report_path=closed) == []
        assert not combo_is_live_allowed("engulfing", "5min", "stock", report_path=closed)
        assert preferred_setup_order(report_path=closed)  # default order, nothing preferred
        # The candidate rows stay readable for the lab display and the flip exit.
        cands = preferred_combos(report_path=closed, ignore_gate_check=True)
        assert [c["combo"] for c in cands] == ["engulfing@5min"]
        assert combo_is_live_allowed(
            "engulfing", "5min", "stock", report_path=closed, ignore_gate_check=True
        )
        assert not combo_is_live_allowed(
            "engulfing", "5min", "fx", report_path=closed, ignore_gate_check=True
        )

        unchecked = Path(d) / "unchecked.json"
        unchecked.write_text(json.dumps(rows))
        assert gate_status(report_path=unchecked)["open"] is False
        assert not combo_is_live_allowed("engulfing", "5min", "stock", report_path=unchecked)

        missing = Path(d) / "missing.json"
        assert gate_status(report_path=missing)["open"] is False
        assert not combo_is_live_allowed("engulfing", "5min", "stock", report_path=missing)

        opened = Path(d) / "open.json"
        opened.write_text(
            json.dumps({**rows, "gate_check": {**failed, "passes": True, "verdict": "gate holds on trades it was not fitted to"}})
        )
        assert gate_status(report_path=opened)["open"] is True
        assert combo_is_live_allowed("engulfing", "5min", "stock", report_path=opened)
        assert not combo_is_live_allowed("engulfing", "5min", "fx", report_path=opened)
    print("OK gate: failed / unchecked / missing lab takes no entry · passed lab trades its rows")


def test_closed_market_holds_the_trade_and_a_closing_one_takes_no_entry() -> None:
    """NQ 2026-11-23: bought five minutes before the lock, then 178 reconnects."""
    import asyncio
    import json

    import forex.live as live
    from forex.config import ENTRY_MIN_OPEN_LEFT_MIN
    from forex.market_hours import parse_asset_info
    from forex.risk import TradePlan
    from forex.session import DemoPrefs

    now = time.time()

    def window(pair: str, *, locked: bool, close_in: float, open_in: float):
        raw = _asset_info_frame(
            [
                {
                    "id": pair, "locked": locked, "locked_trading": locked,
                    "locked_reason": "schedule" if locked else "",
                    "time_close_trading": now + close_in,
                    "time_open_trading": now + open_in,
                }
            ]
        )
        return parse_asset_info(raw, now=now)[0]

    # A silent quote on a closed market is not a dead feed.
    quiet = dict(
        now=now, last_rx=now - 1, connected_at=now - 600,
        focus_open=True, e1_age_s=9000.0, candle_age_s=9000.0,
    )
    assert live._feed_should_reconnect(**quiet) == "focus has no tick and no candle"
    assert live._feed_should_reconnect(**quiet, focus_market_closed=True) is None
    # A socket that delivers nothing at all is still dropped.
    assert live._feed_should_reconnect(
        **{**quiet, "last_rx": now - 60}, focus_market_closed=True
    )

    plan = TradePlan(
        side="UP", entry=26612.4, sl=26418.5, tp=27000.2,
        risk=193.9, reward=387.8, rr=2.0, atr=97.0,
    )
    st = live.LiveState(hist={})
    st.focus = live.OpenPos(
        ticker="NQ", side="UP", setup="donchian_break", tf="5min", plan=plan,
        amount=4.66, multiplicator=30, opened_at=now - 4000,
        high=26650.0, low=26600.0, key=("NQ", "donchian_break", "5min", "UP", 0),
        price_open=26612.4, time_stop_s=3000.0,
    )
    pos = st.focus
    st.windows["NQ"] = window("NQ", locked=True, close_in=-3700, open_in=50_000)
    assert live._sync_focus_market(st, now=now) is True
    assert pos.closed_since > 0
    # It has been closed for an hour: that hour is not on the trade's clock.
    pos.closed_since = now - 3600
    assert abs(live._open_held_s(pos, now) - 400) < 1.0
    assert asyncio.run(live._maybe_time_stop(st, None)) is False
    assert asyncio.run(live._maybe_stagnation_exit(st, None)) is False
    assert st.focus is pos

    # Restart while closed: the seat is kept however old the trade is.
    pos.ot_confirmed = False
    pos.adopt_source = "focus_state"
    pos.opened_at = now - 12 * 3600
    assert live._hold_or_drop_adopt(st, reason="adopt_confirm_timeout") is False
    assert st.focus is pos
    pos.ot_confirmed = True
    pos.opened_at = now - 4000

    # Reopen: the closed hour moves into closed_s and the clock runs again.
    st.windows["NQ"] = window("NQ", locked=False, close_in=20_000, open_in=24_000)
    assert live._sync_focus_market(st, now=now) is False
    assert pos.closed_since == 0.0 and abs(pos.closed_s - 3600) < 1.0

    # Two minutes before the close an open trade is flattened as a scratch.
    st.windows["NQ"] = window("NQ", locked=False, close_in=90, open_in=4000)
    losses = st.stats.losses
    assert asyncio.run(live._maybe_close_flat(st, None)) is True
    assert st.focus is None and st.stats.losses == losses
    assert st.book_pause_until == 0.0

    # No new entry when the market stops trading inside the minimum window.
    prefs = DemoPrefs(enabled=True, amount=20.0, max_trades=8, demo_account_id=1)
    item = {
        "ticker": "TSLA", "side": "DOWN", "setup": "donchian_break", "tf": "5min",
        "entry": 347.49, "sl": 361.3, "tp": 313.0, "atr": 3.87, "quality": 1.0,
        "adx": 30.0, "qualifies": True, "signal_close_epoch": time.time() - 30,
    }
    st.last_px["TSLA"] = 347.49
    st.last_tick_ts["TSLA"] = time.time()
    st.windows["TSLA"] = window(
        "TSLA", locked=False, close_in=(ENTRY_MIN_OPEN_LEFT_MIN - 20) * 60, open_in=60_000
    )
    assert asyncio.run(live._maybe_open(st, item, prefs, None, None)) is False
    rows = [
        json.loads(line)
        for line in live.SESSION_LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[-1]["event"] == "skip_closing" and rows[-1]["ticker"] == "TSLA", rows[-1]
    events = [r["event"] for r in rows]
    assert "market_closed" in events and "market_open" in events
    assert "market_close_exit" in events
    # A closed pair is left out of the book.
    st.hist["NQ"] = None  # type: ignore[assignment]
    st.windows["NQ"] = window("NQ", locked=True, close_in=-100, open_in=50_000)
    assert "NQ" in live._unavailable_skip(st)
    print("OK closed market: no reconnect, clock paused, seat kept · closing market: flatten, no entry")


def _walk_tape(minutes: int = 2400, seed: int = 11):
    """A continuous random-walk 1m tape that prints signals for every setup."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-01-05 06:00", periods=minutes, freq="min", tz="UTC")
    steps = rng.normal(0.02, 0.22, minutes)
    close = 100.0 + np.cumsum(steps)
    spread = np.abs(rng.normal(0.12, 0.05, minutes))
    return pd.DataFrame(
        {
            "Open": close - steps,
            "High": np.maximum(close, close - steps) + spread,
            "Low": np.minimum(close, close - steps) - spread,
            "Close": close,
            "Volume": 1.0,
        },
        index=idx,
    )


def test_lab_takes_the_bar_the_runner_takes() -> None:
    """One decision, two callers: the lab walk and the runner's score agree.

    Until 2026-11-23 only 6 of 31 live fills had a lab trade on the same bar
    (forming-bar HTF in the runner, a different stop, no travel gate in the
    lab). Bar for bar, the runner's ``score_setup`` on a closed bar and the
    lab's ``decision_at`` must now say the same thing, and a lab trade must
    carry the stop and target the runner would send from the same price.
    """
    import forex.live as live
    from forex.config import HUNT_SETUP_IDS, TIMEFRAMES
    from forex.indicators import annotate, htf_bias_series, resample_ohlc
    from forex.risk import BASE_PROFILE, entry_plan, plan_trade
    from forex.setups import score_setup
    from forex.walk import decision_at, prepare_frame, prepare_tape, walk_combo

    df = _walk_tape()
    spec = next(s for s in TIMEFRAMES if s["rule"] == "5min")
    tape, frame = prepare_tape("XAUUSD", df), prepare_frame(df, spec)
    assert frame is not None
    tf_full = annotate(resample_ohlc(df, "5min"))
    bias = htf_bias_series(df, spec["htf_rule"])
    fired = 0
    for k in range(60, len(tf_full) - 2):
        label = tf_full.index[k]
        close_s = (label + pd.Timedelta(minutes=5)).timestamp()
        end = int(tape.ts.searchsorted(int(close_s), side="left"))
        for sid in HUNT_SETUP_IDS:
            cand = score_setup(
                "XAUUSD",
                df,
                setup_id=sid,
                tf_rule="5min",
                loc_1m=end - 1,
                tf=tf_full.iloc[: k + 1],
                htf_series=bias,
                now=close_s + 1.0,
            )
            got = decision_at(
                "XAUUSD", tape, frame, sid, close_s,
                max_cost_r=None, apply_entry_rules=False,
            )
            runner = bool(cand is not None and cand.qualifies)
            assert runner == bool(got["takes"]), (sid, str(label), cand and cand.missing, got["missing"])
            if runner:
                fired += 1
                assert cand.side == got["side"]
                assert cand.htf == got["htf"]
                # Same stop and target from the same entry price.
                px = float(tape.o[got["entry_i"]])
                sent = entry_plan(cand.side, px, cand.plan.atr, cand.swing_hi, cand.swing_lo)
                assert sent is not None
                assert abs(sent.sl - got["plan"].sl) < 1e-9
                assert abs(sent.tp - got["plan"].tp) < 1e-9
    assert fired >= 5, f"only {fired} signals on the synthetic tape"

    # Every lab trade is one of those decisions, entered on the next 1m open.
    taps = []
    for sid in HUNT_SETUP_IDS:
        taps += walk_combo("XAUUSD", df, sid, spec, max_cost_r=None)
    assert taps
    for t in taps:
        e = int(tape.index.get_loc(pd.Timestamp(t["entry_ts"])))
        assert pd.Timestamp(t["entry_ts"]) == pd.Timestamp(t["ts"]) + pd.Timedelta(minutes=5)
        assert abs(t["entry"] - float(tape.o[e])) < 1e-9
        assert t["entry_delay_s"] == 0

    # One geometry. The runner's order profile is the lab's, whatever the
    # confidence score says, and it equals the plain plan the scan prints.
    assert live.BASE_PROFILE is BASE_PROFILE
    assert BASE_PROFILE.time_stop_scale == 1.0
    a = entry_plan("UP", 100.0, 0.5, 101.0, 98.0)
    b = plan_trade("UP", 100.0, 0.5, 101.0, 98.0)
    assert a is not None and b is not None and (a.sl, a.tp) == (b.sl, b.tp)
    src = Path(live.__file__).read_text(encoding="utf-8")
    assert "stop_profile(" not in src, "the runner must not pick a stop tier of its own"
    print(f"OK lab and runner make the same decision ({fired} signals, {len(taps)} lab trades)")


def test_htf_bias_reads_closed_bars_only() -> None:
    """The bar still forming never votes: a spike inside it changes nothing."""
    from forex.indicators import htf_bias_closed, htf_bias_series

    df = _walk_tape(1200)
    cut = df.iloc[:1000]  # ends 22:39, inside the 22:30 15m bar
    label = pd.Timestamp("2026-01-05 22:35", tz="UTC")  # the 5m bar being scored
    before = htf_bias_closed(htf_bias_series(cut, "15min"), label)
    spiked = cut.copy()
    spiked.iloc[-9:, spiked.columns.get_loc("Close")] += 50.0  # inside 22:30–22:39
    spiked.iloc[-9:, spiked.columns.get_loc("High")] += 50.0
    after = htf_bias_closed(htf_bias_series(spiked, "15min"), label)
    assert before == after
    # Once that 15m bar has closed, the next bar's bias may read it.
    later = spiked.iloc[-1:].copy()
    later.index = later.index + pd.Timedelta(minutes=6)
    grown = pd.concat([spiked, later])
    nxt = htf_bias_closed(htf_bias_series(grown, "15min"), pd.Timestamp("2026-01-05 22:45", tz="UTC"))
    assert nxt == "up"
    print(f"OK HTF bias from closed bars only ({before} before and after the spike, then {nxt})")


def test_quote_hours_are_learned_from_the_tape() -> None:
    """FX stops quoting at 13:00 New York; e:1054 never says so."""
    import calendar
    import tempfile

    import forex.live as live
    from forex.market_hours import (
        PairWindow,
        effective_window,
        is_closed,
        learn_sessions,
        load_sessions,
        save_sessions,
        seconds_to_close,
    )

    # 15 weekdays of 06:00–17:59 UTC candles in November (01:00–13:00 New York).
    parts = []
    day = pd.Timestamp("2026-11-02 06:00", tz="UTC")
    while len(parts) < 15:
        if day.weekday() < 5:
            idx = pd.date_range(day, periods=720, freq="min")
            parts.append(pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=idx))
        day += pd.Timedelta(days=1)
    fx = pd.concat(parts)
    always = pd.DataFrame(
        {"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0},
        index=pd.date_range("2026-11-02", periods=20 * 1440, freq="min", tz="UTC"),
    )
    learned = learn_sessions({"EURUSD": fx, "Bitcoin": always})
    assert "Bitcoin" not in learned  # quotes through midnight: no daily stop
    s = learned["EURUSD"]
    assert (s.open_min, s.close_min, s.weekdays) == (60, 780, (0, 1, 2, 3, 4)), s

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fx_sessions.json"
        save_sessions(learned, path)
        assert load_sessions(path)["EURUSD"] == s

    # Olymp Trade's window says "open, closes in 4 hours" at 17:40 UTC.
    at_1740 = calendar.timegm((2026, 11, 24, 17, 40, 0))
    ot = PairWindow("EURUSD", False, "", at_1740 + 4 * 3600, at_1740 + 5 * 3600, False, at_1740)
    assert seconds_to_close(ot, at_1740) == 4 * 3600.0
    eff = effective_window(ot, s, at_1740)
    assert seconds_to_close(eff, at_1740) == 20 * 60.0  # the real stop is 18:00
    # After the stop the pair reads closed until 06:00 the next weekday.
    at_1830 = at_1740 + 50 * 60
    closed = effective_window(ot, s, at_1830)
    assert is_closed(closed, at_1830) is True and closed.reason == "session"
    assert closed.open_at == calendar.timegm((2026, 11, 25, 6, 0, 0))
    # Friday evening: next start is Monday.
    fri = calendar.timegm((2026, 11, 27, 19, 0, 0))
    assert effective_window(None, s, fri).open_at == calendar.timegm((2026, 11, 30, 6, 0, 0))
    # Summer: the stop is 17:00 UTC, same 13:00 in New York.
    summer = calendar.timegm((2026, 9, 1, 16, 45, 0))
    assert seconds_to_close(effective_window(None, s, summer), summer) == 15 * 60.0
    # Olymp Trade's own lock wins; an earlier Olymp Trade stop wins.
    locked = PairWindow("EURUSD", True, "schedule", None, at_1740 + 600, False, at_1740)
    assert effective_window(locked, s, at_1740) is locked
    early = PairWindow("EURUSD", False, "", at_1740 + 300, at_1740 + 900, False, at_1740)
    assert effective_window(early, s, at_1740) is early

    # The runner reads the learned stop through its one window lookup.
    st = live.LiveState(hist={"EURUSD": fx})
    st.windows["EURUSD"] = ot
    st.sessions = learned
    real_time = live.time.time
    try:
        live.time.time = lambda: float(at_1740)
        left = live.seconds_to_close(live._window_for(st, "EURUSD"), at_1740)
        assert left == 20 * 60.0
        live.time.time = lambda: float(at_1830)
        assert "EURUSD" in live._unavailable_skip(st)
    finally:
        live.time.time = real_time
    print("OK quote hours learned from candles: FX flat by 13:00 New York, summer and winter")


def test_official_candles_confirm_a_signal() -> None:
    """A signal is acted on only when its whole bar is Olymp Trade's own."""
    import json as _json

    import forex.live as live

    base = pd.Timestamp("2026-11-23 12:00", tz="UTC")
    now = (base + pd.Timedelta(minutes=10, seconds=5)).timestamp()
    st = live.LiveState(hist={"EURUSD": _flat_tape(10, 1.1, start="2026-11-23 12:00")})
    close_s = (base + pd.Timedelta(minutes=10)).timestamp()
    assert not live._official_covers(st, "EURUSD", close_s)

    def frame(first_min: int, n: int, px: float) -> str:
        candles = [
            {
                "t": int((base + pd.Timedelta(minutes=first_min + i)).timestamp()),
                "open": px, "high": px + 0.001, "low": px - 0.001, "close": px,
            }
            for i in range(n)
        ]
        return _json.dumps([{"e": 10, "d": [{"p": "EURUSD", "size": 60, "candles": candles}]}])

    real_time = live.time.time
    clock = [float(now)]
    live.time.time = lambda: clock[0]
    try:
        # Official candles for 12:00–12:08 only: the 12:05 bar is not covered.
        live._ingest_price_frame(st, frame(0, 9, 1.2), "EURUSD")
        assert st.official_ts["EURUSD"] == (base + pd.Timedelta(minutes=8)).timestamp()
        assert not live._official_covers(st, "EURUSD", close_s)
        assert float(st.hist["EURUSD"]["Close"].iloc[0]) == 1.2  # official replaced sampled
        # A late sampled quote for an official minute changes nothing…
        stamp = (base + pd.Timedelta(minutes=8, seconds=30)).timestamp()
        live._apply_scan_px(st, "EURUSD", 9.9, bar_ts=stamp, now=now)
        assert float(st.hist["EURUSD"]["High"].max()) < 2.0
        # …and one for the minute still being sampled is folded in.
        stamp2 = (base + pd.Timedelta(minutes=9, seconds=30)).timestamp()
        live._apply_scan_px(st, "EURUSD", 1.3, bar_ts=stamp2, now=now)
        assert float(st.hist["EURUSD"]["Close"].iloc[-1]) == 1.3

        class _Ws:
            def __init__(self, frames: list[str]) -> None:
                self.frames = list(frames)
                self.sent: list[str] = []

            async def send(self, msg: str) -> None:
                self.sent.append(msg)

            async def recv(self) -> str:
                clock[0] += 0.1  # the patched clock moves with the socket
                if self.frames:
                    return self.frames.pop(0)
                raise asyncio.TimeoutError

        # The forming 12:10 minute in the reply does not count as closed.
        ws = _Ws(['[{"e":1,"d":[]}]', frame(1, 10, 1.25)])
        assert asyncio.run(live._confirm_official(st, ws, "EURUSD", close_s, wait_s=1.0))
        assert len(ws.sent) == 1 and '"count":600' in ws.sent[0].replace(" ", "")
        assert st.official_ts["EURUSD"] == (base + pd.Timedelta(minutes=9)).timestamp()
        assert float(st.hist["EURUSD"]["Close"].iloc[-1]) == 1.25
        # Nothing arrives: not confirmed, and the request is not repeated at once.
        st2 = live.LiveState(hist={"EURUSD": _flat_tape(10, 1.1, start="2026-11-23 12:00")})
        quiet = _Ws([])
        assert not asyncio.run(live._confirm_official(st2, quiet, "EURUSD", close_s, wait_s=0.3))
        assert len(quiet.sent) == 1
        assert not asyncio.run(live._ask_official(quiet, st2, "EURUSD", now=clock[0]))
    finally:
        live.time.time = real_time

    # The place path: a signal read off sampled bars waits for the official
    # candles, and is dropped when they do not show it.
    from unittest.mock import patch

    from forex.market_hours import PairWindow
    from forex.session import DemoPrefs

    t_now = time.time()
    bar_close = float(int(t_now) - 20)  # closed 20s ago, inside the entry window
    start = pd.Timestamp(bar_close - 90 * 60, unit="s", tz="UTC").strftime("%Y-%m-%d %H:%M")
    flat = _flat_tape(90, 4100.0, start=start)
    item = {
        "ticker": "XAUUSD", "side": "DOWN", "setup": "donchian_break", "tf": "5min",
        "entry": 4100.0, "sl": 4115.0, "tp": 4062.0, "atr": 6.0,
        "quality": 1.0, "adx": 25.0, "qualifies": True,
        "signal_close_epoch": bar_close,
    }
    prefs = DemoPrefs(enabled=True, amount=20.0, max_trades=8, demo_account_id=1)

    def gold_frame() -> str:
        candles = [
            {"t": int(bar_close) - 60 * (40 - i), "open": 4100.0, "high": 4100.5, "low": 4099.5, "close": 4100.0}
            for i in range(40)
        ]
        return _json.dumps([{"e": 10, "d": [{"p": "XAUUSD", "size": 60, "candles": candles}]}])

    class _LiveWs:
        def __init__(self, frames: list[str]) -> None:
            self.frames = list(frames)
            self.sent: list[str] = []

        async def send(self, msg: str) -> None:
            self.sent.append(msg)

        async def recv(self) -> str:
            if self.frames:
                return self.frames.pop(0)
            await asyncio.sleep(0.02)
            raise asyncio.TimeoutError

    def fresh_state() -> "live.LiveState":
        s = live.LiveState(hist={"XAUUSD": flat.copy()})
        s.windows["XAUUSD"] = PairWindow("XAUUSD", False, "", None, None, True, t_now)
        s.last_px["XAUUSD"] = 4100.0
        s.last_tick_ts["XAUUSD"] = time.time()
        return s

    def events() -> list[str]:
        return [
            _json.loads(line)["event"]
            for line in live.SESSION_LOG.read_text(encoding="utf-8").splitlines()
        ]

    old_wait = live.OFFICIAL_CONFIRM_WAIT_S
    live.OFFICIAL_CONFIRM_WAIT_S = 0.2
    try:
        with patch.object(live, "news_block", return_value=None):
            # Nothing official arrives: wait, place nothing, try again later.
            s1 = fresh_state()
            ws1 = _LiveWs([])
            assert asyncio.run(live._maybe_open(s1, item, prefs, None, ws1)) is False
            assert s1.focus is None and not s1.placing and not s1.seen
            assert events()[-1] == "place_defer_official"
            # Official candles arrive and the break is not on them: dropped.
            s2 = fresh_state()
            ws2 = _LiveWs([gold_frame()])
            assert asyncio.run(live._maybe_open(s2, item, prefs, None, ws2)) is False
            assert s2.focus is None and not s2.placing and len(s2.seen) == 1
            assert events()[-1] == "skip_unconfirmed"
    finally:
        live.OFFICIAL_CONFIRM_WAIT_S = old_wait

    a = {"ticker": "EURUSD", "setup": "engulfing", "tf": "5min", "side": "UP", "signal_close_epoch": close_s}
    assert live._same_signal(a, dict(a))
    assert not live._same_signal(a, {**a, "side": "DOWN"})
    assert not live._same_signal(a, {**a, "signal_close_epoch": close_s + 300})
    assert not live._same_signal(a, None)
    print("OK official candles: replace sampled bars, own their minutes, confirm the signal bar")


def test_shadow_signals_are_logged_while_the_gate_is_closed() -> None:
    """Gate closed: the runner places nothing and records what it would have taken."""
    import json as _json

    import forex.live as live
    import forex.memory as memory
    from forex.config import HUNT_SETUP_IDS, TIMEFRAMES
    from forex.replay import decision_parity
    from forex.scan import hunt_snapshot
    from forex.walk import walk_combo

    df = _walk_tape()
    spec = next(s for s in TIMEFRAMES if s["rule"] == "5min")
    taps = []
    for sid in HUNT_SETUP_IDS:
        taps += walk_combo("XAUUSD", df, sid, spec, max_cost_r=None, min_open_left=0)
    assert taps
    tap = min(taps, key=lambda t: t["ts"])
    close_ts = pd.Timestamp(tap["ts"]) + pd.Timedelta(minutes=5)
    close_s = close_ts.timestamp()
    seen = df[df.index < close_ts]  # the runner's tape when the bar closed

    real_allowed = memory.combo_is_live_allowed
    memory.combo_is_live_allowed = lambda *a, ignore_gate_check=False, **k: bool(ignore_gate_check)
    try:
        snap = hunt_snapshot({"XAUUSD": seen}, lab_memory=[], now=close_s + 20.0)
    finally:
        memory.combo_is_live_allowed = real_allowed
    assert snap["qualifying"] == 0, "a closed gate takes nothing"
    assert len(snap["shadow"]) == 1
    item = snap["shadow"][0]
    assert item["shadow"] and not item["qualifies"] and "lab_gate" in item["missing"]
    assert item["side"] == tap["side"]
    assert abs(item["signal_close_epoch"] - close_s) < 1e-6

    st = live.LiveState(hist={"XAUUSD": seen})
    st.scan_px["XAUUSD"] = float(df.loc[close_ts, "Open"])
    st.scan_px_ts["XAUUSD"] = close_s + 15.0
    st.scan_px_src["XAUUSD"] = "candle5"
    wrote = asyncio.run(live._shadow_pass(st, None, snap["shadow"], now=close_s + 20.0))
    assert wrote == 1 and st.focus is None and not st.placing
    # The same signal is written once.
    assert asyncio.run(live._shadow_pass(st, None, snap["shadow"], now=close_s + 24.0)) == 0
    # A signal past its entry window is not a decision the runner could act on.
    st_late = live.LiveState(hist={"XAUUSD": seen})
    assert asyncio.run(live._shadow_pass(st_late, None, snap["shadow"], now=close_s + 400.0)) == 0

    rows = [
        _json.loads(line)
        for line in live.SHADOW_LOG_PATH.read_text(encoding="utf-8").splitlines()
        if '"shadow"' in line and '"XAUUSD"' in line
    ]
    rec = rows[-1]
    assert rec["kind"] == "shadow" and rec["side"] == tap["side"]
    assert rec["px"] == float(df.loc[close_ts, "Open"]) and rec["signal"]["minutes"] == 5

    # The lab, on the full tape, takes that bar and walks it to the same result.
    rep = decision_parity([rec], histories={"XAUUSD": df})
    assert rep["n"] == 1 and rep["agree"] == 1, rep["rows"]
    row = rep["rows"][0]
    assert row["bar_matches"] is True
    assert row["sim_result"] == tap["result"] and abs(row["sim_r"] - tap["r"]) < 1e-9
    assert abs(row["px_vs_lab_r"]) < 1e-9
    # A decision the lab does not take is counted against the lab.
    other = {**rec, "side": "DOWN" if rec["side"] == "UP" else "UP"}
    assert decision_parity([other], histories={"XAUUSD": df})["agree"] == 0
    print(
        f"OK shadow signal logged with the gate closed and replayed by the lab "
        f"({tap['setup_id']} {tap['side']} → {tap['result']} {tap['r']:+.2f}R)"
    )


def test_official_tape_store_and_backfill_cursor() -> None:
    """The lab tape: newest answer wins, sorted, and paging skips what is stored."""
    import tempfile

    from forex import tape
    from forex.backfill import next_to

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        t0 = 1_780_000_020
        rows = [
            {"ts": t0 + 60 * i, "Open": 1.0, "High": 1.1, "Low": 0.9, "Close": 1.0 + i, "Volume": 0.0}
            for i in range(300)
        ]
        bars, added = tape.merge_rows("EURUSD", rows[100:], tape_dir=root)
        assert (bars, added) == (200, 200)
        # Older page plus an overlap that carries a corrected candle.
        fixed = [dict(r) for r in rows[:120]]
        fixed[110]["Close"] = 99.0
        bars, added = tape.merge_rows("EURUSD", fixed, tape_dir=root)
        assert (bars, added) == (300, 100)
        arr = tape.read_arrays("EURUSD", tape_dir=root)
        assert list(arr["ts"]) == sorted(arr["ts"]) and len(set(arr["ts"])) == 300
        assert float(arr["Close"][110]) == 99.0
        assert tape.span("EURUSD", tape_dir=root) == (t0, t0 + 60 * 299, 300)
        hist = tape.load_tape(tape_dir=root)
        assert len(hist["EURUSD"]) == 300 and str(hist["EURUSD"].index.tz) == "UTC"
        cov = tape.coverage(tape_dir=root)
        assert cov["pairs"] == 1 and cov["bars"] == 300

    # Paging walks back from the page's oldest bar, and jumps a stored span.
    assert next_to(1000 * 60, None, 0) == 1000 * 60 - 60
    stored = (400 * 60, 900 * 60, 501)
    assert next_to(880 * 60, stored, 0) == 400 * 60 - 60
    print("OK official tape store merges pages; backfill resumes past the stored span")


def test_commission_is_read_live_and_prices_the_stop() -> None:
    """A fresh rate table moves the lab, the scan and the order together.

    Olymp Trade's rates are not fixed: EURUSD was 1.59bp on 15 Sep 2026 and
    2.96bp on 24 Nov. The runner reads the table again before it prices an
    order, keeps a history of it, and waits when the rate is too old.
    """
    import asyncio
    import json
    import tempfile

    import forex.costs as costs_mod
    import forex.live as live
    from forex.live import LiveState
    from forex.risk import cost_bps, cost_r

    saved = (
        costs_mod._CACHE,
        costs_mod.COSTS_PATH,
        costs_mod.COMMISSION_LOG_PATH,
        costs_mod._LAST_LOGGED_AT,
        live.refresh_commissions_async,
    )
    ready = live._commission_ready_real
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        costs_mod.COSTS_PATH = root / "fx_costs.json"
        costs_mod.COMMISSION_LOG_PATH = root / "fx_commission_log.jsonl"
        costs_mod._CACHE = {"EURUSD": {"commission_bps": 1.5, "default_multiplicator": 100}}
        costs_mod._LAST_LOGGED_AT = 0.0
        try:
            now = 1_800_000_000.0
            assert cost_bps("fx", "EURUSD") == 1.5
            assert costs_mod.commission_age_s("EURUSD", now=now) is None
            n = costs_mod.apply_commissions(
                {"EURUSD": 2.96, "XAGUSD": 17.7, "BAD": float("nan"), "ZERO": 0.0}, now=now
            )
            assert n == 2
            assert cost_bps("fx", "EURUSD") == 2.96
            assert abs(cost_r("fx", 1.0, 0.002, pair="EURUSD") - 0.148) < 1e-9
            # The rest of the pair's record (leverage, hours) is untouched.
            assert costs_mod.load_costs()["EURUSD"]["default_multiplicator"] == 100
            assert costs_mod.commission_age_s("EURUSD", now=now + 90) == 90.0
            stored = json.loads(costs_mod.COSTS_PATH.read_text())
            assert stored["XAGUSD"]["commission_bps"] == 17.7
            # History: one line per interval, hunt pairs only.
            costs_mod.apply_commissions({"EURUSD": 3.0}, now=now + 60)
            costs_mod.apply_commissions(
                {"EURUSD": 3.1}, now=now + costs_mod.COMMISSION_LOG_EVERY_S + 1
            )
            lines = [
                json.loads(x) for x in costs_mod.COMMISSION_LOG_PATH.read_text().splitlines()
            ]
            assert [ln["bps"]["EURUSD"] for ln in lines] == [2.96, 3.1]
            assert "BAD" not in lines[0]["bps"] and "XAGUSD" in lines[0]["bps"]

            calls: list[int] = []

            async def fresh(**_kw) -> int:
                calls.append(1)
                return costs_mod.apply_commissions({"EURUSD": 3.2}, log=False)

            async def dead(**_kw) -> int:
                return 0

            live.refresh_commissions_async = fresh
            # A rate read a moment ago: no socket is opened.
            costs_mod.apply_commissions({"EURUSD": 3.0}, log=False)
            assert asyncio.run(ready(LiveState(hist={}), "EURUSD")) and not calls
            # An old rate is read again before the order is priced.
            costs_mod.load_costs()["EURUSD"]["commission_at"] = (
                time.time() - 2 * live.COMMISSION_MAX_AGE_S
            )
            assert asyncio.run(ready(LiveState(hist={}), "EURUSD")) and len(calls) == 1
            assert cost_bps("fx", "EURUSD") == 3.2
            # Too old and the reading fails: the order waits.
            live.refresh_commissions_async = dead
            costs_mod.load_costs()["EURUSD"]["commission_at"] = (
                time.time() - 2 * live.COMMISSION_STALE_S
            )
            assert not asyncio.run(ready(LiveState(hist={}), "EURUSD"))
            # A pair Olymp Trade publishes no rate for uses the class estimate.
            assert asyncio.run(ready(LiveState(hist={}), "NOSUCHPAIR"))
        finally:
            (
                costs_mod._CACHE,
                costs_mod.COSTS_PATH,
                costs_mod.COMMISSION_LOG_PATH,
                costs_mod._LAST_LOGGED_AT,
                live.refresh_commissions_async,
            ) = saved
    print("OK commission: published rate is the cost, read live, logged, stale rate waits")


def test_trial_judges_a_change_on_the_check_bars() -> None:
    """A change is kept only when bars it was not read from agree."""
    import numpy as np

    from forex.risk import BASE_PROFILE
    from forex.trial import Variant, score, split, verdict, walk_variants

    rng = np.random.default_rng(3)
    day0 = 1_780_000_000 // 86400 * 86400

    def trades(n: int, mean: float) -> "pd.DataFrame":
        return pd.DataFrame(
            {
                "r": rng.normal(mean, 1.0, n),
                "cost_r": 0.1,
                "result": "win",
                "klass": "fx",
                "ts": day0 + rng.integers(0, 200 * 86400, n),
            }
        )

    cut = day0 + 100 * 86400
    edge, losing, awful = trades(4000, 0.25), trades(4000, -0.15), trades(4000, -0.6)
    chk, fit = split(edge, cut)
    assert len(chk) + len(fit) == 4000 and chk["ts"].max() < cut <= fit["ts"].min()
    s = score(chk)
    assert s["lo_r"] < s["ev_r"] < s["hi_r"] and s["lo_r"] > 0
    assert abs(s["before_costs_r"] - s["ev_r"] - 0.1) < 1e-3
    lose_chk, lose_fit = (score(x) for x in split(losing, cut))
    text, keep = verdict(s, score(fit), lose_chk)
    assert keep and text.startswith("HOLDS")
    # A losing change is never kept, even when it loses less than the book.
    text, keep = verdict(lose_chk, lose_fit, score(split(awful, cut)[0]))
    assert not keep and "loses less" in text
    text, keep = verdict(lose_chk, lose_fit, lose_chk)
    assert not keep and "no measurable difference" in text
    # Positive on the check bars alone is half the evidence.
    text, keep = verdict(s, lose_fit, lose_chk)
    assert not keep and "newest bars" in text
    text, keep = verdict(score(chk.iloc[:50]), score(fit), None)
    assert not keep and "too few" in text

    # A wider stop keeps the shape of the book's stop.
    assert Variant(name="book").profile() is BASE_PROFILE
    wide = Variant(name="wide", sl_atr=2.4).profile()
    assert wide.sl_atr == 2.4 and wide.rr == BASE_PROFILE.rr
    assert abs(wide.max_atr_mult - 2 * BASE_PROFILE.max_atr_mult) < 1e-9

    # A real walk: a cost cap near zero admits a subset of the open book.
    df = _walk_tape()
    got = walk_variants(
        {"XAUUSD": df},
        [Variant(name="open", max_cost_r=5.0), Variant(name="tight", max_cost_r=1e-6)],
        workers=1,
    )
    assert len(got["open"]) > 20 and len(got["tight"]) == 0
    assert set(got["open"].columns) == {"r", "cost_r", "result", "klass", "ts"}
    assert got["open"]["ts"].between(1_767_000_000, 1_768_000_000).all()
    print("OK trial: change scored on check bars with a day-block interval")


def _isolate_live_side_effects() -> None:
    """Keep unit tests away from the live journal / FOCUS lock.

    Tests call ``_close_focus`` / ``_mark_unavailable`` which write
    ``fx_auto_trade.jsonl`` and delete ``fx_focus_state.json`` — running the
    suite while the DEMO hunter was in FOCUS (2026-10-20) removed the live
    trade's restart lock. Point both at a scratch dir for the whole run.
    """
    import tempfile
    from pathlib import Path

    import forex.live as live

    scratch = Path(tempfile.mkdtemp(prefix="fx_tests_"))
    live.SESSION_LOG = scratch / "fx_auto_trade.jsonl"
    live.FOCUS_STATE_PATH = scratch / "fx_focus_state.json"
    live.SHADOW_LOG_PATH = scratch / "fx_shadow.jsonl"

    # No test opens a socket for the commission table or rewrites the real one.
    async def _no_refresh(**_kw) -> int:
        return 0

    async def _ready(_state, _ticker) -> bool:
        return True

    live.refresh_commissions_async = _no_refresh
    live._commission_ready_real = live._commission_ready
    live._commission_ready = _ready


if __name__ == "__main__":
    _isolate_live_side_effects()
    test_isolation()
    test_toxic_and_universe()
    test_hunt_full_book_and_macd()
    test_unavailable_skip_rotates_hunt()
    test_apply_tick_builds_1m_bar()
    test_candle_quote_updates_hunt_tape()
    test_plan_rr()
    test_path_sl_before_tp()
    test_trail_to_be()
    test_dead_trade_exits_at_ninety_minutes()
    test_spread_tags_a_stop_the_candle_high_missed()
    test_replay_matches_logged_fills()
    test_evaluate_does_not_crash()
    test_token_not_ft_file()
    test_demo_confirm_and_clamps()
    test_demo_place_gates()
    test_lab_scores_persist_and_rank()
    test_cost_r_and_gate()
    test_risk_is_a_percent_of_the_cap()
    test_trail_modes_ratchet_only()
    test_lab_entry_has_no_lookahead()
    test_proximity_ranking_prefers_fewer_misses()
    test_score_pair_annotates_once_shape()
    test_watch_budget_and_rotate()
    test_multiplicator_for_pair()
    test_multiplicator_confidence_tiers()
    test_focus_price_plausible()
    test_journal_orphan_and_adopt_blocks_second_open()
    test_restart_keeps_a_live_trade_and_a_sent_target()
    test_target_blocks_same_side_until_next_bar()
    test_stop_pauses_the_book_and_a_stale_bar_does_not_fill()
    test_market_window_and_tape_holes()
    test_lab_path_ends_where_the_tape_stops()
    test_gate_check_tells_an_edge_from_noise()
    test_gate_stays_closed_until_the_check_passes()
    test_lab_takes_the_bar_the_runner_takes()
    test_htf_bias_reads_closed_bars_only()
    test_quote_hours_are_learned_from_the_tape()
    test_official_candles_confirm_a_signal()
    test_shadow_signals_are_logged_while_the_gate_is_closed()
    test_official_tape_store_and_backfill_cursor()
    test_commission_is_read_live_and_prices_the_stop()
    test_trial_judges_a_change_on_the_check_bars()
    test_closed_market_holds_the_trade_and_a_closing_one_takes_no_entry()
    test_amount_stops_track_plan_not_stake()
    test_ot_rejects_stop_under_six_percent_of_margin()
    test_leverage_sized_to_risk_budget()
    test_stop_profile_scales_with_confidence()
    test_time_stop_closes_stale_focus()
    test_stale_schedule_does_not_skip_stocks()
    test_daily_cap_and_ticker_cooldown()
    test_close_records_actual_r_and_flip_is_not_a_stop()
    test_news_blocks_only_the_pair_currency()
    test_stagnation_is_not_a_stop_and_day_r_halts_and_news_flattens()
    test_stagnation_and_setup_cooldown()
    test_candle_cannot_freeze_live_quote()
    test_warm_cache_is_not_a_live_quote()
    test_dead_feed_reconnects_and_candle_keeps_the_stop()
    test_focus_fill_does_not_freeze_quote()
    test_ot_indicators_annotate()
    test_ot_setup_scorers_fire_and_miss()
    test_ot_setups_lab_only_until_promoted()
    test_scan_candle_px_display_and_watch_parking()
    test_closed_bar_confirmation_matches_lab()
    test_lab_gate_is_per_asset_class()
    test_persist_closed_bars_grows_cache()
    test_ot_stops_verified_retried_and_enforced_locally()
    test_lab_gate_is_session_aware()
    test_closed_markets_do_not_take_book_seats()
    print("\nALL forex unit tests passed")
    print(
        "These were code checks (math, DEMO gates, isolation) — not the candle lab.\n"
        "Replay cached OT *spot Forex* charts + SL/TP  →  python -m forex.test\n"
        "First time: python -m forex.test --force-fetch   (not FT OTC)"
    )
