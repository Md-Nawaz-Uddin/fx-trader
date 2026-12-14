# AI-Generated Code - 2026-08-07 - Cursor
"""Phase A smoke tests — run: .venv/bin/python test_phase_a.py"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ft_balance import ACTIVE_PROFILE, get_profile
from ft_eval import evaluate_ft_1m
from ft_goals import GOALS
from ft_session_policy import POLICY


def _frame(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> pd.DataFrame:
    n = len(close)
    idx = pd.date_range("2026-06-01", periods=n, freq="1min", tz="UTC")
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": 1.0},
        index=idx,
    )


def mk_pullback_up(n: int = 180, seed: int = 1) -> pd.DataFrame:
    """Slow uptrend + late dip + bullish rejection (classic Phase A setup)."""
    rng = np.random.default_rng(seed)
    close = np.zeros(n)
    close[0] = 1.20
    for i in range(1, n):
        if i < n - 10:
            close[i] = close[i - 1] + rng.normal(0.000012, 0.00002)
        else:
            close[i] = close[i - 1] + rng.normal(-0.00002, 0.000015)
    open_ = close - 0.00001
    high = np.maximum(open_, close) + 0.00005
    low = np.minimum(open_, close) - 0.00005
    low[-1] = close[-1] - 0.00018
    high[-1] = close[-1] + 0.00003
    open_[-1] = close[-1] - 0.00002
    close[-1] = close[-1] + 0.00004
    return _frame(open_, high, low, close)


def mk_chop(n: int = 120, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 1.25 + np.cumsum(rng.normal(0, 0.00004, n))
    open_ = close - 0.00001
    high = np.maximum(open_, close) + 0.00006
    low = np.minimum(open_, close) - 0.00006
    return _frame(open_, high, low, close)


def mk_chase(n: int = 140, seed: int = 3) -> pd.DataFrame:
    close = 1.05 + np.linspace(0, 0.012, n)
    open_ = close - 0.00002
    high = close + 0.00008
    low = close - 0.00008
    high[-1] = close[-1] + 0.0005
    close[-1] = close[-1] + 0.0004
    return _frame(open_, high, low, close)


def _sweet_live(df: pd.DataFrame, *, up: bool = True) -> float:
    prev = float(df["Close"].iloc[-2])
    return prev * (1 + 0.00004) if up else prev * (1 - 0.00004)


def test_profile() -> None:
    p = get_profile()
    assert ACTIVE_PROFILE == "PHASE_A"
    assert p.name == "PHASE_A"
    assert p.require_30s_entry is False
    assert p.require_rejection is False
    assert p.use_5m_bias is True
    assert p.min_score >= 74
    assert p.min_adx >= 35
    assert p.max_abs_chg <= 0.0046
    assert p.max_same_dir == 2
    assert p.pace_low_taps == 3 and p.pace_high_taps >= 5
    assert POLICY.idle_rescan_s <= 400
    assert POLICY.circuit_pause_s >= 900
    assert POLICY.ticker_gap_s >= 400
    assert GOALS.target_wr <= 65
    assert "v3.7" in p.note
    print("OK profile / session / goals")


def test_same_dir_cap_without_score_override() -> None:
    from ft_session_policy import SessionPolicy

    pol = SessionPolicy()
    need, note = pol.same_dir_score_need("UP", 74)
    assert need == 74 and note is None
    assert pol.same_dir_blocked("UP", score=80) is None

    pol.register_place("UP", ticker="EURUSD")
    need, note = pol.same_dir_score_need("UP", 74)
    assert need == 74 and note is None
    assert pol.same_dir_blocked("UP", score=80) is None

    pol.register_place("UP", ticker="GBPUSD")
    # cap 2 — saturated score can no longer override correlation control
    assert pol.same_dir_blocked("UP", score=80) is not None
    assert pol.same_dir_blocked("UP", score=100) is not None
    assert pol.same_dir_blocked("DOWN", score=50) is None
    # same-ticker gap
    assert pol.ticker_gap_blocked("EURUSD") is not None
    print("OK same-dir cap ignores saturated score + pair gap")


def test_loss_pause_without_hardening() -> None:
    from ft_session_policy import SessionPolicy
    import time as _t

    pol = SessionPolicy()
    pol.register_place("UP", ticker="USDCHF")
    pol.on_trade_result("loss")
    pol.register_place("DOWN", ticker="EURUSD")
    assert pol.on_trade_result("loss") is None
    assert not pol.hardened and pol.loss_score_bump == 0
    pol.register_place("UP", ticker="GBPUSD")
    note = pol.on_trade_result("loss")
    assert note and "circuit-breaker" in note
    assert pol.pause_seconds_left() > 0
    assert not pol.hardened and pol.loss_score_bump == 0
    assert pol.direction_blocked("DOWN", adx=1, score=1) is None
    assert pol.thresholds().label.startswith("FT-PHASE_A")
    # During pause, hunter must stay put — no rotate spam that looks like missed taps
    pol.last_qualify_ts = _t.time() - 120
    pol.warmup_done_ts = _t.time() - 200
    assert pol.note_market(adx=40.0, abs_chg=0.004, qualifies=False) is None
    print("OK 3-loss pause resumes same rules; no score hardening; no pause-rotate")


def test_adaptive_idle_budget() -> None:
    """Hunter dwell must follow how close the pair is, not a flat 75s."""
    from ft_session_policy import SessionPolicy
    import time as _t

    pol = SessionPolicy()
    # Seed recent taps so starve-hold does not inflate the base cases.
    pol.place_times = [_t.time() - 60, _t.time() - 120, _t.time() - 180]
    base, why = pol.idle_budget_s(None)
    assert base == pol.idle_rescan_s and why == "base"

    # One live trigger away → wait past 75s, the window that cut setups at ~80–95s
    near, why_near = pol.idle_budget_s(["up_rejection"])
    assert near > pol.idle_rescan_s and near <= pol.max_idle_rescan_s
    assert "near-miss" in why_near

    # Wrong regime (structural misses) → leave sooner than base
    dead, why_dead = pol.idle_budget_s(["ema_stack", "adx_30_50", "sr_room_1.0atr"])
    assert dead == pol.dead_rescan_s and "wrong regime" in why_dead

    # Assembling setup buys a little extra grace on its own lane;
    # the first reading only seeds the baseline.
    assert pol.note_progress("A", 0.4) is False
    assert pol.note_progress("A", 0.5) is True
    grace, _ = pol.idle_budget_s(["up_rejection"], lane="A")
    assert grace >= near
    assert pol.idle_budget_s(["up_rejection"], lane="B")[0] == near

    # Ceiling holds even when every bonus stacks
    pol.rescan_streak = 10
    capped, _ = pol.idle_budget_s(["up_rejection"], lane="A")
    assert capped == pol.max_idle_rescan_s

    # 0 taps/hr → starve-hold sits much longer (anti thrash)
    starved = SessionPolicy()
    starved.place_times = []
    sb, sy = starved.idle_budget_s(None)
    assert sb >= 180.0 and "starve-hold" in sy

    # Near-ready pair is not abandoned at exactly 75s of idle
    pol2 = SessionPolicy()
    pol2.place_times = [_t.time() - 30]
    pol2.warmup_done_ts = _t.time() - 300
    pol2.last_qualify_ts = _t.time() - 80
    assert (
        pol2.note_market(
            adx=40.0,
            abs_chg=0.004,
            qualifies=False,
            missing=["up_rejection"],
            quality=0.9,
            lane="A",
        )
        is None
    )
    # …but a structurally wrong pair is dropped once past (starve) dead budget
    pol3 = SessionPolicy()
    pol3.place_times = []  # starve-hold → dead budget ≥120s
    pol3.warmup_done_ts = _t.time() - 300
    pol3.lane_idle_ts["A"] = _t.time() - 130
    why3 = pol3.note_market(
        adx=40.0,
        abs_chg=0.004,
        qualifies=False,
        missing=["ema_stack", "adx_30_50"],
        quality=0.2,
        lane="A",
    )
    assert why3 and "wrong regime" in why3
    assert pol3.rescan_streak == 1

    # Dual-focus: lane B's idle clock must not force-rotate lane A.
    pol4 = SessionPolicy()
    pol4.place_times = [_t.time() - 30]
    pol4.warmup_done_ts = _t.time() - 300
    pol4.lane_idle_ts["A"] = _t.time() - 20  # fresh
    pol4.lane_idle_ts["B"] = _t.time() - 200  # stale
    assert (
        pol4.note_market(
            adx=40.0,
            abs_chg=0.004,
            qualifies=False,
            missing=["up_rejection"],
            quality=0.8,
            lane="A",
        )
        is None
    )

    # Stale session last_qualify must NOT make a brand-new seat expire instantly
    # (this was the dual reconnect storm: 223s → 246s → 270s…).
    pol5 = SessionPolicy()
    pol5.place_times = [_t.time() - 30]
    pol5.warmup_done_ts = _t.time() - 400
    pol5.last_qualify_ts = _t.time() - 300
    assert (
        pol5.note_market(
            adx=40.0,
            abs_chg=0.004,
            qualifies=False,
            missing=["ema_stack", "adx_30_50"],
            quality=0.2,
            lane="A",
        )
        is None
    )
    pol5.reset_for_new_pair("A")
    assert (
        pol5.note_market(
            adx=40.0,
            abs_chg=0.004,
            qualifies=False,
            missing=["ema_stack", "adx_30_50"],
            quality=0.2,
            lane="A",
        )
        is None
    )
    print(
        f"OK adaptive hunter dwell: {pol.dead_rescan_s:.0f}s dead · "
        f"{pol.idle_rescan_s:.0f}s base · ≤{pol.max_idle_rescan_s:.0f}s near-miss"
    )


def test_pair_memory_loss_cool() -> None:
    from ft_memory import PairMemory

    m = PairMemory()
    # Any ticker cools after 1 loss
    note = m.record("USDCHF", "loss")
    assert note and "loss-cool" in note.lower()
    assert m.is_avoided("USDCHF")
    # No family-wide hard cool: only exact pair is blocked.
    m2 = PairMemory()
    note2 = m2.record("CADJPY", "loss")
    assert note2 and "loss-cool" in note2
    assert m2.is_avoided("CADJPY")
    assert m2.is_avoided("USDJPY") is None
    # Bayesian ranking penalizes repeated evidence without hard-blocking peers.
    m3 = PairMemory()
    m3.history["AUDUSD"] = m3._q("AUDUSD")
    m3.history["AUDCAD"] = m3._q("AUDCAD")
    note3 = m3.record("AUDUSD", "loss")
    assert note3 and "loss-cool" in note3
    assert m3.is_avoided("AUDCAD") is None
    assert m3.loss_cool_s == 15 * 60
    print("OK exact-pair 15m cool · no broad family starvation")


def test_v37_profile_notes() -> None:
    p = get_profile()
    assert "15m" in p.note or "HTF" in p.note
    assert "UP ADX 40" in p.note
    # UP now mirrors DOWN structurally instead of using a score cutoff
    assert p.up_require_rejection and p.down_require_rejection
    assert p.up_min_score == 0
    assert p.up_max_adx == 50.0
    from ft_memory import PairMemory

    m = PairMemory()
    assert "AUDNZD" in m.fragile_tickers
    note = m.record("AUDNZD", "loss")
    assert note and m.is_avoided("AUDNZD")
    print("OK v3.7 UP rejection mirror + AUDNZD fragile")


def test_bayesian_pair_prior() -> None:
    from ft_memory import PairMemory

    m = PairMemory()
    prior, n = m.posterior_wr("AUDCHF")
    assert abs(prior - 55.0) < 1e-9 and n == 0
    for result in ("loss", "loss", "win"):
        m.record("AUDCHF", result)
    posterior, n = m.posterior_wr("AUDCHF")
    assert n == 3 and 0 < posterior < 55
    assert m.rotate_penalty("AUDCHF") > 0
    assert m.is_avoided("AUDUSD") is None
    print("OK Bayesian pair prior ranks evidence without family block")


def test_htf_15m_helpers() -> None:
    from ft_eval import _htf_bias_15m

    df = mk_pullback_up(n=200, seed=3)
    bias = _htf_bias_15m(df)
    # Strong synthetic uptrend should lean up or flat, never down
    assert bias in {"up", "flat", None}
    assert bias != "down"
    print(f"OK 15m HTF helper bias={bias}")


def test_regime_setup_contract() -> None:
    from ft_eval import evaluate_ft_setups

    df = mk_pullback_up(n=200, seed=3)
    result = evaluate_ft_setups(df, shortlist_rank=True)
    assert result.setup_id in {
        "trend_pullback",
        "up_pullback_reclaim_v1",
        "up_pullback_reclaim_v2",
        "momentum_breakout",
        "range_reversal",
        "ot_rsi_law",
        "ot_jp_trend",
    }
    assert result.regime in {
        "trend",
        "up_reclaim",
        "expansion",
        "range",
        "ot_rsi_law",
        "ot_jp_trend",
    }
    assert 0.0 <= result.quality <= 1.0
    assert result.score == round(result.quality * 100)
    assert isinstance(result.block_tags, list)
    assert "vwap" not in {str(k).lower() for k in result.indicators}
    # One lane cannot borrow points from indicators in another regime.
    solo = evaluate_ft_setups(
        df,
        shortlist_rank=True,
        enabled_setups={"trend_pullback"},
    )
    assert solo.setup_id == "trend_pullback"
    none = evaluate_ft_setups(df, enabled_setups=set())
    assert not none.qualifies
    print(
        f"OK setup contract: {result.setup_id}/{result.regime} "
        f"quality={result.quality:.2f} blocks={len(result.block_tags)}"
    )


def test_structure_checks_present() -> None:
    from ft_eval import evaluate_ft_setups

    df = mk_pullback_up(n=200, seed=3)
    mom = evaluate_ft_setups(df, shortlist_rank=True, enabled_setups={"momentum_breakout"})
    mom_checks = mom.block_tags + mom.confluence
    assert "extension_le_1.5atr" in mom_checks
    assert "adx_25_50" in mom_checks
    assert "sr_level_broken" in mom_checks
    assert "sr_room_0.5atr" in mom_checks
    rng = evaluate_ft_setups(df, shortlist_rank=True, enabled_setups={"range_reversal"})
    rng_checks = rng.block_tags + rng.confluence
    assert "at_swing_sr" in rng_checks
    assert "htf_not_opposing" in rng_checks
    assert "sr_room_0.8atr" in rng_checks
    up = evaluate_ft_setups(
        df,
        shortlist_rank=True,
        enabled_setups={"up_pullback_reclaim_v1"},
    )
    up_checks = up.block_tags + up.confluence
    assert up.setup_id == "up_pullback_reclaim_v1"
    assert "bullish_pullback_structure" in up_checks
    assert "controlled_retrace_ema20" in up_checks
    assert "lower_wick_rejection" in up_checks
    assert "micro_high_reclaim" in up_checks
    assert "rsi_neutral_recovery" in up_checks
    assert "macd_slope_turn" in up_checks
    assert "not_near_swing_high" in up_checks
    assert "sr_room_0.6atr" in up_checks
    up_v2 = evaluate_ft_setups(
        df,
        shortlist_rank=True,
        enabled_setups={"up_pullback_reclaim_v2"},
    )
    up_v2_checks = up_v2.block_tags + up_v2.confluence
    assert "pullback_end_pattern" in up_v2_checks
    assert "previous_body_reclaim" in up_v2_checks
    assert "lower_wick_rejection" in up_v2_checks
    assert "stoch_gap_ge_5" in up_v2_checks
    assert "rsi14_52_58" in up_v2_checks
    assert "rsi4_le_65" in up_v2_checks
    assert "ema_atr_le_0.7" in up_v2_checks
    assert "adx_lt_50" in up_v2_checks
    assert "not_near_swing_high" in up_v2_checks
    assert "opposing_room_0.6atr" in up_v2_checks
    down = evaluate_ft_setups(
        df,
        shortlist_rank=True,
        enabled_setups={"trend_pullback"},
    )
    down_checks = down.block_tags + down.confluence
    assert "adx_35_48" in down_checks
    assert "rsi4_20_55_down" in down_checks
    assert "rsi14_32_50_down" in down_checks
    assert "stoch_gap_le_0_down" in down_checks
    assert "ema_atr_le_1.2_down" in down_checks
    for res in (mom, rng, up):
        assert "next_resistance" in res.indicators
        assert "next_support" in res.indicators
        assert "headroom_up_atr" in res.indicators
    print("OK S/R room + directional break checks on all three lanes")


def test_sr_break_is_directional() -> None:
    """A level must actually be crossed — proximity alone is not a break."""
    import pandas as pd
    from ft_eval import _build_sr_zones, sr_level_broken, sr_room_ok

    # Controlled tape: two clean reactions at the same support form one zone.
    n = 40
    base = 1.2000
    highs, lows, closes = [], [], []
    for i in range(n):
        if i in {12, 24}:
            lo, hi = base - 0.0010, base + 0.0002
        else:
            lo, hi = base - 0.0002, base + 0.0002
        lows.append(lo)
        highs.append(hi)
        closes.append(base)
    idx = pd.date_range("2026-08-08", periods=n, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {"Open": closes, "High": highs, "Low": lows, "Close": closes, "Volume": 1.0},
        index=idx,
    )
    atr_v = 0.0003
    zones = _build_sr_zones(df, atr_v)
    assert zones and max(z.strength for z in zones) >= 2
    support_zone = min(zones, key=lambda z: z.center)

    # One isolated pivot is not a valid S/R zone.
    one_touch = df.copy()
    one_touch.iloc[24, one_touch.columns.get_loc("Low")] = base - 0.0002
    assert not _build_sr_zones(one_touch.reset_index(drop=True), atr_v)

    def with_price(px: float) -> pd.DataFrame:
        d = df.copy()
        d.iloc[-1, d.columns.get_loc("Close")] = px
        d.iloc[-1, d.columns.get_loc("Low")] = min(
            float(d["Low"].iloc[-1]), px
        )
        d.iloc[-1, d.columns.get_loc("High")] = max(
            float(d["High"].iloc[-1]), px
        )
        return d

    in_front = support_zone.lower + 0.3 * atr_v  # inside/above zone; intact
    through = support_zone.lower - 0.3 * atr_v  # completed close through zone
    stale = support_zone.lower - 6.0 * atr_v  # long gone, chasing

    assert sr_level_broken("DOWN", in_front, with_price(in_front), atr_v) is False
    assert sr_level_broken("DOWN", through, with_price(through), atr_v) is True
    assert sr_level_broken("DOWN", stale, with_price(stale), atr_v) is False

    # A wick through support that closes back inside is rejection, not breakout.
    wick_only = with_price(in_front)
    wick_only.iloc[-1, wick_only.columns.get_loc("Low")] = through
    assert sr_level_broken("DOWN", in_front, wick_only, atr_v) is False

    # No room to the opposing level → trade must be refused
    tight = {"headroom_up_atr": 0.1, "headroom_down_atr": 5.0}
    assert sr_room_ok("UP", tight, min_atr=0.6) is False
    assert sr_room_ok("DOWN", tight, min_atr=0.6) is True
    print("OK S/R break requires crossing the level, not just nearness")

    from trade_planner import (
        LIVE_SETUP_LANES,
        Opportunity,
        approved_setup_ids,
        dual_focus_blacklist,
    )

    assert approved_setup_ids() == set(LIVE_SETUP_LANES)
    # Live DEMO: OT RSI/JP DOWN + HTF15 (session 12424903175–12425185322).
    assert approved_setup_ids() == {
        "ot_rsi_law",
        "ot_jp_trend",
    }
    a = Opportunity(
        name="A",
        ticker="EURUSD",
        pair="EUR/USD",
        ot_name="EUR/USD OTC",
        action="WAIT",
        score=0,
        price=1.0,
        live_price=1.0,
        candle_open=1.0,
        candle_high=1.0,
        candle_low=1.0,
        change_pct=0.0,
        updated_at="",
        expiry="—",
        expiry_range="",
        payout_pct=85.0,
        breakeven_wr=54.0,
        stake_pct=0.0,
        move_needed_pct=0.0,
        reason="",
        confidence="low",
        sparkline="",
        trend="sideways",
    )
    b = Opportunity(
        name="B",
        ticker="GBPUSD",
        pair="GBP/USD",
        ot_name="GBP/USD OTC",
        action="WAIT",
        score=0,
        price=1.0,
        live_price=1.0,
        candle_open=1.0,
        candle_high=1.0,
        candle_low=1.0,
        change_pct=0.0,
        updated_at="",
        expiry="—",
        expiry_range="",
        payout_pct=85.0,
        breakeven_wr=54.0,
        stake_pct=0.0,
        move_needed_pct=0.0,
        reason="",
        confidence="low",
        sparkline="",
        trend="sideways",
    )
    bl = dual_focus_blacklist(a, b)
    assert bl == {"EURUSD", "GBPUSD"}
    assert "EURUSD" in dual_focus_blacklist(a)
    assert "GBPUSD" not in dual_focus_blacklist(a)

    from ot_ws_feed import _focus_subscribe_aliases
    from trade_planner import (
        DUAL_FOCUS_DEFAULT,
        DUAL_MIN_SEAT_HOLD_S,
        DUAL_PEER_SWAP_COOLDOWN_S,
        _opportunity_side,
    )

    # Dual bag must seed BOTH instruments (old aliases[:2] bug only got A).
    dual_bag = ["EURUSD_OTC", "EURUSD", "GBPUSD_OTC", "GBPUSD"]
    assert _focus_subscribe_aliases(dual_bag) == ["EURUSD_OTC", "GBPUSD_OTC"]
    assert _focus_subscribe_aliases(["EURUSD", "EURUSD_OTC"]) == ["EURUSD_OTC"]
    assert DUAL_FOCUS_DEFAULT is False
    assert DUAL_PEER_SWAP_COOLDOWN_S == 20.0
    assert DUAL_MIN_SEAT_HOLD_S >= 180.0
    a.setup_id = "ot_rsi_law"
    a.action = "DOWN"
    b.setup_id = "ot_jp_trend"
    b.action = "UP"
    assert _opportunity_side(a) == "DOWN"
    assert _opportunity_side(b) == "UP"
    print("OK live=OT RSI/JP DOWN · dual subscribe · mutual blacklist")


def test_dynamic_market_watchlist() -> None:
    from ft_journal import FIELDS
    from trade_planner import (
        MIN_MARKET_PAYOUT_PCT,
        active_watchlist,
        asset_class_for,
        payout_for_asset,
    )

    # Default search universe is currency only (crypto/metal/index excluded
    # after a flat DOGE pair stalled a live session).
    wl = active_watchlist()
    tickers = {w[1] for w in wl}
    assert "EURUSD" in tickers
    for excluded in ("XAGUSD", "ETHUSD", "PEPEUSD", "EUROPE_X"):
        assert excluded not in tickers
    for _name, ticker, _pair, ot_name in wl:
        assert payout_for_asset(ticker, ot_name) >= MIN_MARKET_PAYOUT_PCT
        assert asset_class_for(ticker, ot_name) == "fx"

    # Opting into all classes still works for future analysis / widening.
    wl_all = active_watchlist(allowed_classes=None)
    tickers_all = {w[1] for w in wl_all}
    for ticker in ("EURUSD", "XAGUSD", "ETHUSD", "PEPEUSD", "EUROPE_X"):
        assert ticker in tickers_all

    assert asset_class_for("EURUSD") == "fx"
    assert asset_class_for("ETHUSD") == "crypto"
    assert asset_class_for("XAUUSD") == "metal"
    assert asset_class_for("EUROPE_X") == "index"
    assert {
        "asset_class",
        "payout_pct",
        "breakeven_wr",
        "setup_id",
        "regime",
        "quality",
        "block_tags",
        "indicators_json",
        "entry_second",
    } <= set(FIELDS)
    print(f"OK currency-only search n={len(wl)} · all-class n={len(wl_all)}")


def test_ft_catalog_parser() -> None:
    from ot_ws_feed import parse_ft_market_catalog

    raw = {
        "e": 70,
        "d": [
            {
                "name": "SOLUSD_OTC",
                "title": "Solana",
                "group": "crypto",
                "profitability": 0.90,
            },
            {
                "name": "EURUSD_OTC",
                "title": "EUR/USD",
                "group": "currency",
                "payout_percent": 85,
            },
            {
                "name": "LOCKED_OTC",
                "title": "Locked",
                "group": "index",
                "payout": 90,
                "locked_trading": True,
            },
            # Stocks-mode success fee is not an FT payout.
            {"id": "TSLA", "title": "Tesla", "sales_success_fee": 0.95},
        ],
    }
    assets = {a.ticker: a for a in parse_ft_market_catalog(raw)}
    assert assets["SOLUSD"].payout_pct == 90
    assert assets["SOLUSD"].asset_class == "crypto"
    assert assets["EURUSD"].payout_pct == 85
    assert assets["LOCKED"].locked
    assert "TSLA" not in assets
    print("OK nested FT catalog payout/parser safety")


def test_dynamic_aliases_and_history_gate() -> None:
    from ot_ws_feed import pair_aliases
    from trade_planner import make_ot_practice_stub

    assert pair_aliases("SOLUSD", "Solana OTC")[0] == "SOLUSD_OTC"
    assert pair_aliases("PEPEUSD", "PEPE OTC")[0] == "PEPEUSD_OTC"
    assert pair_aliases("DOGEUSD", "Dogecoin OTC")[0] == "DOGUSD_OTC"
    assert pair_aliases("EUROPE_X", "Europe Composite Index")[0] == "EUROPE_X"
    stub = make_ot_practice_stub("Solana", "SOLUSD", "SOLUSD", "Solana OTC", 90)
    assert stub.ot_candles == 0
    assert stub.score == 0 and not stub.qualifies
    assert stub.asset_class == "crypto"
    print("OK dynamic aliases + no-history cannot qualify")


def test_live_market_replaces_static_fallback() -> None:
    import ot_ws_feed
    from ot_ws_feed import OtMarketAsset
    from trade_planner import active_watchlist, payout_for_asset

    original = ot_ws_feed.fetch_ft_market_catalog
    ot_ws_feed.fetch_ft_market_catalog = lambda *_args, **_kwargs: [
        OtMarketAsset(
            ticker="SOLUSD",
            title="Solana",
            ot_name="Solana OTC",
            asset_class="crypto",
            payout_pct=91,
            aliases=("SOLUSD_OTC",),
        )
    ]
    try:
        # allowed_classes=None so the crypto catalog item is not class-filtered.
        wl = active_watchlist("test-token", allowed_classes=None)
    finally:
        ot_ws_feed.fetch_ft_market_catalog = original
    assert [w[1] for w in wl] == ["SOLUSD"]
    assert payout_for_asset("SOLUSD", "Solana OTC") == 91
    print("OK live market replaces static fallback + preserves payout")


def test_market_cache_freshness() -> None:
    import json
    import tempfile
    import time
    from pathlib import Path

    import ot_ws_feed
    from ot_ws_feed import OtMarketAsset

    original = ot_ws_feed.MARKET_CACHE_PATH
    with tempfile.TemporaryDirectory() as tmp:
        ot_ws_feed.MARKET_CACHE_PATH = Path(tmp) / "catalog.json"
        asset = OtMarketAsset(
            ticker="EURUSD",
            title="EUR/USD",
            ot_name="EUR/USD OTC",
            asset_class="fx",
            payout_pct=85,
        )
        ot_ws_feed._save_market_cache([asset])
        assert ot_ws_feed._load_market_cache(max_age_s=60)
        payload = json.loads(ot_ws_feed.MARKET_CACHE_PATH.read_text())
        payload["fetched_at"] = time.time() - 120
        ot_ws_feed.MARKET_CACHE_PATH.write_text(json.dumps(payload))
        assert not ot_ws_feed._load_market_cache(max_age_s=60)
    ot_ws_feed.MARKET_CACHE_PATH = original
    print("OK catalog cache fallback rejects stale data")


def test_stall_guard_config() -> None:
    from trade_planner import MAX_COLLECT_S, MAX_NO_MOVE_S, SEARCH_CLASSES

    # Currency-only search + hard stall bounds so a flat pair can't run for hours.
    assert SEARCH_CLASSES == ("fx",)
    assert 0 < MAX_NO_MOVE_S <= 600
    assert 0 < MAX_COLLECT_S <= 600
    print(
        f"OK stall guard: no-move≤{MAX_NO_MOVE_S:.0f}s · "
        f"collect≤{MAX_COLLECT_S:.0f}s · classes={SEARCH_CLASSES}"
    )


def test_imports() -> None:
    import trade_planner  # noqa: F401
    from ft_balance import profile_banner

    assert "PHASE_A" in profile_banner()
    print("OK imports")


def test_no_30s_gate() -> None:
    df = mk_pullback_up(seed=1)
    r = evaluate_ft_1m(df, live_price=_sweet_live(df), min_adx=20)
    assert r.warming_30s is False
    assert r.setup == "phase_a_1m"
    print(f"OK no 30s gate: {r.action} score={r.score} setup={r.setup}")


def test_qualifies_classic_pullback() -> None:
    df = mk_pullback_up(seed=3)
    r = evaluate_ft_1m(df, live_price=_sweet_live(df), min_adx=20)
    assert r.qualifies is True
    assert r.action == "UP"
    assert r.score >= 52
    assert r.warming_30s is False
    print(f"OK classic pullback qualifies: score={r.score} {r.reason[:70]}")


def test_shortlist_ranks_differ() -> None:
    scores: list[int] = []
    for i in range(8):
        df = mk_pullback_up(seed=1 + i) if i < 5 else mk_chop(seed=50 + i)
        r = evaluate_ft_1m(df, shortlist_rank=True, min_adx=20)
        scores.append(r.score)
        assert r.qualifies is False
        assert r.warming_30s is False
    assert len(set(scores)) >= 3, scores
    print(f"OK shortlist ranks differ: {scores}")


def test_hard_vetoes() -> None:
    df = mk_pullback_up(seed=1)
    last = float(df["Close"].iloc[-1])
    r = evaluate_ft_1m(df, live_price=last, min_adx=15)
    assert not r.qualifies
    assert any("chg" in b.lower() or "momentum" in b.lower() for b in r.hard_blocks)

    df2 = mk_chase()
    r2 = evaluate_ft_1m(df2, live_price=_sweet_live(df2), min_adx=15)
    assert not r2.qualifies
    assert any("EMA" in b or "chase" in b.lower() for b in r2.hard_blocks)
    assert r2.warming_30s is False
    print(f"OK hard vetoes: |chg|={r.hard_blocks[0][:40]} · chase={r2.hard_blocks[0][:40]}")


def test_calendar_validation_and_dedup() -> None:
    import pandas as pd

    from ft_validation import (
        breakeven_wr,
        calendar_split,
        dedupe_episodes,
        summarize,
    )

    idx = pd.date_range("2026-08-01", periods=1000, freq="1min", tz="UTC")
    split = calendar_split(idx, embargo_bars=10)
    assert split.phase(idx[100]) == "train"
    assert split.phase(split.train_end) is None
    assert split.phase(idx[-1]) == "test"
    rows = [
        {
            "ticker": "EURUSD",
            "setup_id": "up_pullback_reclaim_v1",
            "action": "UP",
            "bar_ts": str(idx[900 + minute]),
            "result": result,
        }
        for minute, result in ((0, "win"), (1, "loss"), (6, "win"))
    ]
    kept = dedupe_episodes(rows, min_gap_bars=5)
    assert len(kept) == 2
    stats = summarize(kept, payout_pct=85.0)
    assert stats["n"] == 2 and stats["wins"] == 2
    assert 54.0 < breakeven_wr(85.0) < 54.1
    print("OK calendar split embargo + episode dedup + payout stats")


def test_proximity_rank_prefers_near_ready() -> None:
    """Hunter should camp 1-trigger pairs over wrong-regime soft scores."""
    from ft_session_policy import (
        is_near_ready,
        is_wrong_regime,
        miss_breakdown,
        prefer_right_regime,
        proximity_key,
    )

    near = ["lower_wick_rejection"]  # trigger only
    dead = ["ema_stack", "htf_not_opposing", "adx_30_50"]  # structural
    mixed = ["ema_stack", "momentum_recovery"]

    assert miss_breakdown(near).structural == 0
    assert miss_breakdown(near).trigger == 1
    assert is_near_ready(near, max_structural=0, max_trigger=1)
    assert is_wrong_regime(dead)
    assert not is_wrong_regime(near)

    rows = [
        {"name": "dead", "miss": dead, "q": 0.99, "adx": 55.0},
        {"name": "near", "miss": near, "q": 0.80, "adx": 28.0},
        {"name": "mixed", "miss": mixed, "q": 0.95, "adx": 40.0},
    ]
    rows = prefer_right_regime(rows, missing_of=lambda r: r["miss"])
    assert all(r["name"] != "dead" for r in rows)
    rows.sort(
        key=lambda r: proximity_key(r["miss"], quality=r["q"], adx=r["adx"])
    )
    assert rows[0]["name"] == "near"
    print("OK proximity rank prefers near-ready over wrong-regime")


def test_ot_down_htf15_from_live_window() -> None:
    from ft_eval import evaluate_ft_setups
    from trade_planner import LIVE_SIDE_MODE

    assert LIVE_SIDE_MODE == "BOTH"
    df = mk_pullback_up(n=200, seed=3)
    law = evaluate_ft_setups(df, enabled_setups={"ot_rsi_law"})
    jp = evaluate_ft_setups(df, enabled_setups={"ot_jp_trend"})
    assert "htf15_align" in (law.block_tags + law.confluence)
    assert "htf15_align" in (jp.block_tags + jp.confluence)
    print(
        f"OK ot DOWN+HTF15 · law blocks={law.block_tags[:3]} "
        f"jp blocks={jp.block_tags[:3]}"
    )


def test_otc_orders_blocked():
    """OTC is off for good: the order entry point refuses it before anything is sent."""
    import ot_demo_trader as odt

    assert odt.BLOCK_OTC
    assert odt.is_otc_pair("EURUSD_OTC") and odt.is_otc_pair("ltcusd_otc")
    assert not odt.is_otc_pair("EURUSD") and not odt.is_otc_pair("ETHUSD")
    logged = []
    real_log = odt.auto_log
    odt.auto_log = lambda event, **kw: logged.append((event, kw))  # keep the live journal clean
    try:
        trader = odt.DemoAutoTrader("", amount=1.0)
        ok, why = trader.place("EURUSD_OTC", "UP", duration_s=60, journal_id="test-otc-block")
    finally:
        odt.auto_log = real_log
    assert ok is False and "OTC blocked" in why, (ok, why)
    assert trader.trades_sent == 0 and trader._q.empty()
    assert logged and logged[0][0] == "place_skip" and logged[0][1]["pair"] == "EURUSD_OTC"
    print("OK OTC orders are refused at DemoAutoTrader.place")


def test_payout_floor():
    """No order under the payout floor, with the payout unknown, or outside the asset's expiry limits."""
    import asyncio
    import json
    import sys
    import time

    import ot_demo_trader as odt

    assert odt.MIN_PAYOUT_PCT >= 75
    alive_wait = odt.ALIVE_WAIT_S
    row = lambda pair, pay, min_s=60, locked=False: {
        "id": pair, "winperc": pay, "min_duration": min_s, "max_duration": 82800,
        "locked": locked, "locked_trading": False,
    }
    table = json.dumps([{"e": 74, "d": [row("ETHUSD", 10, 300), row("LTCUSD", 80), row("Bitcoin", 80, 300, True)]}])
    logged, results = [], []
    real_log = odt.auto_log
    odt.auto_log = lambda event, **kw: logged.append((event, kw))  # keep the live journal clean
    try:
        trader = odt.DemoAutoTrader("", amount=1.0, on_result=lambda *a: results.append(a))
        assert trader.min_payout_pct == odt.MIN_PAYOUT_PCT
        ok, why = trader.place("ETHUSD", "UP", duration_s=300, journal_id="t-unknown")
        assert ok is False and "payout unknown" in why, (ok, why)  # no table yet: never place blind

        trader._ingest(table)
        assert trader.payout("ETHUSD") == 10 and trader.payout("LTCUSD") == 80 and trader.payout("XRPUSD") is None
        ok, why = trader.place("ETHUSD", "UP", duration_s=300, journal_id="t-low")
        assert ok is False and "payout 10% is under the 80% floor" in why, (ok, why)
        assert trader.ticket_block("LTCUSD", 300) == ("", "")
        assert trader.ticket_block("Bitcoin", 300)[0] == "locked"

        # The platform reprices each minute (e:72): ETH back up, LTC just under the floor.
        trader._ingest(json.dumps([{"e": 72, "d": [
            {"pair": "ETHUSD", "winperc": 82}, {"pair": "LTCUSD", "winperc": 79}, {"pair": "NOPE", "winperc": 90},
        ]}]))
        assert trader.ticket_block("ETHUSD", 300) == ("", "")
        assert trader.ticket_block("ETHUSD", 180)[0] == "expiry"  # ETH takes 5 minutes or longer
        assert trader.ticket_block("LTCUSD", 300)[0] == "payout"
        assert trader.payout("NOPE") is None  # a bare payout push does not make an asset tradable
        assert trader.ticket_block("NOPE", 300)[0] == "unknown"
        # A partial table row changes only what it carries (a lock here, not the payout).
        trader._ingest(json.dumps([{"e": 74, "d": [{"id": "ETHUSD", "locked_trading": True}]}]))
        assert trader.payout("ETHUSD") == 82 and trader.ticket_block("ETHUSD", 300)[0] == "locked"
        trader._ingest(json.dumps([{"e": 74, "d": [{"id": "ETHUSD", "locked_trading": False}]}]))
        assert trader.ticket_block("ETHUSD", 300) == ("", "")

        # Before an order the table is read once more on a brand-new connection: once a
        # minute, after that minute's repricing — and no confirmation means no order.
        assert odt._ft_table(table)["LTCUSD"]["payout"] == 80 and odt._ft_table("[{\"e\": 72, \"d\": []}]") is None
        assert trader.confirm_payouts() is False  # no socket thread: nothing can be confirmed
        clock, reads = [1_800_000_000 // 60 * 60 + 10.0], []
        fresh = {"ETHUSD": odt._ft_row(None, row("ETHUSD", 85, 300)), "LTCUSD": odt._ft_row(None, row("LTCUSD", 40))}

        async def read_table():
            reads.append(clock[0])
            return fresh if len(reads) == 1 else None

        trader._read_table, real_time = read_table, odt.time
        odt.time = type("Clock", (), {"time": staticmethod(lambda: clock[0]), "sleep": staticmethod(real_time.sleep)})
        try:
            assert not trader._confirmed()
            assert asyncio.run(trader._confirm_table()) and trader._confirmed() and len(reads) == 1
            assert trader.payout("ETHUSD") == 85 and trader.ticket_block("LTCUSD", 300)[0] == "payout"
            clock[0] += 30
            assert asyncio.run(trader._confirm_table()) and len(reads) == 1  # same minute: not read again
            clock[0] += 60
            assert not trader._confirmed()  # a new minute reprices: last minute's reading is void
            assert asyncio.run(trader._confirm_table()) is False and len(reads) == 2
        finally:
            odt.time = real_time

        # Last gate before the wire: a request that reaches the socket loop is still refused.
        class Ws:
            sent: list = []

            async def send(self, message):
                self.sent.append(message)

            async def recv(self):
                await asyncio.sleep(3600)

        confirm = [True]

        async def confirm_table():
            return confirm[0]

        trader._confirm_table = confirm_table
        trader.demo_account_id = 1
        req = odt.TradeRequest(pair="LTCUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-gate")
        asyncio.run(trader._execute(Ws(), req))
        assert req.ok is False and "under the 80% floor" in req.message and req.done.is_set(), req.message
        assert not Ws.sent, "an order below the floor reached the socket"
        confirm[0] = False
        blind = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-blind")
        asyncio.run(trader._execute(Ws(), blind))
        assert blind.ok is False and "could not be confirmed" in blind.message and not Ws.sent, blind.message
        confirm[0] = True

        # The fill reports the payout the platform really gave, and the result carries it on.
        fill = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-fill")
        accepted = json.dumps([{"e": 22, "d": [{
            "group": "demo", "pair": "ETHUSD", "dir": "up", "id": 77, "status": "proceed", "winperc": 82,
        }]}])
        assert trader._parse_place_response(accepted, fill) is True
        assert fill.payout == 82 and fill.message.endswith("at 82%"), fill.message
        trader._ingest(json.dumps([{"e": 26, "d": [{
            "group": "demo", "pair": "ETHUSD", "dir": "up", "id": 77, "status": "win",
            "balance_change": 0.82, "winperc": 82, "amount": 1,
        }]}]))
        assert results and results[0][1] == "win" and results[0][3]["payout"] == 82, results

        # A fill that comes back under the floor means the table was already out of date:
        # the fill is believed, and the table is read again before any further order.
        class FillWs(Ws):
            """Has frames waiting: either from the start, or only once an order has been sent."""

            def __init__(self, frames, after_order=True):
                self.frames, self.after_order = list(frames), after_order

            async def recv(self):
                ordered = any(json.loads(m)[0]["e"] == odt.E_PLACE for m in self.sent)
                if self.frames and (ordered or not self.after_order):
                    return self.frames.pop(0)
                await asyncio.sleep(3600)

        Ws.sent = []
        trader._pair_cat["ETHUSD"] = "digital"
        trader._last_rx = trader._confirmed_at = time.time()
        assert trader.ticket_block("ETHUSD", 300) == ("", "")  # the table says 85%
        cut = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-cut")
        asyncio.run(trader._execute(FillWs([json.dumps([{"e": 22, "d": [{
            "group": "demo", "pair": "ETHUSD", "dir": "up", "id": 78, "status": "proceed", "winperc": 63,
        }]}])]), cut))
        assert cut.ok and cut.payout == 63 and len(Ws.sent) == 1, cut.message
        assert trader.payout("ETHUSD") == 63 and trader.ticket_block("ETHUSD", 300)[0] == "payout"
        assert trader._confirmed_at == 0.0  # the next order has the table read afresh first
        again = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-again")
        asyncio.run(trader._execute(Ws(), again))
        assert again.ok is False and "under the 80% floor" in again.message and len(Ws.sent) == 1, again.message

        # A payout cut that has arrived but is still unread on the socket stops the order too.
        back_up = json.dumps([{"e": 72, "d": [{"pair": "ETHUSD", "winperc": 85}]}])
        trader._ingest(back_up)
        Ws.sent, trader._last_rx = [], time.time()
        unread = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-unread")
        waiting = FillWs([json.dumps([{"e": 72, "d": [{"pair": "ETHUSD", "winperc": 63}]}])], after_order=False)
        asyncio.run(trader._execute(waiting, unread))
        assert unread.ok is False and "payout 63% is under the 80% floor" in unread.message, unread.message
        assert not Ws.sent, "an order left although a payout cut was waiting on the socket"
        trader._ingest(back_up)  # back to 85% for the rest

        # Waiting for a frame and giving up must never interrupt the socket's own read
        # (that broke a connection mid-table), and must never lose a frame.
        class Sock:
            def __init__(self):
                self.inbox, self.interrupted = asyncio.Queue(), 0

            async def recv(self):
                try:
                    item = await self.inbox.get()
                except asyncio.CancelledError:
                    self.interrupted += 1
                    raise
                if isinstance(item, Exception):
                    raise item
                return item

            async def send(self, message):
                self.inbox.put_nowait(f"echo {message}")

        async def frames_check():
            sock = Sock()
            async with odt._Frames(sock) as rx:
                for _ in range(3):
                    try:
                        await asyncio.wait_for(rx.recv(), timeout=0.01)
                        raise AssertionError("a frame came from nowhere")
                    except asyncio.TimeoutError:
                        pass
                assert sock.interrupted == 0  # three waits given up, the socket read untouched
                for n in range(3):
                    sock.inbox.put_nowait(f"frame {n}")
                await rx.send("ping")
                got = [await asyncio.wait_for(rx.recv(), timeout=1) for _ in range(4)]
                assert got == ["frame 0", "frame 1", "frame 2", "echo ping"], got
                sock.inbox.put_nowait(ConnectionError("closed"))
                for _ in range(2):  # a dead socket says so on every call, it never hangs
                    try:
                        await asyncio.wait_for(rx.recv(), timeout=1)
                        raise AssertionError("a closed socket kept quiet")
                    except ConnectionError:
                        pass
            return sock.interrupted

        assert asyncio.run(frames_check()) == 0

        # A socket that stopped answering (payouts may be stale): the order is held back,
        # tried once more on a new socket, then dropped — and never sent late.
        odt.ALIVE_WAIT_S, Ws.sent = 0.2, []
        dead = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-dead")
        trader._last_rx = time.time() - 60
        asyncio.run(trader._execute(Ws(), dead))
        assert dead.retried and trader._reconnect and not dead.done.is_set() and trader._q.get_nowait() is dead
        trader._last_rx = time.time() - 60
        asyncio.run(trader._execute(Ws(), dead))
        assert dead.done.is_set() and dead.ok is False and "socket silent" in dead.message, dead.message
        assert Ws.sent and all(json.loads(m)[0]["e"] == odt.E_PING for m in Ws.sent), "an order left on a silent socket"
        late = odt.TradeRequest(pair="ETHUSD", direction="up", duration_s=300, amount=1.0, journal_id="t-late")
        late.created -= odt.STALE_ORDER_S + 1
        trader._last_rx, Ws.sent = time.time(), []
        asyncio.run(trader._execute(Ws(), late))
        assert late.ok is False and "waited too long" in late.message and not Ws.sent, late.message

        # Paper mode follows payouts but can never send an order.
        paper = odt.DemoAutoTrader("", amount=1.0, read_only=True)
        paper._ingest(json.dumps([{"e": 74, "d": [row("LTCUSD", 85)]}]))
        ok, why = paper.place("LTCUSD", "UP", duration_s=300, journal_id="t-paper")
        assert ok is False and "paper mode" in why, (ok, why)
        assert trader.trades_sent == 0 and trader._q.empty() and paper._q.empty()
    finally:
        odt.auto_log, odt.ALIVE_WAIT_S = real_log, alive_wait
    assert [e for e, _ in logged].count("place_skip") == 3

    import ft_rule_runner as rr

    argv = sys.argv
    sys.argv = ["ft_rule_runner.py", "--min-payout", "70"]
    try:
        rr.main()
        raise AssertionError("a floor under 75% was accepted")
    except SystemExit as exc:
        assert "may not go under 75%" in str(exc), exc
    finally:
        sys.argv = argv
    print("OK payout floor: no ticket under 80%, with payout unknown, or shorter than the asset's minimum expiry")


def test_store_update_is_not_an_asset():
    """A history update running in another process must never be read as an extra asset."""
    import tempfile
    from pathlib import Path

    import ft_data_backfill as bf
    import ft_rule_runner as rr
    import ft_strategy_lab as lab

    real = bf.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        bf.DATA_DIR = lab.DATA_DIR = Path(tmp)
        try:
            bars = {1796000000 + 60 * i: (1.0 + i, 2.0 + i, 0.5 + i, 1.5 + i) for i in range(3000)}
            for pair in ("AAA", "BBB"):
                bf.save_store(pair, 60, bars, "crypto")
            folder = bf.store_path("x", 60, "crypto").parent
            (folder / "AAA.4242.tmp.npz").write_bytes(b"half a zip")  # someone else's update, mid-write
            assert rr.market_pairs("crypto", 60) == ["AAA", "BBB"]
            assert list(lab.load_grid(60, market="crypto")["pairs"]) == ["AAA", "BBB"]
            assert bf.load_store("AAA", 60, "crypto") == bars
            # a finished save leaves no temp file of its own behind
            assert sorted(f.name for f in folder.iterdir()) == ["AAA.4242.tmp.npz", "AAA.npz", "BBB.npz"]
        finally:
            bf.DATA_DIR = lab.DATA_DIR = real
    print("OK store: a half-written history update is not read as an asset")


if __name__ == "__main__":
    test_profile()
    test_same_dir_cap_without_score_override()
    test_loss_pause_without_hardening()
    test_adaptive_idle_budget()
    test_pair_memory_loss_cool()
    test_v37_profile_notes()
    test_bayesian_pair_prior()
    test_htf_15m_helpers()
    test_regime_setup_contract()
    test_structure_checks_present()
    test_sr_break_is_directional()
    test_dynamic_market_watchlist()
    test_ft_catalog_parser()
    test_dynamic_aliases_and_history_gate()
    test_live_market_replaces_static_fallback()
    test_market_cache_freshness()
    test_stall_guard_config()
    test_imports()
    test_no_30s_gate()
    test_qualifies_classic_pullback()
    test_shortlist_ranks_differ()
    test_hard_vetoes()
    test_calendar_validation_and_dedup()
    test_proximity_rank_prefers_near_ready()
    test_ot_down_htf15_from_live_window()
    test_otc_orders_blocked()
    test_payout_floor()
    test_store_update_is_not_an_asset()
    print("\nALL Phase A tests passed")
