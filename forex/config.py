# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Isolated Forex paths. Never read the Fixed Time token or cache."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
TOKEN_PATH = ROOT / ".ot_access_token"
CACHE_DIR = ROOT / ".ot_fx_cache"
# Olymp Trade's own closed 1m candles, months deep — the lab's tape
# (python -m forex.backfill). The runner keeps using the short warm cache.
TAPE_DIR = ROOT / ".ot_fx_tape"
DEBUG_PATH = ROOT / ".ot_ws_debug.log"
CATALOG_PATH = ROOT / ".ot_market_catalog.json"
JOURNAL_PATH = DATA_DIR / "fx_journal.jsonl"
LAB_REPORT_PATH = DATA_DIR / "fx_lab_report.json"
LAB_TAPS_PATH = DATA_DIR / "fx_lab_taps.json"
LAB_HISTORY_PATH = DATA_DIR / "fx_lab_history.jsonl"
# Survives process restart so we don't open a 2nd DEMO while one is still live.
FOCUS_STATE_PATH = DATA_DIR / "fx_focus_state.json"
# Daily quote hours per pair, learned from the official candles (FX and
# metals stop at 20:00 Cyprus time; Olymp Trade's e:1054 does not say so).
SESSIONS_PATH = DATA_DIR / "fx_sessions.json"
# What the hunter would have taken while the gate is closed, and every fill's
# signal bar — the record the lab is checked against (python -m forex.replay).
SHADOW_LOG_PATH = DATA_DIR / "fx_shadow.jsonl"
# Every `python -m forex.trial` run: what was changed and what the check bars said.
TRIALS_PATH = DATA_DIR / "fx_trials.jsonl"

# Currency only — same idea as FT search, values sized for Forex (hours, not 1m).
TOXIC_PAIRS = frozenset({"AUDNZD", "NZDCAD"})

ATR_PERIOD = 14
EMA_FAST = 20
EMA_SLOW = 50
SL_ATR = 1.2
RR = 2.0

# --- Stop / target geometry by confidence ----------------------------------
# Every live trade used to get the same shape: structure SL clamped to the
# 2.5xATR ceiling and RR 2.0. That made each stop the widest allowed, so the
# target sat 5xATR away and trades ran for hours. Size the geometry off the
# same confidence score that picks the multiplicator instead.
#
# Measured on the cached 5min tape (python -m forex.sweep --profiles):
#   current (1.2/2.0/2.5)  n=470  WR 51.4%  EV 0.164R  median 66min
#   low     (1.0/1.5/1.6)  n=227  WR 51.0%  EV 0.183R  median 41min
#   mid     (1.2/2.0/2.0)  n=370  WR 47.2%  EV 0.200R  median 57min
#   high    (1.5/2.5/2.5)  n=479  WR 49.6%  EV 0.216R  median 69min
# RR 2.5 at the top tier is not a guess — RR 2.0 on the same 1.5xATR stop
# measured 0.135R. Re-run the sweep before changing these.
#
#   (sl_atr, rr, min_atr_mult, max_atr_mult, time_stop_scale)
STOP_PROFILE_LOW = (1.0, 1.5, 0.4, 1.6, 0.5)
STOP_PROFILE_MID = (1.2, 2.0, 0.4, 2.0, 0.75)
STOP_PROFILE_HIGH = (1.5, 2.5, 0.5, 2.5, 1.0)
CONF_TIER_MID = 0.65  # below this -> LOW profile
CONF_TIER_HIGH = 0.82  # at/above this -> HIGH profile

# --- Amount-type SL/TP (OT sends $ P&L, not price) -------------------------
# OT refuses tiny stops (incorrect_stop_condition). These are the broker
# minimums in absolute dollars. They must NEVER scale with the stake: a
# 0.25*stake floor turned a $32 trade into a fixed -$8 / +$16 (25% / 50%),
# overriding the ATR plan and neutering the breakeven trail.
MIN_STOP_USD = 0.25
MIN_TARGET_USD = 0.13
# OT refuses an amount-type stop below this fraction of the MARGIN (the
# `amount` field), with incorrect_stop_condition. Probed on DEMO XAGUSD
# 2026-10-20: 5% refused, 6% accepted, for both SL and TP, at ×5 and at ×25
# — so it is a fraction of margin, not of notional. Round up to the cent.
MIN_STOP_FRAC = 0.06
MIN_TP_FRAC = 0.06
# Hard risk budget: the dollar stop may never exceed this fraction of stake.
MAX_RISK_FRAC = 0.15

# Round-trip cost in basis points of entry price for a pair with NO published
# commission. Every pair Olymp Trade publishes a rate for (e:1051) is priced
# at that rate: on the 62 demo fills the published rate was the whole cost
# (risk.cost_bps). These class figures are only the fallback.
COST_BPS_BY_CLASS: dict[str, float] = {
    "fx": 6.0,
    "metal": 9.0,
    "crypto": 20.0,
    "commodity": 12.0,
    "index": 10.0,
    "composite": 12.0,
    "stock": 12.0,
    "etf": 12.0,
    "other": 12.0,
}
# A trade is only worth taking if the stop is wide relative to the round-trip
# cost. cost_r above this is a structural loser no matter how good the signal.
# Was 0.25 until 2026-11-24. On the 365-day official tape the six hunt setups
# earn 0.00R before costs at every cap, so the result is the cost itself. On
# the eight months no rule had been read from (25 Nov 2025 – 23 Jul 2026):
#   cap 0.25R  n=30,606  EV −0.175R  (90% interval −0.197 … −0.150)
#   cap 0.15R  n=11,741  EV −0.111R  (−0.146 … −0.074)
#   cap 0.10R  n= 4,149  EV −0.077R  (−0.127 … −0.022)
# The four months after read −0.149R, −0.042R and −0.078R. 0.15 keeps a
# usable sample and loses a third less per trade on the untouched months.
# It does not make the book positive.
MAX_COST_R = 0.15

# --- Exit management -------------------------------------------------------
# "be"          : lock SL at entry after TRAIL_AT_R (legacy)
# "chandelier"  : ATR trail from best price, no breakeven scratch
# "be_then_atr" : BE at 1R, then ATR trail (default; keeps a floor, rides trend)
EXIT_MODE = "be_then_atr"
TRAIL_ATR_MULT = 2.5  # Chandelier-style distance from best price
TRAIL_START_R = 1.0  # only start trailing after this much favorable travel
# Ignore tick extremes beyond this many R from entry (poisoned quotes).
TRAIL_MAX_EXCURSION_R = 8.0
# Never trail-lock more than this many R of profit (≈ TP zone).
TRAIL_MAX_LOCK_R = 2.5
# Live FOCUS: don't spam e:1034. Only modify when the stop really improves.
MODIFY_MIN_R_STEP = 0.25  # new SL must beat current by ≥ this many R
MODIFY_MIN_INTERVAL_S = 20.0  # and at most one modify per this many seconds
# --- Closed-bar confirmation (2026-10-20) ----------------------------------
# The lab only measured signals on CLOSED tf bars, entered on the next 1m bar.
# Live used to score the FORMING 5m bar, so an engulfing body that was big
# enough at 10:03 could shrink back by 10:05 — every WATCH showed engulf_body
# flickering and the lab stats did not apply to what was being placed.
# A closed signal is valid for entry only this long after the bar close.
SIGNAL_ENTRY_WINDOW_S = 150.0
ADX_TREND_LO = 18.0
# Was 42 — strong trends on majors often print ADX 45–80; capping there
# left the hunter idle for long stretches with no pattern allowed.
ADX_TREND_HI = 55.0
DONCHIAN = 20
TRAIL_AT_R = 1.0  # move SL to entry after 1R
MIN_WARM_1M = 200
# Warm tape older than this is stale for decisions — runner force-fetches.
# (Count alone passed a 758h-old cache as "warm" on 2026-10-20.)
CACHE_MAX_AGE_S = 2 * 3600.0
MAX_OPEN = 1
# Cap is per UTC day (not per process lifetime). Silent refusal at this number
# is what left the hunter idle for hours after six DEMO fills.
MAX_TRADES_PER_DAY = 8
DAILY_LOSS_HALT_R = 3.0
# After a loss the book keeps scanning. This only stops the same ticker from
# being re-fired on the candle that just lost — not a pause of the hunt.
TICKER_LOSS_COOLDOWN_S = 15 * 60.0
# A 5m stop inside this many basis points is noise, not a pattern. On the
# trades the live gate would have taken (n=568): under 8bp was −0.10R
# (n=89, WR 38%), 8–15bp was flat, 15bp and wider was +0.16R to +0.77R.
# USDJPY 2026-10-21 was a 4.7bp stop and died in 4 minutes.
MIN_STOP_BPS = 15.0
# An engulfing bar that is already 8 ATR from the 20-bar extreme is the
# end of the move. On the admitted 5min tape: travel <8 ATR n=74 EV +0.145,
# travel >=8 n=21 EV −0.132. macd_power still pays when extended
# (>=10 ATR EV +0.23, n=26), so this cap is engulfing only.
ENGULF_MAX_TRAVEL_ATR = 8.0
# A stretch this long with no 1m bar is a hole in the tape: the market closed
# or the cache has no data there. The lab ends a trade at the last bar before
# it, the way live must flatten before a close. Stepping over holes and
# filling the stop on the far side was the lab's whole edge on 2026-11-07:
# the 53 gate trades carried across a hole were +0.64R, the 130 on
# continuous tape −0.13R.
TAPE_HOLE_MIN = 20.0
# Open minutes a pair must still have before its close for a new entry, and
# minutes of unbroken tape it must have behind the signal. Measured on the
# hole-free 5min book (n=1695, EV −0.112R, 2026-11-23):
#   under 30 open minutes left   n=84   EV −0.30R  (spread paid, no time to work)
#   under 30 minutes of tape     n=605  EV −0.19R  vs −0.07R for the rest,
#                                       the same gap on each half of the tape
# With both rules the book is n=1035, EV −0.055R. NQ 2026-11-23 was bought
# five minutes before its market locked. Live reads the close from Olymp
# Trade's own window (e:1054); the lab reads it from the tape.
ENTRY_MIN_OPEN_LEFT_MIN = 30
ENTRY_MIN_SINCE_OPEN_MIN = 30
# An open trade is flattened this long before its market stops trading, the
# way the lab ends a path at the last bar before the tape stops.
FLATTEN_BEFORE_CLOSE_S = 120.0
# No new entry this close to a High-impact print in one of the pair's
# currencies (Forex Factory week feed). The release is the move, not the pattern.
NEWS_PAD_S = 15 * 60.0
# Dead-trade exit: if price never travels in our favor, don't sit for the full
# 4h time stop. Live USDCAD #363010187 sat 3h+ at MFE 0.11R; GBPNZD losers
# printed MFE 0.04R then full stops. Cut those early.
STAGNATION_AFTER_S = 90 * 60.0
STAGNATION_MAX_MFE_R = 0.25
# After this many losses on the same setup in a UTC day, pause that setup.
SETUP_LOSS_STREAK = 2
SETUP_COOLDOWN_S = 2 * 3600.0
RISK_PER_TRADE = 1.0
DEMO_ONLY = True
# DEMO practice cap (not real money). Raised so stake prompts like 7 are honored.
MAX_DEMO_STAKE = 50.0
# Captured stocks DEMO used multiplicator 10 (AAPL 2026-09-14).
DEFAULT_MULTIPLICATOR = 10

# Scanner walks these TFs. Entry TF is whichever actually qualifies — not a
# fixed clock. SL/TP come from that TF's ATR and swing.
TIMEFRAMES: tuple[dict, ...] = (
    {"rule": "5min", "minutes": 5, "time_stop_min": 4 * 60, "htf_rule": "15min"},
    {"rule": "15min", "minutes": 15, "time_stop_min": 8 * 60, "htf_rule": "1h"},
    {"rule": "1h", "minutes": 60, "time_stop_min": 24 * 60, "htf_rule": "1h"},
)
# Live hunt: 5m only. Lab still scores 15m/1h — they were −EV on this tape.
HUNT_TF_RULES: tuple[str, ...] = ("5min",)
# Prefer classes that were +EV (or near) on the last lab. Composites/indices
# are searchable; live still requires lab +EV per combo.
HUNT_CLASSES: tuple[str, ...] = (
    "metal",
    "crypto",
    "commodity",
    "stock",
    "etf",
    "fx",
    "index",
    "composite",
)
# How long to skip a pair after OT says pair_unavailable (US cash session, etc.).
UNAVAILABLE_COOLDOWN_S = 6 * 3600.0
# Live setups: only those that can clear lab +EV@5min (n≥15, EV≥0.05).
# Lab 2026-09-19 (65 OT assets): engulfing@5min EV +0.054 n=242 — sole survivor.
# donchian/macd_power near-flat kept for auto-recover; trend_hunter/ema/macd_trend
# and OT ports with −EV stay lab-only (SETUP_IDS) until the next +EV tape.
HUNT_SETUP_IDS: tuple[str, ...] = (
    "engulfing",
    "donchian_break",
    "macd_power",
    # 2026-10-20: classic pro entries admitted to the hunt book; the per-class
    # lab gate decides whether each may actually trade on the current tape
    # (macd_trend@5min stocks +0.20R n=24; ema_pullback stocks +0.53R n=18).
    "ema_pullback",
    "macd_trend",
    "trend_hunter",
)
# Live may only take setup@tf rows the lab marked +EV with enough sample.
HUNT_REQUIRE_LAB_PLUS_EV = True
# The allowed rows are picked from the same trades they are scored on. On the
# hole-free tape (2026-11-23) they read +0.21R on those trades, +0.15R when the
# results were dealt at random, and −0.05R on the 139 trades that came after
# the ones they were picked from. Until a lab rebuild shows the rows holding on
# later trades (report["gate_check"]["passes"]), the hunter takes no entry.
HUNT_REQUIRE_GATE_CHECK = True
# 15 keeps thin but clear +EV rows live; best_positive still uses n≥20 for display.
HUNT_MIN_COMBO_N = 15
HUNT_MIN_EV_R = 0.05  # macd_power@5min EV≈0.0002 stays out; engulfing@5min in
# Per-class admission (setup@tf × asset class). Lab 2026-10-20: every combo is
# −EV on the all-class aggregate because FX (n=1769) bleeds −0.19R, while the
# same setups on stocks run +0.15R (n=424) and metals ≈ +0.3R on breakouts.
# A class row needs this many samples (the aggregate row keeps HUNT_MIN_COMBO_N).
HUNT_MIN_CLASS_N = 20
# Session-aware admission (setup@tf × asset class × UTC session). The same FX
# setups that lose −0.46R in London (n=440) run +0.11R (engulfing, n=141) and
# +0.07R (ema_pullback, n=99) in the 12–16 overlap, and donchian +0.22R in NY
# (n=21). A class row that fails may still be admitted for one session when
# that session row clears HUNT_MIN_SESSION_N and HUNT_MIN_EV_R.
HUNT_MIN_SESSION_N = 20
SESSIONS_UTC: tuple[tuple[str, int, int], ...] = (
    ("asia 00-07", 0, 7),
    ("london 07-12", 7, 12),
    ("overlap 12-16", 12, 16),
    ("ny 16-21", 16, 21),
    ("late 21-24", 21, 24),
)
# Book seats only sit on pairs whose tape is alive. A pair whose last 1m bar is
# older than this is closed (US stocks 15h stale at 11:00 UTC) or its feed is
# dead — it must not take a seat, or the book reads "empty" while XAUUSD is
# ranked below six closed stocks (2026-10-20 10:47 UTC).
HUNT_TAPE_MAX_AGE_S = 15 * 60.0
# FT-style cadence: full book infrequently, sit on near-ready seats often.
HUNT_BOOK_EVERY_S = 30.0
HUNT_SEAT_EVERY_S = 4.0
HUNT_SEAT_N = 6
# Watch seat (pre-trade FOCUS): park on the #1 ranked pair, pump its feed,
# re-score often, open if it qualifies, else rotate when the budget expires.
WATCH_RESCORE_EVERY_S = 2.0
WATCH_MIN_HOLD_S = 20.0  # don't thrash seats faster than this
WATCH_IDLE_BASE_S = 45.0  # wrong-regime / distant → leave soon
WATCH_NEAR_EXTRA_S = 75.0  # near-ready (≤2 trigger misses) gets more time
WATCH_MAX_HOLD_S = 150.0  # hard ceiling — always re-rank after this
WATCH_PROGRESS_GRACE_S = 25.0  # quality improved recently → extend a bit

# Lab walks every setup here. Live only takes HUNT_SETUP_IDS ∩ lab-+EV.
# OT Market ports (documented vs inspired) stay lab-only until +EV@5min.
SETUP_IDS: tuple[str, ...] = (
    "ema_pullback",
    "donchian_break",
    "macd_trend",
    "engulfing",
    "rsi_reclaim",
    # OT documented / third-party recipes
    "duet",  # Duet +1 / Trio: RSI + CCI + Williams %R
    "two_d",  # 2D: SMA 50/100/200 stack break
    "ichimoku_lines",  # Japanese Pearl/Classic: Tenkan/Kijun + cloud
    # OT-inspired (no public OT Market doc for the exact product name)
    "macd_power",  # Safari-like: MACD vs zero + Williams %R
    "trend_hunter",  # EMA + MACD flip + strict ADX
    "u_turn",  # RSI 30/70 reclaim in weak ADX (Relative Strength Law family)
)

# --- OT Market strategy defaults (retune if Market screenshots arrive) -----
OT_SMA_FAST = 50
OT_SMA_MID = 100
OT_SMA_SLOW = 200
OT_WILLR_PERIOD = 14
OT_CCI_PERIOD = 20
OT_ICHIMOKU_TENKAN = 9
OT_ICHIMOKU_KIJUN = 26
OT_ICHIMOKU_SENKOU_B = 52
# Counter-trend packs prefer chop; trend packs need strength.
OT_DUET_ADX_MAX = 25.0
OT_UTURN_ADX_MAX = 28.0
OT_TREND_HUNTER_ADX_MIN = 22.0
