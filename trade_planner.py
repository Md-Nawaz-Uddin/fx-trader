# AI-Generated Code - 2026-08-07 - Cursor
"""
Olymp Trade FIXED TIME (FT) scanner — forex & metals (demo practice).

Olymp Trade has no official public API for Fixed Time OTC quotes.
1) Shortlist/rank from Olymp 1m history (same OTC feed) across the watchlist.
2) WebSocket sync live ticks → FT pullback eval → optional DEMO taps.

Yahoo is only an emergency fallback if the OT token/history scan fails.

Education only — not financial advice.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# yfinance prints noisy "possibly delisted" on weekends / empty FX sessions
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich.text import Text

from ft_auto_log import LOG_PATH as AUTO_LOG_PATH
from ft_auto_log import auto_log, summarize_auto_log
from ft_goals import GOALS, compare_session, goals_banner
from ft_balance import get_profile, profile_banner
from ft_journal import JOURNAL
from ft_session_policy import (
    POLICY,
    PairRescan,
    is_near_ready,
    miss_breakdown,
    prefer_right_regime,
    proximity_key,
)
from ot_demo_trader import DemoAutoTrader, expiry_to_seconds
from ot_ws_feed import pair_aliases

console = Console()
ROOT = Path(__file__).resolve().parent
SETUP_REPLAY_PATH = ROOT / "ft_setup_replay.json"
# Live DEMO test mode: all three regime lanes can place. Replay OOS approvals
# still record which lanes later deserve a hard lock; they are not required now.
LIVE_SETUP_LANES: frozenset[str] = frozenset(
    {
        # Session 12424903175–12425185322: 10.3/hr but 46% WR.
        # Keep OT pace; drop Smart RSI (1W/4L). Both sides + HTF15.
        "ot_rsi_law",  # RSI(5) 30/70 · DOWN 7W/3L; +HTF15 6W/1L
        "ot_jp_trend",  # RSI14×50 · DOWN 3W/2L with HTF15
    }
)
# Dual focus: off by default after thrash (seats hopped ~every 60s → 0 taps/2h).
# Re-enable when starting a dual session; min seat hold below prevents that.
DUAL_FOCUS_DEFAULT = False
# After one seat hot-swaps, the peer waits this long before its own rescan so
# both never tear/rebuild focus at the same moment.
DUAL_PEER_SWAP_COOLDOWN_S = 20.0
# Opportunity-hunt must not eject a seat before this hold (hard stalls exempt).
# Prior dual run: ~80s dwell → 90+ swaps/2h and zero DEMO places.
DUAL_MIN_SEAT_HOLD_S = 240.0

# Live side gate. BOTH so DEMO collects UP and DOWN under the same setups.
#   DOWN — UP logged as shadow_up (no place)
#   UP   — DOWN logged as shadow_down (no place)
#   BOTH — both sides can place
LIVE_SIDE_MODE: str = "BOTH"  # DOWN | UP | BOTH
# 2026-09-14 session: 11 DOWN placed, 17 UP qualified but shadowed.
# Need real UP tickets in the lab, not paper shadows.


def approved_setup_ids() -> set[str]:
    """Setup lanes allowed to reach DEMO placement."""
    return set(LIVE_SETUP_LANES)


def setup_approval_snapshot() -> list[dict]:
    """Read chronological OOS approval status for banners / insights."""
    try:
        payload = json.loads(SETUP_REPLAY_PATH.read_text(encoding="utf-8"))
        return list(payload.get("approvals") or [])
    except (OSError, TypeError, json.JSONDecodeError):
        return []

# Set during WebSocket sync when user enables DEMO auto-trade
_DEMO_TRADER: DemoAutoTrader | None = None
_AUTO_OT_PAIR: str = ""
# Remember DEMO opt-in across pair rotations (amount / max / enabled)
_DEMO_PREFS: dict | None = None
# Token confirmed once at session start — silent reuse on sideways auto-rotate
_OT_TOKEN_CONFIRMED: str | None = None

# Fixed Time qualification thresholds (stricter after OTC false signals)
MIN_SCORE = 75
MIN_CONFLUENCE = 5
# 1m FT is noisier — test2 (USDCHF) showed weak 76-score UPs and fast flips losing
MIN_SCORE_1M = 85
MIN_CONFLUENCE_1M = 6
# Defaults — live gates come from POLICY.thresholds() (adaptive)
MIN_ADX_1M = 35.0
MIN_ABS_CHG_PCT_1M = 0.003  # NZDCHF test3: 0.001–0.003 was 0% WR
MAX_ABS_CHG_PCT_1M = 0.007
# Block opposite-direction re-signal for this many seconds after a qualified tap signal
FLIP_COOLDOWN_S = 180.0
# Auto-rotate to a new pair when sideways (user can disable at sync start)
AUTO_ROTATE_DEFAULT = True
# Hard stall guards — a flat/slow pair must never eat the session. A DOGE OTC
# pair once sat >16000s with no price move because rotation only ran after full
# warmup. These force a rescan even while still collecting.
MAX_NO_MOVE_S = 180.0  # price hasn't changed at all for this long → rotate
MAX_COLLECT_S = 240.0  # never reached warmup after this long → rotate
# Auto-scan keeps going until a shortlist hit reaches this bar
# (OT FT pullback scores are typically lower than old Yahoo stack — 50 is actionable)
HIGH_CONF_SCORE = 50
HIGH_CONF_CONFLUENCE = 2
AUTO_RESCAN_SECONDS = 30  # faster OT shortlist loop
DEFAULT_PAYOUT_PCT = 85.0  # common FT forex OTC payout
MIN_MARKET_PAYOUT_PCT = 85.0
# Crypto FT on OT often shows ~90% — used for BE math until live payout API
CRYPTO_PAYOUT_PCT = 90.0
CRYPTO_TICKERS = {
    "BTCUSD",
    "ETHUSD",
    "BNBUSD",
    "XRPUSD",
    "LTCUSD",
    "DOGEUSD",
    "SHIBUSD",
    "SOLUSD",
    "PEPEUSD",
}

_RUNTIME_PAYOUTS: dict[str, float] = {}
_RUNTIME_ASSET_CLASSES: dict[str, str] = {}
_RUNTIME_ALIASES: dict[str, list[str]] = {}
_MARKET_SOURCE = "known ≥85% fallback"

# Search universe: currency only. Crypto/metal/index resolve in the catalog but
# are excluded from auto search/rotate — flat OTC crypto (e.g. DOGE) stalled a
# session for hours with no price move. Widen this tuple to re-enable classes.
SEARCH_CLASSES: tuple[str, ...] = ("fx",)


def payout_for_asset(ticker: str, ot_name: str, default: float = DEFAULT_PAYOUT_PCT) -> float:
    """Account-specific FT payout, then known-safe fallback."""
    t = (ticker or "").upper()
    if t in _RUNTIME_PAYOUTS:
        return float(_RUNTIME_PAYOUTS[t])
    if t in KNOWN_PAYOUTS:
        return float(KNOWN_PAYOUTS[t])
    name = (ot_name or "").lower()
    if t in CRYPTO_TICKERS or any(
        x in name for x in ("bitcoin", "ethereum", "litecoin", "ripple", "doge", "shib", "bnb")
    ):
        return CRYPTO_PAYOUT_PCT
    return float(default)


def asset_class_for(ticker: str, ot_name: str = "") -> str:
    t = (ticker or "").upper()
    if t in _RUNTIME_ASSET_CLASSES:
        return _RUNTIME_ASSET_CLASSES[t]
    if t in CRYPTO_TICKERS:
        return "crypto"
    if t in {"XAUUSD", "XAGUSD"}:
        return "metal"
    if t.endswith("_X") or "index" in (ot_name or "").lower():
        return "index"
    return "fx"


MAX_STAKE_PCT = 1.0  # keep demo stakes tiny while learning

# Last qualified OT signal (for flip cooldown) — pair -> (action, unix_ts)
_LAST_OT_SIGNAL: dict[str, tuple[str, float]] = {}
# Deduplicate shadow candidates emitted on every WebSocket tick.
_LAST_SHADOW_MINUTE: dict[tuple[str, str], int] = {}
_PENDING_SHADOWS: dict[tuple[str, str, int], dict[str, float | str]] = {}

# Olymp Trade Fixed Time assets (forex / metals / crypto OTC + composites).
# name, ticker (WS id base), Yahoo symbol (unused for OTC path; "" = OT-only), OT search name
WATCHLIST: list[tuple[str, str, str, str]] = [
    # --- Majors / USD ---
    ("EUR/USD", "EURUSD", "EURUSD=X", "EUR/USD OTC"),
    ("GBP/USD", "GBPUSD", "GBPUSD=X", "GBP/USD OTC"),
    ("USD/JPY", "USDJPY", "USDJPY=X", "USD/JPY OTC"),
    ("USD/CHF", "USDCHF", "USDCHF=X", "USD/CHF OTC"),
    ("USD/CAD", "USDCAD", "USDCAD=X", "USD/CAD OTC"),
    ("AUD/USD", "AUDUSD", "AUDUSD=X", "AUD/USD OTC"),
    ("NZD/USD", "NZDUSD", "NZDUSD=X", "NZD/USD OTC"),
    # --- EUR crosses ---
    ("EUR/GBP", "EURGBP", "EURGBP=X", "EUR/GBP OTC"),
    ("EUR/JPY", "EURJPY", "EURJPY=X", "EUR/JPY OTC"),
    ("EUR/AUD", "EURAUD", "EURAUD=X", "EUR/AUD OTC"),
    ("EUR/CAD", "EURCAD", "EURCAD=X", "EUR/CAD OTC"),
    ("EUR/CHF", "EURCHF", "EURCHF=X", "EUR/CHF OTC"),
    ("EUR/NZD", "EURNZD", "EURNZD=X", "EUR/NZD OTC"),
    # --- GBP crosses ---
    ("GBP/JPY", "GBPJPY", "GBPJPY=X", "GBP/JPY OTC"),
    ("GBP/AUD", "GBPAUD", "GBPAUD=X", "GBP/AUD OTC"),
    ("GBP/CAD", "GBPCAD", "GBPCAD=X", "GBP/CAD OTC"),
    ("GBP/CHF", "GBPCHF", "GBPCHF=X", "GBP/CHF OTC"),
    ("GBP/NZD", "GBPNZD", "GBPNZD=X", "GBP/NZD OTC"),
    # --- AUD crosses ---
    ("AUD/CAD", "AUDCAD", "AUDCAD=X", "AUD/CAD OTC"),
    ("AUD/CHF", "AUDCHF", "AUDCHF=X", "AUD/CHF OTC"),
    ("AUD/JPY", "AUDJPY", "AUDJPY=X", "AUD/JPY OTC"),
    ("AUD/NZD", "AUDNZD", "AUDNZD=X", "AUD/NZD OTC"),
    # --- CAD / CHF / NZD crosses ---
    ("CAD/CHF", "CADCHF", "CADCHF=X", "CAD/CHF OTC"),
    ("CAD/JPY", "CADJPY", "CADJPY=X", "CAD/JPY OTC"),
    ("CHF/JPY", "CHFJPY", "CHFJPY=X", "CHF/JPY OTC"),
    ("NZD/CAD", "NZDCAD", "NZDCAD=X", "NZD/CAD OTC"),
    ("NZD/CHF", "NZDCHF", "NZDCHF=X", "NZD/CHF OTC"),
    ("NZD/JPY", "NZDJPY", "NZDJPY=X", "NZD/JPY OTC"),
    # --- Metals ---
    ("Gold", "XAUUSD", "GC=F", "Gold OTC"),
    ("Silver", "XAGUSD", "SI=F", "Silver OTC"),
    # --- Crypto OTC (WS id LTCUSD_OTC = search "Litecoin OTC" on OT) ---
    ("Bitcoin", "BTCUSD", "", "Bitcoin OTC"),
    ("Ethereum", "ETHUSD", "", "ETH OTC"),
    ("BNB", "BNBUSD", "", "BNB OTC"),
    ("Ripple", "XRPUSD", "", "Ripple OTC"),
    ("Litecoin", "LTCUSD", "", "Litecoin OTC"),
    ("Dogecoin", "DOGEUSD", "", "Dogecoin OTC"),
    ("Shiba Inu", "SHIBUSD", "", "SHIB OTC"),
    ("Solana", "SOLUSD", "", "Solana OTC"),
    ("Pepe", "PEPEUSD", "", "PEPE OTC"),
    # --- Olymp composite indices (OT-only) ---
    ("Asia Composite", "ASIA_X", "", "Asia Composite Index"),
    ("Compound Index", "CMDTY_X", "", "Compound Index"),
    ("Crypto Composite", "CRYPTO_X", "", "Crypto Composite Index"),
    ("Europe Composite", "EUROPE_X", "", "Europe Composite Index"),
    ("Stable Tick", "STABLE_X", "", "Stable Tick Index"),
    ("Football Champions", "FOOTBALL_X", "", "Football Champions Index"),
]

# Screenshot-verified floor for this account. This fallback is intentionally
# limited to assets shown at ≥85%; 80% assets are not listed.
KNOWN_PAYOUTS: dict[str, float] = {
    **{
        ticker: 85.0
        for _name, ticker, _pair, _ot_name in WATCHLIST
        if ticker not in CRYPTO_TICKERS
    },
    **{ticker: 90.0 for ticker in CRYPTO_TICKERS},
}


def active_watchlist(
    access_token: str | None = None,
    *,
    min_payout_pct: float = MIN_MARKET_PAYOUT_PCT,
    refresh: bool = False,
    allowed_classes: tuple[str, ...] | None = SEARCH_CLASSES,
    on_status=None,
) -> list[tuple[str, str, str, str]]:
    """
    Eligible Fixed Time assets for search/rotate.

    Live account payout data overrides the screenshot-verified fallback. A live
    item with unknown payout is never admitted; history validation happens in
    `scan_all_ot` before ranking or monitoring. `allowed_classes` restricts the
    search universe (defaults to currency only); pass None to include every
    class that clears the payout floor.
    """
    global _MARKET_SOURCE

    def _class_ok(ticker: str, ot_name: str, live_class: str | None = None) -> bool:
        if allowed_classes is None:
            return True
        cls = live_class or asset_class_for(ticker, ot_name)
        return cls in allowed_classes

    fallback = {
        w[1].upper(): w
        for w in WATCHLIST
        if KNOWN_PAYOUTS.get(w[1].upper(), 0.0) >= min_payout_pct
        and _class_ok(w[1], w[3])
    }
    if access_token:
        try:
            from ot_ws_feed import fetch_ft_market_catalog

            live = fetch_ft_market_catalog(
                access_token,
                min_payout_pct=min_payout_pct,
                force=refresh,
                on_status=on_status,
            )
        except Exception:  # noqa: BLE001
            live = []
        if live:
            _MARKET_SOURCE = "live OT account catalog"
            market: dict[str, tuple[str, str, str, str]] = {}
            for asset in live:
                ticker = asset.ticker.upper()
                _RUNTIME_PAYOUTS[ticker] = asset.payout_pct
                _RUNTIME_ASSET_CLASSES[ticker] = asset.asset_class
                _RUNTIME_ALIASES[ticker] = list(asset.aliases)
                if not _class_ok(ticker, asset.ot_name, asset.asset_class):
                    continue
                current = fallback.get(ticker)
                yahoo = current[2] if current else ""
                market[ticker] = (
                    asset.title,
                    ticker,
                    yahoo,
                    asset.ot_name,
                )
            return list(market.values())
        else:
            _MARKET_SOURCE = "known ≥85% fallback (live payout unavailable)"
    return list(fallback.values())


def aliases_for_asset(ticker: str, ot_name: str) -> list[str]:
    """Catalog aliases first, generated aliases as safe fallback."""
    from ot_ws_feed import pair_aliases

    return list(
        dict.fromkeys(
            [
                *_RUNTIME_ALIASES.get((ticker or "").upper(), []),
                *pair_aliases(ticker, ot_name),
            ]
        )
    )


# Yahoo / yfinance interval names
YF_INTERVAL = {
    "1m": "1m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "60m": "60m",
    "1h": "60m",
    "4h": "60m",
}

# Chart TF → suggested FT expiries (quick testing prefers shorter)
EXPIRY_MAP = {
    "1m": ("1m", "1–2m"),
    "5m": ("5m", "3–5m"),
    "15m": ("5m", "5–15m"),
    "30m": ("15m", "10–15m"),
    "60m": ("15m", "15–30m"),
    "1h": ("15m", "15–30m"),
}

HTF_MAP = {"1m": "5m", "5m": "15m", "15m": "1h", "30m": "1h", "60m": "4h", "1h": "4h"}


@dataclass
class Opportunity:
    name: str
    ticker: str
    pair: str
    ot_name: str  # what to search on Olymp Trade Fixed Time
    action: str  # UP / DOWN / WAIT
    score: int
    price: float
    live_price: float
    candle_open: float
    candle_high: float
    candle_low: float
    change_pct: float  # vs previous candle close
    updated_at: str
    expiry: str
    expiry_range: str
    payout_pct: float
    breakeven_wr: float  # win rate needed to break even at this payout
    stake_pct: float
    move_needed_pct: float  # soft invalidation / expected move context
    reason: str
    confidence: str
    sparkline: str
    trend: str
    confluence: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    hard_blocks: list[str] = field(default_factory=list)
    qualifies: bool = False
    confirm_checklist: list[str] = field(default_factory=list)
    price_source: str = "Yahoo Finance"  # or "Olymp Trade OTC (synced)"
    ot_ticks: int = 0
    ot_candles: int = 0
    ot_bars_30s: int = 0
    live_price_text: str = ""  # exact digits from Olymp tab title when available
    adx: float = 0.0
    warming_30s: bool = False  # stay on pair while 30s entry warms
    asset_class: str = "fx"
    regime: str = ""
    setup_id: str = ""
    quality: float = 0.0
    block_tags: list[str] = field(default_factory=list)
    indicators: dict[str, float | str | bool] = field(default_factory=dict)


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def macd(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    fast = ema(series, 12)
    slow = ema(series, 26)
    line = fast - slow
    signal = ema(line, 9)
    return line, signal, line - signal


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat(
        [high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    atr_v = tr.rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr_v.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr_v.replace(0, np.nan)
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    return dx.rolling(period).mean()


def bollinger(series: pd.Series, period: int = 20, n_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    return mid - n_std * std, mid, mid + n_std * std


def make_sparkline(closes: list[float], width: int = 22) -> str:
    if len(closes) < 2:
        return "·" * width
    sample = closes[-width:] if len(closes) >= width else closes
    lo, hi = min(sample), max(sample)
    chars = "▁▂▃▄▅▆▇█"
    if hi <= lo:
        return chars[3] * len(sample)
    return "".join(chars[int((v - lo) / (hi - lo) * (len(chars) - 1))] for v in sample)


def format_price(x: float, raw: str | None = None) -> str:
    """Format like Olymp Trade when possible (keep exact digits from tab title)."""
    if raw:
        # Use Olymp's own digit string, e.g. "1.35818"
        cleaned = raw.strip().replace(",", "")
        if re.fullmatch(r"-?\d+\.\d+", cleaned):
            return cleaned
    ax = abs(x)
    if ax >= 200:
        return f"{x:,.2f}"  # gold / large quotes
    if ax >= 30:
        return f"{x:.3f}"  # JPY-style
    # Major FX OTC on Olymp usually shows 5 decimals (e.g. 1.35818)
    return f"{x:.5f}"


def live_price_display(o: "Opportunity") -> str:
    """Show live price with Olymp's exact digits when we have them."""
    return format_price(o.live_price, raw=o.live_price_text or None)


def _dual_lane_status_block(
    key: str,
    opp: Opportunity,
    builder: "OtCandleBuilder",
    *,
    live: Opportunity | None,
    bars_now: int,
    min_candles: int,
    budget: float | None = None,
    budget_why: str = "",
    prev_live: float | None = None,
) -> str:
    """
    Dual-focus lane card with OT-matchable price digits + candle context.

    Compare the Live OT line to the Fixed Time chart quote for the same asset.
    """
    feed = (aliases_for_asset(opp.ticker, opp.ot_name) or [opp.ticker])[0]
    raw_px = builder.display_price()
    tick_n = builder.tick_count
    hist_n = builder.hist_1m_count
    age_s = 0.0
    if builder.ticks:
        age_s = max(0.0, time.time() - float(builder.ticks[-1][0]))

    if live is None:
        return (
            f"[bold]{key}[/] [cyan]{opp.ot_name}[/] · collecting\n"
            f"  Search OT   [bold]{opp.ot_name}[/]\n"
            f"  Feed id     [dim]{feed}[/]\n"
            f"  Live OT     [bold]{raw_px}[/]  "
            f"[dim](must match OT screen)[/]\n"
            f"  Feed        ticks={tick_n} · 1m hist={hist_n} · "
            f"bars={bars_now}/{min_candles} · age={age_s:.1f}s"
        )

    chg = float(live.change_pct or 0.0)
    arrow = "▲" if chg >= 0 else "▼"
    chg_style = "green" if chg >= 0 else "red"
    tick = ""
    if prev_live is not None and prev_live > 0 and live.live_price:
        tick = f"  Δ {live.live_price - prev_live:+.6g}"
    act = live.action or "WAIT"
    act_style = (
        "green" if act == "UP" else "red" if act == "DOWN" else "yellow"
    )
    missing = live.block_tags or live.hard_blocks or []
    miss_preview = ", ".join(str(m) for m in missing[:4]) if missing else "none"
    if len(missing) > 4:
        miss_preview += f" +{len(missing) - 4}"
    hold = ""
    if budget is not None:
        hold = f"\n  Hunter      hold≤{budget:.0f}s ({budget_why or 'base'})"
    spark = f"\n  Spark       {live.sparkline}" if live.sparkline else ""
    return (
        f"[bold]{key}[/] [cyan]{opp.ot_name}[/] · "
        f"[{act_style}]{act}[/] · setup={live.setup_id or '—'} · "
        f"q={live.quality:.2f}\n"
        f"  Search OT   [bold]{opp.ot_name}[/]\n"
        f"  Feed id     [dim]{feed}[/] · payout {live.payout_pct:.0f}% · "
        f"class {live.asset_class or asset_class_for(opp.ticker, opp.ot_name)}\n"
        f"  Live OT     [bold {chg_style}]{live_price_display(live)}[/]  "
        f"[{chg_style}]{arrow} {chg:+.4f}%[/]{tick}\n"
        f"  [dim]          ← compare this number to OT Fixed Time quote[/]\n"
        f"  Candle      O {format_price(live.candle_open)} · "
        f"H {format_price(live.candle_high)} · "
        f"L {format_price(live.candle_low)} · "
        f"C {format_price(live.price)}\n"
        f"  Context     ADX {live.adx:.0f} · trend {live.trend or '—'} · "
        f"regime {live.regime or '—'} · bars {live.ot_candles} · "
        f"ticks {live.ot_ticks} · age {age_s:.1f}s\n"
        f"  Updated     {live.updated_at} · src {live.price_source}"
        f"{spark}\n"
        f"  Missing     {miss_preview}"
        f"{hold}"
    )


def breakeven_winrate(payout_pct: float) -> float:
    """At payout p (e.g. 90), need WR > 1/(1+p/100) to have edge."""
    p = payout_pct / 100.0
    return 100.0 / (1.0 + p)


def fetch_yahoo_ticker(symbol: str) -> float:
    """Latest Yahoo quote for forex/metal shortlist."""
    t = yf.Ticker(symbol)
    # fast_info / history fallback
    try:
        price = float(t.fast_info.last_price)
        if price and price > 0:
            return price
    except Exception:  # noqa: BLE001
        pass
    df = t.history(period="1d", interval="1m")
    if df is None or df.empty:
        raise RuntimeError(f"No Yahoo quote for {symbol}")
    return float(df["Close"].iloc[-1])


class OtCandleBuilder:
    """Build OHLCV candles from Olymp Trade prices the user pastes."""

    def __init__(self, seconds: int = 30) -> None:
        self.seconds = max(10, seconds)
        self.ticks: list[tuple[float, float]] = []  # (unix_ts, price)
        self._rows: list[dict] = []
        self.last_raw: str | None = None  # exact digit text from OT title
        # OT e:10 size=60 history — closed 1m bars for FT warmup
        self._hist_1m: dict[int, dict] = {}
        self.seeded_from_ot: bool = False

    def seed_1m_history(self, candles: list[dict]) -> int:
        """
        Inject closed OT 1m OHLC history. Skips the forming minute (live ticks own it).
        Returns number of bars stored after merge.
        """
        if not candles:
            return len(self._hist_1m)
        now_bucket = int(time.time() // 60) * 60
        for c in candles:
            try:
                ts = int(c.get("ts") or 0)
                o = float(c["Open"])
                h = float(c["High"])
                lo = float(c["Low"])
                cl = float(c["Close"])
            except (KeyError, TypeError, ValueError):
                continue
            if ts <= 0 or cl <= 0:
                continue
            ts = int(ts // 60) * 60
            if ts >= now_bucket:
                continue
            vol = float(c.get("Volume") or 1.0)
            self._hist_1m[ts] = {
                "ts": ts,
                "Open": o,
                "High": max(h, o, cl),
                "Low": min(lo, o, cl),
                "Close": cl,
                "Volume": vol,
            }
        # Retain the deep live seed (~LIVE_HISTORY_PAGES hours of 1m bars).
        try:
            from ot_ws_feed import HIST_BAR_S, HIST_LOOKBACK_BARS, LIVE_HISTORY_PAGES

            keep_s = max(1, LIVE_HISTORY_PAGES) * max(1, HIST_LOOKBACK_BARS) * max(
                60, HIST_BAR_S
            )
        except Exception:  # noqa: BLE001
            keep_s = 3 * 3600
        cutoff = now_bucket - keep_s
        self._hist_1m = {k: v for k, v in self._hist_1m.items() if k >= cutoff}
        if self._hist_1m:
            self.seeded_from_ot = True
        return len(self._hist_1m)

    @property
    def hist_1m_count(self) -> int:
        return len(self._hist_1m)

    def add(self, price: float, ts: float | None = None, raw: str | None = None) -> None:
        ts = ts if ts is not None else time.time()
        self.ticks.append((ts, price))
        if raw:
            self.last_raw = raw.strip()
        # keep ~3 hours of ticks max
        cutoff = ts - 3 * 3600
        self.ticks = [(t, p) for t, p in self.ticks if t >= cutoff]
        self._rebuild()

    def display_price(self) -> str:
        px = self.last_price()
        if px is None:
            return "—"
        return format_price(px, raw=self.last_raw)

    def _rebuild(self) -> None:
        if not self.ticks:
            self._rows = []
            return
        buckets: dict[int, list[float]] = {}
        for t, p in self.ticks:
            key = int(t // self.seconds) * self.seconds
            buckets.setdefault(key, []).append(p)
        rows = []
        for key in sorted(buckets):
            prices = buckets[key]
            rows.append(
                {
                    "ts": key,
                    "Open": prices[0],
                    "High": max(prices),
                    "Low": min(prices),
                    "Close": prices[-1],
                    "Volume": float(len(prices)),
                }
            )
        self._rows = rows

    @property
    def tick_count(self) -> int:
        return len(self.ticks)

    @property
    def candle_count(self) -> int:
        return len(self._rows)

    def to_dataframe(self) -> pd.DataFrame:
        if not self._rows:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        df = pd.DataFrame(self._rows)
        df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
        df = df.drop(columns=["ts"])
        df.index.name = "Datetime"
        return df

    def last_price(self) -> float | None:
        return self.ticks[-1][1] if self.ticks else None

    def to_ohlcv(self, bar_seconds: int = 60) -> pd.DataFrame:
        """Build OHLC from ticks; for 1m, merge OT history seed under live tick bars."""
        bar_seconds = max(10, int(bar_seconds))
        merged: dict[int, dict] = {}
        # Seed closed OT 1m history first (FT warmup)
        if bar_seconds == 60 and self._hist_1m:
            for ts, row in self._hist_1m.items():
                merged[int(ts)] = dict(row)
        if self.ticks:
            buckets: dict[int, list[float]] = {}
            for t, p in self.ticks:
                key = int(t // bar_seconds) * bar_seconds
                buckets.setdefault(key, []).append(p)
            for key in sorted(buckets):
                prices = buckets[key]
                # Live ticks win on overlap (current / recent minutes)
                merged[key] = {
                    "ts": key,
                    "Open": prices[0],
                    "High": max(prices),
                    "Low": min(prices),
                    "Close": prices[-1],
                    "Volume": float(len(prices)),
                }
        if not merged:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        rows = [merged[k] for k in sorted(merged)]
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
        df = df.drop(columns=["ts"])
        df.index.name = "Datetime"
        return df

    def recent_range_pct(self, n: int = 30) -> float | None:
        """(high-low)/mid % over recent bars — prefer true 1m when seeded."""
        df = self.to_ohlcv(60)
        if len(df) >= max(8, n // 2):
            tail = df.tail(n)
            hi = float(tail["High"].max())
            lo = float(tail["Low"].min())
            mid = (hi + lo) / 2.0
            if mid <= 0:
                return None
            return (hi - lo) / mid * 100.0
        if len(self._rows) < max(8, n // 2):
            return None
        rows = self._rows[-n:]
        hi = max(r["High"] for r in rows)
        lo = min(r["Low"] for r in rows)
        mid = (hi + lo) / 2.0
        if mid <= 0:
            return None
        return (hi - lo) / mid * 100.0


def fetch_shortlist_candles(symbol: str, interval: str = "5m", lookback: str = "5d") -> pd.DataFrame:
    """Yahoo Finance candles for FT forex/metal shortlist (not OT OTC prices)."""
    y_interval = YF_INTERVAL.get(interval, "5m")
    # Weekend / Yahoo glitches: retry periods + coarser intervals
    attempts: list[tuple[str, str]] = [
        ("5d" if y_interval == "1m" else ("7d" if y_interval in {"5m", "15m"} else lookback), y_interval),
        ("1mo", y_interval),
        ("5d", "5m" if y_interval == "1m" else y_interval),
        ("1mo", "1h"),
        ("3mo", "1d"),
    ]
    ticker = yf.Ticker(symbol)
    df = None
    used = ""
    for period, iv in attempts:
        try:
            hist = ticker.history(period=period, interval=iv, auto_adjust=True)
        except Exception:  # noqa: BLE001
            continue
        if hist is not None and not hist.empty:
            df = hist
            used = f"{period}/{iv}"
            break
        time.sleep(0.15)
    if df is None or df.empty:
        raise RuntimeError(
            f"No Yahoo candles for {symbol} (tried {y_interval}). "
            "Weekend FX close or Yahoo blip — use OT-only pick."
        )
    df = df.rename(columns=str.title)
    needed = {"Open", "High", "Low", "Close"}
    if not needed.issubset(set(df.columns)):
        raise RuntimeError(f"Unexpected Yahoo columns for {symbol}: {list(df.columns)}")
    if "Volume" not in df.columns:
        df["Volume"] = 0.0
    if len(df) > 180:
        df = df.iloc[-180:]
    _ = used
    return df[["Open", "High", "Low", "Close", "Volume"]]


def make_ot_practice_stub(
    name: str,
    ticker: str,
    pair: str,
    ot_name: str,
    payout_pct: float,
) -> Opportunity:
    """Stub so we can open OT WebSocket when Yahoo shortlist has no data."""
    now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    be = breakeven_winrate(payout_pct)
    return Opportunity(
        name=name,
        ticker=ticker,
        pair=pair,
        ot_name=ot_name,
        action="WAIT",
        score=0,
        price=0.0,
        live_price=0.0,
        candle_open=0.0,
        candle_high=0.0,
        candle_low=0.0,
        change_pct=0.0,
        updated_at=now,
        expiry="—",
        expiry_range="OT-only practice — signals come after WebSocket candles",
        payout_pct=payout_pct,
        breakeven_wr=be,
        stake_pct=0.0,
        move_needed_pct=0.0,
        reason="Yahoo shortlist unavailable — practice on OT feed",
        confidence="n/a",
        sparkline="—",
        trend="flat",
        price_source="OT practice (no Yahoo)",
        live_price_text="",
        asset_class=asset_class_for(ticker, ot_name),
    )


def pick_watchlist_pair(payout_pct: float) -> Opportunity | None:
    """Manual pick from the eligible ≥85% market when auto rank has no data."""
    wl = active_watchlist(min_payout_pct=MIN_MARKET_PAYOUT_PCT)
    console.print(
        Panel(
            "[yellow]Yahoo has no usable FX candles right now[/] "
            "(common on [bold]weekends[/] or Yahoo glitches).\n"
            "That does [bold]not[/] mean OT OTC is closed — you can still practice on OT prices.\n\n"
            "Pick a Fixed Time OTC pair:",
            border_style="yellow",
            title="OT-only practice mode",
        )
    )
    for i, (name, ticker, pair, ot_name) in enumerate(wl, 1):
        pay = payout_for_asset(ticker, ot_name, payout_pct)
        console.print(f"  [bold]{i:2d}[/]  {ot_name} [dim]{pay:.0f}%[/]")
    raw = input("\nPair number (or Enter to cancel): ").strip()
    if not raw.isdigit():
        return None
    idx = int(raw)
    if not 1 <= idx <= len(wl):
        return None
    name, ticker, pair, ot_name = wl[idx - 1]
    return make_ot_practice_stub(
        name,
        ticker,
        pair,
        ot_name,
        payout_for_asset(ticker, ot_name, payout_pct),
    )


def htf_bias(pair: str, interval: str) -> str:
    htf = HTF_MAP.get(interval)
    if not htf:
        return "flat"
    try:
        df = fetch_shortlist_candles(pair, interval=htf)
    except Exception:  # noqa: BLE001
        return "flat"
    e20 = float(ema(df["Close"], 20).iloc[-1])
    e50 = float(ema(df["Close"], 50).iloc[-1])
    price = float(df["Close"].iloc[-1])
    if e20 > e50 and price > e50:
        return "up"
    if e20 < e50 and price < e50:
        return "down"
    return "flat"


def swing_levels(df: pd.DataFrame, lookback: int = 20) -> tuple[float, float]:
    window = df.iloc[-lookback - 1 : -1]
    return float(window["Low"].min()), float(window["High"].max())


def candle_signals(last: pd.Series, prev: pd.Series) -> tuple[bool, bool, str]:
    o, h, l, c = float(last["Open"]), float(last["High"]), float(last["Low"]), float(last["Close"])
    po, pc = float(prev["Open"]), float(prev["Close"])
    body = abs(c - o)
    rng = max(h - l, 1e-12)
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l
    bull_engulf = c > o and pc < po and c >= po and o <= pc
    bear_engulf = c < o and pc > po and c <= po and o >= pc
    hammer = lower_wick >= 2 * body and upper_wick <= body and c >= o
    shoot = upper_wick >= 2 * body and lower_wick <= body and c <= o
    strong_green = c > o and body / rng >= 0.55
    strong_red = c < o and body / rng >= 0.55
    if bull_engulf:
        return True, False, "bullish engulfing"
    if hammer:
        return True, False, "hammer"
    if strong_green:
        return True, False, "strong green candle"
    if bear_engulf:
        return False, True, "bearish engulfing"
    if shoot:
        return False, True, "shooting star"
    if strong_red:
        return False, True, "strong red candle"
    return c > o, c < o, "weak candle"


def pick_expiry(interval: str, score: int, adx_v: float) -> tuple[str, str]:
    primary, rng = EXPIRY_MAP.get(interval, ("5m", "3–5m"))
    # Strong trend → can use primary; weaker → shorter FT for quick tests
    if score >= 85 and adx_v >= 25:
        return primary, rng
    if interval in {"15m", "30m", "60m", "1h"}:
        return "5m", "3–5m (faster Fixed Time test)"
    return primary, rng


def _analyze_ft_1m(
    name: str,
    ticker: str,
    pair: str,
    ot_name: str,
    df: pd.DataFrame,
    payout_pct: float,
    *,
    price_source: str,
    live_override: float | None,
    live_price_text: str,
    ot_ticks: int,
    ot_candles: int,
    df_30s: pd.DataFrame | None = None,
) -> Opportunity:
    """Olymp/Yahoo → Fixed Time 1m pullback model (see ft_eval.py)."""
    from ft_eval import evaluate_ft_setups, resample_ohlcv

    data = df.copy()
    # OT builder often feeds 10s micro-bars — always normalize to 1m for FT
    if price_source.startswith("Olymp") or (
        isinstance(data.index, pd.DatetimeIndex) and len(data) >= 2
    ):
        span_s = 0.0
        if isinstance(data.index, pd.DatetimeIndex) and len(data) >= 2:
            span_s = (data.index[-1] - data.index[0]).total_seconds()
        # If denser than ~45s/bar average, resample to 1m
        if len(data) >= 3 and span_s > 0 and (span_s / max(len(data) - 1, 1)) < 45:
            data = resample_ohlcv(data, "1min")

    entry_30s = df_30s
    if entry_30s is None and isinstance(df.index, pd.DatetimeIndex) and len(df) >= 3:
        span_s = (df.index[-1] - df.index[0]).total_seconds()
        if span_s > 0 and (span_s / max(len(df) - 1, 1)) < 25:
            entry_30s = resample_ohlcv(df, "30s")

    live_px = float(live_override) if live_override is not None else (
        float(data["Close"].iloc[-1]) if len(data) else 0.0
    )
    # History shortlist has 1m only — rank structure; live WS still needs 30s to tap
    is_shortlist = "history" in (price_source or "").lower()
    enabled = None if is_shortlist else approved_setup_ids()
    ft = evaluate_ft_setups(
        data,
        shortlist_rank=is_shortlist,
        enabled_setups=enabled,
    )

    last = data.iloc[-1] if len(data) else None
    price = float(last["Close"]) if last is not None else live_px
    spark = make_sparkline(
        [float(x) for x in data["Close"].tolist()] if len(data) else [live_px]
    )
    be_wr = breakeven_winrate(payout_pct)
    updated_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    atr_guess = abs(price) * 0.0004
    if last is not None and len(data) >= 20:
        try:
            atr_guess = float(atr(data, 14).iloc[-1]) or atr_guess
        except Exception:  # noqa: BLE001
            pass

    qualifies = bool(ft.qualifies) and price_source.startswith("Olymp")
    action = ft.action if qualifies else "WAIT"
    hard = list(ft.hard_blocks)
    reason = ft.reason
    if not price_source.startswith("Olymp"):
        qualifies = False
        action = "WAIT"
        hard = ["Yahoo≠OTC — run OT WebSocket sync before FT tap"]
        reason = "FT shortlist only — sync OT 1m feed to trade"

    # Same-dir / flip cooldowns applied in _analyze_ot_builder after this returns
    stake = min(MAX_STAKE_PCT, 1.0) if qualifies and ft.confidence == "high" else (
        min(MAX_STAKE_PCT, 0.5) if qualifies else 0.0
    )

    return Opportunity(
        name=name,
        ticker=ticker,
        pair=pair,
        ot_name=ot_name,
        action=action if qualifies else "WAIT",
        score=int(ft.score),
        price=price,
        live_price=live_px,
        candle_open=float(last["Open"]) if last is not None else live_px,
        candle_high=float(last["High"]) if last is not None else live_px,
        candle_low=float(last["Low"]) if last is not None else live_px,
        change_pct=ft.change_pct,
        updated_at=updated_at,
        expiry="1m" if qualifies else "—",
        expiry_range="set expiry ≈ 1m (soft-score FT)"
        if qualifies
        else "no Fixed Time trade — soft-score / hard veto",
        payout_pct=payout_pct,
        breakeven_wr=be_wr,
        stake_pct=stake,
        move_needed_pct=(atr_guess / price * 100) if price else 0.0,
        reason=reason,
        confidence=ft.confidence if qualifies else "low",
        sparkline=spark,
        trend=ft.trend,
        asset_class=asset_class_for(ticker, ot_name),
        confluence=list(ft.confluence),
        rejected=list(ft.rejected),
        hard_blocks=hard[:6],
        qualifies=qualifies,
        confirm_checklist=[
            f"FT setup {ft.setup_id or 'none'} · {ft.regime or '—'} · "
            f"quality {ft.quality:.2f} · 1m={ft.bars_1m}",
            f"Search Fixed Time for exactly: {ot_name}",
            f"Pace: {POLICY.pace_note()}",
        ],
        price_source=price_source,
        ot_ticks=ot_ticks,
        ot_candles=ot_candles if ot_candles else ft.bars_1m,
        ot_bars_30s=int(ft.bars_30s),
        live_price_text=live_price_text or format_price(live_px),
        adx=float(ft.adx),
        warming_30s=bool(ft.warming_30s),
        regime=ft.regime,
        setup_id=ft.setup_id,
        quality=ft.quality,
        block_tags=list(ft.block_tags),
        indicators=dict(ft.indicators),
    )


def analyze(
    name: str,
    ticker: str,
    pair: str,
    ot_name: str,
    df: pd.DataFrame,
    interval: str,
    payout_pct: float,
    price_source: str = "Yahoo Finance",
    live_override: float | None = None,
    live_price_text: str = "",
    ot_ticks: int = 0,
    ot_candles: int = 0,
    df_30s: pd.DataFrame | None = None,
) -> Opportunity:
    # Fixed Time 1m → dedicated FT pullback evaluator on true 1m bars
    if interval == "1m":
        return _analyze_ft_1m(
            name,
            ticker,
            pair,
            ot_name,
            df,
            payout_pct,
            price_source=price_source,
            live_override=live_override,
            live_price_text=live_price_text,
            ot_ticks=ot_ticks,
            ot_candles=ot_candles,
            df_30s=df_30s,
        )

    data = df.copy()
    data["ema9"] = ema(data["Close"], 9)
    data["ema20"] = ema(data["Close"], 20)
    data["ema50"] = ema(data["Close"], 50)
    data["atr"] = atr(data, 14)
    data["rsi"] = rsi(data["Close"], 14)
    data["macd"], data["macd_sig"], data["macd_hist"] = macd(data["Close"])
    data["adx"] = adx(data, 14)
    data["bb_lo"], data["bb_mid"], data["bb_hi"] = bollinger(data["Close"])
    data["vol_ma"] = data["Volume"].rolling(20).mean()

    last = data.iloc[-1]
    prev = data.iloc[-2]
    price = float(last["Close"])
    e9, e20, e50 = float(last["ema9"]), float(last["ema20"]), float(last["ema50"])
    volatility = float(last["atr"]) if not np.isnan(last["atr"]) else abs(price) * 0.002
    rsi_v = float(last["rsi"]) if not np.isnan(last["rsi"]) else 50.0
    adx_v = float(last["adx"]) if not np.isnan(last["adx"]) else 0.0
    macd_hist = float(last["macd_hist"]) if not np.isnan(last["macd_hist"]) else 0.0
    macd_prev = float(prev["macd_hist"]) if not np.isnan(prev["macd_hist"]) else 0.0
    vol = float(last["Volume"])
    vol_ma = float(last["vol_ma"]) if not np.isnan(last["vol_ma"]) else vol
    bb_lo, bb_hi = float(last["bb_lo"]), float(last["bb_hi"])

    swing_low, swing_high = swing_levels(data, max(10, min(20, len(data) - 2)))
    bull_pat, bear_pat, candle_label = candle_signals(last, prev)
    # Never use spot Yahoo HTF alone for OT OTC decisions after sync starts
    if price_source.startswith("Olymp"):
        if len(data) >= 60 and not np.isnan(e20) and not np.isnan(e50):
            htf = "up" if e20 > e50 and price > e50 else "down" if e20 < e50 and price < e50 else "flat"
        else:
            htf = "flat"
    else:
        htf = htf_bias(pair, interval)
    spark = make_sparkline([float(x) for x in data["Close"].tolist()])

    ema_bull = e9 > e20 > e50 and price > e20
    ema_bear = e9 < e20 < e50 and price < e20
    trend = "up" if ema_bull else "down" if ema_bear else "sideways"

    near_ema20 = abs(price - e20) <= volatility * 1.15
    pullback_long = ema_bull and near_ema20
    bounce_short = ema_bear and near_ema20

    checks_long: list[str] = []
    checks_short: list[str] = []
    rejects: list[str] = []

    if ema_bull:
        checks_long.append("EMA stack bullish (9>20>50)")
    if ema_bear:
        checks_short.append("EMA stack bearish (9<20<50)")

    if adx_v >= 20:
        if ema_bull:
            checks_long.append(f"ADX trend strength {adx_v:.0f}")
        elif ema_bear:
            checks_short.append(f"ADX trend strength {adx_v:.0f}")
        else:
            rejects.append(f"ADX {adx_v:.0f} but no EMA stack")
    else:
        rejects.append(f"ADX weak {adx_v:.0f} (choppy for FT)")

    if htf == "up":
        checks_long.append("Higher-TF bias UP")
    elif htf == "down":
        checks_short.append("Higher-TF bias DOWN")
    else:
        rejects.append("Higher-TF flat")

    if macd_hist > 0 and macd_hist >= macd_prev:
        checks_long.append("MACD momentum up")
    if macd_hist < 0 and macd_hist <= macd_prev:
        checks_short.append("MACD momentum down")

    if 40 <= rsi_v <= 60:
        if ema_bull:
            checks_long.append(f"RSI OK for FT long ({rsi_v:.0f})")
        if ema_bear:
            checks_short.append(f"RSI OK for FT short ({rsi_v:.0f})")
    elif 30 <= rsi_v < 40 and ema_bull:
        checks_long.append(f"RSI reset in uptrend ({rsi_v:.0f})")
    elif 60 < rsi_v <= 70 and ema_bear:
        checks_short.append(f"RSI reset in downtrend ({rsi_v:.0f})")
    elif rsi_v > 72:
        rejects.append(f"RSI overbought ({rsi_v:.0f}) — bad FT chase")
    elif rsi_v < 28:
        rejects.append(f"RSI oversold ({rsi_v:.0f}) — bad FT chase")

    if vol >= vol_ma * 1.05:
        if ema_bull:
            checks_long.append("Volume supports move")
        if ema_bear:
            checks_short.append("Volume supports move")
    else:
        rejects.append("Volume soft")

    if pullback_long:
        checks_long.append("Pullback into EMA20 (FT entry zone)")
    if bounce_short:
        checks_short.append("Bounce into EMA20 (FT entry zone)")

    if bull_pat and ema_bull:
        checks_long.append(f"Candle: {candle_label}")
    if bear_pat and ema_bear:
        checks_short.append(f"Candle: {candle_label}")

    hard_blocks: list[str] = []

    if price <= bb_lo and ema_bear:
        msg = "Late short near lower band — skip FT"
        rejects.append(msg)
        hard_blocks.append(msg)
    if price >= bb_hi and ema_bull:
        msg = "Late long near upper band — skip FT"
        rejects.append(msg)
        hard_blocks.append(msg)

    # FT prefers continuation — block doji / indecision (this MUST veto the trade)
    body = abs(float(last["Close"]) - float(last["Open"]))
    rng = max(float(last["High"]) - float(last["Low"]), 1e-12)
    if body / rng < 0.30:
        msg = "Doji / indecision candle — skip FT"
        rejects.append(msg)
        hard_blocks.append(msg)

    # Need a real directional candle for FT (not just EMA bias)
    strong_dir_long = bull_pat and candle_label in {
        "bullish engulfing",
        "hammer",
        "strong green candle",
    }
    strong_dir_short = bear_pat and candle_label in {
        "bearish engulfing",
        "shooting star",
        "strong red candle",
    }
    if ema_bull and not strong_dir_long:
        hard_blocks.append("No directional candle for UP — skip FT")
    if ema_bear and not strong_dir_short:
        hard_blocks.append("No directional candle for DOWN — skip FT")

    # Avoid shorting a bounce / longing a dump into expiry (your LTC loss pattern)
    prev_close = float(prev["Close"])
    if ema_bear and price > prev_close and (price - prev_close) / prev_close > 0.0008:
        msg = "Bounce against DOWN — skip FT (wait for red rejection)"
        rejects.append(msg)
        hard_blocks.append(msg)
    if ema_bull and price < prev_close and (prev_close - price) / prev_close > 0.0008:
        msg = "Dip against UP — skip FT (wait for green reclaim)"
        rejects.append(msg)
        hard_blocks.append(msg)

    score_long = min(100, 14 * len(checks_long) + (10 if adx_v >= 25 else 0) + (6 if htf == "up" else 0))
    score_short = min(100, 14 * len(checks_short) + (10 if adx_v >= 25 else 0) + (6 if htf == "down" else 0))

    prefer_long = score_long >= score_short and ema_bull and strong_dir_long
    prefer_short = score_short > score_long and ema_bear and strong_dir_short

    action = "WAIT"
    confluence: list[str] = []
    score = max(score_long, score_short, 5)
    confidence = "low"
    reason = "Waiting for Fixed Time confluence"

    _need_score = MIN_SCORE_1M if interval == "1m" else MIN_SCORE
    _need_conf = MIN_CONFLUENCE_1M if interval == "1m" else MIN_CONFLUENCE

    if prefer_long and len(checks_long) >= _need_conf and score_long >= _need_score:
        action = "UP"
        confluence = checks_long
        score = score_long
        reason = " + ".join(checks_long[:4])
    elif prefer_short and len(checks_short) >= _need_conf and score_short >= _need_score:
        action = "DOWN"
        confluence = checks_short
        score = score_short
        reason = " + ".join(checks_short[:4])
    else:
        if ema_bull:
            confluence = checks_long
            reason = f"Bullish but {len(checks_long)}/{_need_conf} FT confluence (need score≥{_need_score})"
        elif ema_bear:
            confluence = checks_short
            reason = f"Bearish but {len(checks_short)}/{_need_conf} FT confluence (need score≥{_need_score})"
        else:
            confluence = []
            reason = "No clear trend — skip Fixed Time"

    # Soft “move context” (not forex SL — FT expires anyway)
    move_needed_pct = (volatility / price) * 100 if price else 0.0

    expiry, expiry_range = pick_expiry(interval, score, adx_v)
    be_wr = breakeven_winrate(payout_pct)

    # Stake scales with confidence (still capped)
    if score >= 85 and len(confluence) >= 6:
        stake_pct = min(MAX_STAKE_PCT, 1.0)
        confidence = "high"
    elif score >= MIN_SCORE:
        stake_pct = min(MAX_STAKE_PCT, 0.5)
        confidence = "medium"
    else:
        stake_pct = 0.0
        confidence = "low"

    need_score = MIN_SCORE_1M if interval == "1m" else MIN_SCORE
    need_conf = MIN_CONFLUENCE_1M if interval == "1m" else MIN_CONFLUENCE

    qualifies = (
        action in {"UP", "DOWN"}
        and score >= need_score
        and len(confluence) >= need_conf
    )

    # Extra FT filter: need HTF alignment for qualified trades
    if qualifies:
        if action == "UP" and htf != "up":
            qualifies = False
            hard_blocks.append("FT blocked: against higher-TF bias")
        if action == "DOWN" and htf != "down":
            qualifies = False
            hard_blocks.append("FT blocked: against higher-TF bias")

    th = POLICY.thresholds()
    # 1m FT: adaptive ADX / MACD (base + hardened after 2-loss streak)
    if qualifies and interval == "1m":
        if adx_v < th.min_adx:
            qualifies = False
            hard_blocks.append(
                f"1m FT needs ADX≥{th.min_adx:.0f} (have {adx_v:.0f}) [{th.label}]"
            )
        if score < MIN_SCORE_1M:
            qualifies = False
            hard_blocks.append(f"1m FT needs score≥{MIN_SCORE_1M} (have {score})")
        has_macd = any("MACD" in c for c in confluence)
        if th.require_macd and not has_macd:
            qualifies = False
            hard_blocks.append(f"1m FT needs MACD confluence [{th.label}]")

    # Candle must agree with direction (don't long a red print / short a green print)
    candle_up = float(last["Close"]) > float(last["Open"])
    candle_down = float(last["Close"]) < float(last["Open"])
    if qualifies and action == "UP" and candle_down:
        qualifies = False
        hard_blocks.append("UP blocked: last candle is red")
    if qualifies and action == "DOWN" and candle_up:
        qualifies = False
        hard_blocks.append("DOWN blocked: last candle is green")

    # Enforce hard blocks (doji etc.) — previous bug allowed signal anyway
    if hard_blocks:
        qualifies = False
        for b in hard_blocks:
            if b not in rejects:
                rejects.append(b)

    if hard_blocks and action in {"UP", "DOWN"}:
        reason = f"Blocked: {hard_blocks[0]}"

    if not qualifies:
        action = "WAIT"
        confidence = "low"
        expiry_note = "no Fixed Time trade — filters not met"
        stake_pct = 0.0
    else:
        expiry_note = f"set expiry ≈ {expiry} ({expiry_range})"

    if live_override is not None:
        live_price = live_override
    elif price_source.startswith("Olymp"):
        live_price = price
    else:
        try:
            live_price = fetch_yahoo_ticker(pair)
        except Exception:  # noqa: BLE001
            live_price = price

    change_pct = ((live_price - prev_close) / prev_close * 100.0) if prev_close else 0.0

    def _kill_signal(msg: str) -> None:
        nonlocal qualifies, action, stake_pct, reason, expiry_note
        qualifies = False
        action = "WAIT"
        stake_pct = 0.0
        hard_blocks.append(msg)
        reason = f"Blocked: {hard_blocks[-1]}"
        expiry_note = "no Fixed Time trade — filters not met"

    # Live tick fighting the signal (seen on test2 UP with negative change_pct)
    if qualifies and action == "UP" and change_pct < -0.003:
        _kill_signal("UP blocked: live tick still falling")
    if qualifies and action == "DOWN" and change_pct > 0.003:
        _kill_signal("DOWN blocked: live tick still rising")

    # Momentum gates (NZDCHF test3: |chg| 0.001–0.003 → 0% WR; ≥0.003 → 73.9%)
    th = POLICY.thresholds()
    if qualifies and interval == "1m" and action in {"UP", "DOWN"}:
        abs_chg = abs(change_pct)
        if abs_chg >= th.max_abs_chg:
            _kill_signal(
                f"1m FT exhaustion: |chg| {abs_chg:.4f}% ≥ {th.max_abs_chg}% [{th.label}]"
            )
        elif action == "UP" and change_pct < th.min_abs_chg:
            _kill_signal(
                f"1m FT needs UP move ≥{th.min_abs_chg}% "
                f"(have {change_pct:+.4f}%) [{th.label}]"
            )
        elif action == "DOWN" and change_pct > -th.min_abs_chg:
            _kill_signal(
                f"1m FT needs DOWN move ≤-{th.min_abs_chg}% "
                f"(have {change_pct:+.4f}%) [{th.label}]"
            )

    updated_at = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

    if price_source.startswith("Olymp"):
        confirm = [
            f"OT synced price is {format_price(live_price, raw=live_price_text or None)} — must match your OT screen",
            f"Search Fixed Time for exactly: {ot_name}",
            "Tap only if OT candle direction still matches the signal",
            "Leave the OT tab open while browser sync runs",
        ]
    else:
        confirm = [
            "Yahoo shortlist only — do NOT tap from this alone",
            f"Open Fixed Time → search [bold]{ot_name}[/] (must exist on OT)",
            "OTC forex still differs slightly from Yahoo spot — use browser sync",
            f"Then start browser auto-sync before tapping",
        ]
        # Never allow shortlist-only FT qualifies — OT OTC is its own feed
        qualifies = False
        action = "WAIT"
        confidence = "low"
        stake_pct = 0.0
        expiry_note = "shortlist only — run OT browser sync before trading"
        if score >= MIN_SCORE:
            reason = "Yahoo shortlist only — browser-sync OT price to trade"
        hard_blocks.append("Yahoo≠OTC — browser auto-sync required before tap")

    return Opportunity(
        name=name,
        ticker=ticker,
        pair=pair,
        ot_name=ot_name,
        action=action,
        score=int(max(0, min(100, score))),
        price=price,
        live_price=live_price,
        candle_open=float(last["Open"]),
        candle_high=float(last["High"]),
        candle_low=float(last["Low"]),
        change_pct=change_pct,
        updated_at=updated_at,
        expiry=expiry if qualifies else "—",
        expiry_range=expiry_note,
        payout_pct=payout_pct,
        breakeven_wr=be_wr,
        stake_pct=stake_pct if qualifies else 0.0,
        move_needed_pct=move_needed_pct,
        reason=reason,
        confidence=confidence,
        sparkline=spark,
        trend=trend,
        confluence=confluence,
        rejected=rejects[:6],
        hard_blocks=hard_blocks[:6],
        qualifies=qualifies,
        confirm_checklist=confirm,
        price_source=price_source,
        ot_ticks=ot_ticks,
        ot_candles=ot_candles,
        asset_class=asset_class_for(ticker, ot_name),
        live_price_text=live_price_text or format_price(live_price),
        adx=float(adx_v),
    )


def score_style(score: int) -> str:
    if score >= 85:
        return "bold green"
    if score >= 70:
        return "bold yellow"
    if score >= 40:
        return "cyan"
    return "dim"


def action_style(action: str) -> str:
    if action == "UP":
        return "bold green"
    if action == "DOWN":
        return "bold red"
    return "dim"


def render_board(opps: list[Opportunity], interval: str, payout_pct: float) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    be = breakeven_winrate(payout_pct)
    table = Table(
        title=(
            f"OTC SHORTLIST (Olymp 1m history) · sync before tap · "
            f"market payout≥{MIN_MARKET_PAYOUT_PCT:.0f}% · {_MARKET_SOURCE} · "
            f"default BE>{be:.1f}% · {interval} · {now}"
        ),
        box=box.ROUNDED,
        header_style="bold white",
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("OT Fixed Time name", style="bold", min_width=16)
    table.add_column("WS id", style="dim", min_width=10)
    table.add_column("Pay%", justify="right", width=5)
    table.add_column("Tr", justify="center", width=3)
    table.add_column("FT", justify="center", width=6)
    table.add_column("Score", justify="right", width=5)
    table.add_column("Expiry", justify="center", width=7)
    table.add_column("Stake", justify="right", width=6)
    table.add_column("Conf", justify="center", width=4)
    table.add_column("Spark", min_width=14)
    table.add_column("Why / status", overflow="fold")

    for i, o in enumerate(opps, start=1):
        trend_icon = {"up": "[green]▲[/]", "down": "[red]▼[/]", "sideways": "[dim]◆[/]"}.get(o.trend, "·")
        ws_id = aliases_for_asset(o.ticker, o.ot_name)[0] if o.ticker else o.ticker
        pay = payout_for_asset(o.ticker, o.ot_name, payout_pct)
        why = "TRADE" if o.qualifies else (o.reason or "")[:44]
        if not o.ot_candles and "no" in why.lower():
            why = f"no OT hist yet · search {o.ot_name}"
        elif o.ot_candles < 8 and not o.price_source.startswith("Olymp Trade OTC (history)"):
            if "stub" in (o.reason or "").lower() or o.score == 0:
                why = f"no OT hist · WS {ws_id}"
        table.add_row(
            str(i),
            o.ot_name,
            ws_id,
            f"{pay:.0f}",
            trend_icon,
            Text(o.action if o.qualifies else "WAIT", style=action_style(o.action if o.qualifies else "WAIT")),
            Text(str(o.score), style=score_style(o.score)),
            o.expiry if o.qualifies else "—",
            f"{o.stake_pct:.1f}%" if o.qualifies else "—",
            str(len(o.confluence)),
            o.sparkline,
            why,
        )

    console.print()
    console.print(table)
    console.print(
        "[dim]Mode: Olymp Trade Fixed Time · column [bold]OT Fixed Time name[/] = what you search "
        f"(e.g. Litecoin OTC) · [bold]WS id[/] = feed id (LTCUSD_OTC) · "
        f"Pay% = live account catalog when available; otherwise verified ≥85% fallback[/]"
    )


def render_live_price(o: Opportunity, prev_live: float | None = None) -> None:
    """Big live price panel — OT sync prices when available."""
    chg = o.change_pct
    arrow = "▲" if chg >= 0 else "▼"
    chg_style = "green" if chg >= 0 else "red"
    tick = ""
    if prev_live is not None and prev_live > 0:
        delta = o.live_price - prev_live
        tick = f"   since last paste: {delta:+.6g}"

    is_ot = o.price_source.startswith("Olymp")
    src = "OLYMP TRADE (synced)" if is_ot else "YAHOO SHORTLIST (not OT OTC price)"
    border = "green" if is_ot else "yellow"

    extra = (
        f"  OT ticks    {o.ot_ticks}   OT candles built: {o.ot_candles}\n"
        if is_ot
        else "  [yellow]Do not tap from Yahoo — open OT Fixed Time + browser sync[/]\n"
    )

    console.print(
        Panel(
            f"[bold]LIVE PRICE · {src}[/]\n"
            f"  Asset       [cyan]{o.ot_name}[/]\n"
            f"  Current     [bold {chg_style}]{live_price_display(o)}[/]  "
            f"[{chg_style}]{arrow} {chg:+.3f}%[/]{tick}\n"
            f"  Candle O/H/L/C  "
            f"{format_price(o.candle_open)} / {format_price(o.candle_high)} / "
            f"{format_price(o.candle_low)} / {format_price(o.price)}\n"
            f"  Updated     {o.updated_at}\n"
            f"  Spark       {o.sparkline}\n"
            f"{extra}\n"
            f"[dim]Search OT Fixed Time for exactly: {o.ot_name}[/]",
            title="Price monitor",
            border_style=border,
            box=box.HEAVY,
        )
    )


def render_pick(o: Opportunity, interval: str, rank: int = 1, prev_live: float | None = None) -> None:
    color = "green" if o.qualifies and o.action == "UP" else "red" if o.qualifies and o.action == "DOWN" else "yellow"
    conf_lines = "\n".join(f"  ✓ {c}" for c in o.confluence) or "  (none yet)"
    reject_lines = "\n".join(f"  ✗ {r}" for r in o.rejected) or "  (none)"
    block_lines = "\n".join(f"  ⛔ {b}" for b in o.hard_blocks) or "  (none)"
    confirm_lines = "\n".join(f"  □ {c}" for c in o.confirm_checklist)

    render_live_price(o, prev_live=prev_live)

    src = o.price_source
    body = (
        f"[bold]{o.name}[/]  →  search on OT: [cyan bold]{o.ot_name}[/]\n"
        f"  WS feed id  [dim]{aliases_for_asset(o.ticker, o.ot_name)[0]}[/] · "
        f"payout [bold]{o.payout_pct:.0f}%[/] · class {asset_class_for(o.ticker, o.ot_name)}\n"
        f"Price source  [bold]{src}[/]\n\n"
        f"[bold]FIXED TIME PLAN[/]\n"
        f"  Tap          [{color}]{'▲ UP' if o.action == 'UP' else '▼ DOWN' if o.action == 'DOWN' else 'WAIT'}[/]\n"
        f"  Live price   [bold]{live_price_display(o)}[/] ({src}) @ {o.updated_at}\n"
        f"  Expiry       [bold]{o.expiry}[/]   ({o.expiry_range})\n"
        f"  Chart TF     {interval}\n"
        f"  Score        {o.score}/100   Confidence {o.confidence}\n"
        f"  Stake hint   [bold]{o.stake_pct:.1f}%[/] of demo (max {MAX_STAKE_PCT:.0f}%)\n"
        f"  Payout assume {o.payout_pct:.0f}%  → break-even WR ≈ {o.breakeven_wr:.1f}%\n\n"
        f"[bold]Checklist[/]\n{confirm_lines}\n\n"
        f"[bold]Confluence[/]\n{conf_lines}\n\n"
        f"[bold]Hard blocks (auto-veto)[/]\n{block_lines}\n\n"
        f"[bold]Other caution[/]\n{reject_lines}"
    )
    if o.qualifies:
        title = "QUALIFIED FIXED TIME TRADE (OT synced)"
    elif o.price_source.startswith("Olymp"):
        title = f"OT SYNC WATCH (#{rank}) — waiting for clean setup"
    else:
        title = f"SHORTLIST (#{rank}) — sync OT prices next"
    console.print(Panel(body, title=f"[bold]{title}[/]", border_style=color, box=box.DOUBLE))


def _hist_rows_to_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.drop(columns=["ts"])
    df.index.name = "Datetime"
    return df.sort_index()


def scan_all_ot(interval: str, payout_pct: float) -> list[Opportunity]:
    """
    Rank watchlist from Olymp Trade 1m history (same OTC feed we trade).
    Yahoo is not used.
    """
    from ot_ws_feed import fetch_watchlist_histories

    token = _ensure_ot_access_token(quiet=bool(_OT_TOKEN_CONFIRMED))
    if not token:
        console.print("[red]Need OT access_token for OTC shortlist.[/]")
        return []

    jobs: list[tuple[str, list[str]]] = []
    wl = active_watchlist(
        token,
        min_payout_pct=MIN_MARKET_PAYOUT_PCT,
        on_status=lambda m: console.print(f"[dim]{m}[/]"),
    )
    for name, ticker, pair, ot_name in wl:
        aliases = aliases_for_asset(ticker, ot_name)
        jobs.append((ticker, aliases))

    console.print(
        Panel(
            f"[bold]OTC shortlist[/] — ranking {len(jobs)} assets from "
            f"Olymp [cyan]1m history[/] (e:10 size=60, pages=2 ≈2h)\n"
            f"[dim]{_MARKET_SOURCE} · payout≥{MIN_MARKET_PAYOUT_PCT:.0f}% · "
            f"search={'+'.join(SEARCH_CLASSES)} · no history = no trade[/]",
            border_style="cyan",
            title="Olymp Trade shortlist",
        )
    )

    histories = fetch_watchlist_histories(
        token,
        jobs,
        per_pair_timeout_s=4.5,
        history_pages=2,
        on_status=lambda m: console.print(f"[dim]{m}[/]"),
    )

    results: list[Opportunity] = []
    missing: list[str] = []
    for name, ticker, pair, ot_name in wl:
        rows = histories.get(ticker) or []
        asset_payout = payout_for_asset(ticker, ot_name, payout_pct)
        if len(rows) < 8:
            ws_id = aliases_for_asset(ticker, ot_name)[0]
            missing.append(f"{ot_name}[{ws_id}]")
            stub = make_ot_practice_stub(name, ticker, pair or ticker, ot_name, asset_payout)
            stub.reason = f"No OT 1m hist for {ot_name} (WS {ws_id}) — may be closed/region"
            stub.payout_pct = asset_payout
            stub.breakeven_wr = breakeven_winrate(asset_payout)
            results.append(stub)
            continue
        df = _hist_rows_to_df(rows)
        use_interval = "1m"
        live_px = float(df["Close"].iloc[-1])
        o = analyze(
            name,
            ticker,
            pair or ticker,
            ot_name,
            df,
            use_interval,
            asset_payout,
            price_source="Olymp Trade OTC (history)",
            live_override=live_px,
            ot_candles=len(df),
        )
        # History shortlist ranks setups; live WS sync still required before DEMO tap
        if o.qualifies:
            o.qualifies = False
            o.action = "WAIT"
            o.stake_pct = 0.0
            o.expiry = "—"
            o.expiry_range = "OT history looks good — start WS sync to tap"
            o.reason = "OTC shortlist candidate — sync live OT ticks to trade"
            o.hard_blocks = [
                b for b in o.hard_blocks if "Yahoo" not in b
            ] + ["Start WebSocket sync before DEMO tap"]
        results.append(o)

    # Prefer right-regime near-ready pairs when the book has any, then
    # rank by distance to an actual live tap (not soft score alone).
    results = prefer_right_regime(
        results,
        missing_of=lambda o: o.block_tags or o.hard_blocks,
    )
    results.sort(
        key=lambda o: proximity_key(
            o.block_tags or o.hard_blocks,
            quality=float(o.quality),
            adx=float(o.adx),
        ),
    )
    got = sum(1 for t in histories if len(histories[t]) >= 8)
    if results:
        top = results[0]
        mb = miss_breakdown(top.block_tags or top.hard_blocks)
        console.print(
            f"[green]OT shortlist done[/] · history for {got}/{len(wl)} eligible assets"
            + (f" · no hist: {', '.join(missing[:6])}" if missing else "")
            + (f" +{len(missing)-6} more" if len(missing) > 6 else "")
            + f" · nearest {top.ot_name} "
            f"(struct={mb.structural} trig={mb.trigger} q={top.quality:.2f})"
        )
    else:
        console.print(
            f"[green]OT shortlist done[/] · history for {got}/{len(wl)} eligible assets"
            + (f" · no hist: {', '.join(missing[:6])}" if missing else "")
            + (f" +{len(missing)-6} more" if len(missing) > 6 else "")
        )
    return results


def scan_all(interval: str, payout_pct: float) -> list[Opportunity]:
    """OTC-first shortlist (Yahoo only as emergency fallback if OT token missing)."""
    try:
        opps = scan_all_ot(interval, payout_pct)
        if opps and any(o.score > 0 or o.ot_candles >= 8 for o in opps):
            return opps
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]OT shortlist failed:[/] {exc}")

    console.print("[yellow]Falling back to Yahoo shortlist (not OTC-accurate)…[/]")
    results: list[Opportunity] = []
    errors: list[str] = []
    fallback_wl = active_watchlist(min_payout_pct=MIN_MARKET_PAYOUT_PCT)
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Yahoo fallback scan…", total=len(fallback_wl))
        for name, ticker, pair, ot_name in fallback_wl:
            progress.update(task, description=f"YF {ot_name}…")
            try:
                asset_payout = payout_for_asset(ticker, ot_name, payout_pct)
                if not (pair or "").strip():
                    results.append(
                        make_ot_practice_stub(name, ticker, ticker, ot_name, asset_payout)
                    )
                    progress.advance(task)
                    continue
                df = fetch_shortlist_candles(pair, interval=interval)
                results.append(
                    analyze(
                        name,
                        ticker,
                        pair,
                        ot_name,
                        df,
                        interval,
                        asset_payout,
                        price_source="Yahoo Finance",
                    )
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{ticker}: {exc}")
            progress.advance(task)
            time.sleep(0.05)
    results.sort(key=lambda o: (o.score, len(o.confluence)), reverse=True)
    if errors:
        console.print(f"[dim]Skipped {len(errors)}: {', '.join(errors[:3])}[/]")
    return results


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    raw = input(prompt + suffix).strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes"}


def is_high_confidence_shortlist(o: Opportunity) -> bool:
    """Near-ready: right regime and at most one next-candle trigger open."""
    return bool(o.setup_id) and is_near_ready(
        o.block_tags or o.hard_blocks,
        max_structural=0,
        max_trigger=1,
    )


def wait_for_high_confidence(interval: str, payout_pct: float) -> list[Opportunity] | None:
    """Keep scanning OT history until a ranked FT candidate appears."""
    scan_n = 0
    console.print(
        Panel(
            f"[bold]Auto-scan ON (Olymp OTC history)[/]\n"
            f"Ranks all watchlist pairs from OT [cyan]1m candles[/] — not Yahoo.\n"
            f"Accepts score ≥ {HIGH_CONF_SCORE} with ≥{HIGH_CONF_CONFLUENCE} confluence "
            f"+ clear trend.\n"
            f"Rescans every [cyan]{AUTO_RESCAN_SECONDS}s[/] · Ctrl+C to stop",
            border_style="cyan",
            title="Looking for best OTC setup",
        )
    )
    try:
        while True:
            scan_n += 1
            console.print(f"\n[bold]Auto-scan #{scan_n}[/] · {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}")
            opps = scan_all(interval, payout_pct)
            if not opps:
                console.print("[yellow]OT shortlist returned nothing.[/]")
                if ask_yes_no("Pick an OT pair manually and sync prices anyway?", default=True):
                    stub = pick_watchlist_pair(payout_pct)
                    return [stub] if stub else None
                console.print("[dim]Retrying OT shortlist…[/]")
                time.sleep(AUTO_RESCAN_SECONDS)
                continue

            render_board(opps, interval, payout_pct)
            best = opps[0]
            render_pick(best, interval, rank=1)

            strong = [o for o in opps if is_high_confidence_shortlist(o)]
            # If no one-trigger candidate exists, monitor the closest
            # right-regime near-ready setup rather than an arbitrary score.
            if not strong and scan_n >= 1 and is_near_ready(
                best.block_tags or best.hard_blocks,
                max_structural=0,
                max_trigger=2,
            ):
                mb = miss_breakdown(best.block_tags or best.hard_blocks)
                console.print(
                    f"[yellow]No one-trigger setup yet — "
                    f"monitoring nearest [cyan]{best.ot_name}[/] "
                    f"(struct={mb.structural} trig={mb.trigger})[/]"
                )
                strong = [best]
            if strong:
                pick = strong[0]
                mb = miss_breakdown(pick.block_tags or pick.hard_blocks)
                console.print(
                    Panel(
                        f"[bold green]HIGH CONFIDENCE FOUND[/]\n"
                        f"  Pair     [cyan]{pick.ot_name}[/]\n"
                        f"  Setup    {pick.setup_id or '—'} · "
                        f"struct miss={mb.structural} · trig miss={mb.trigger}\n"
                        f"  Trend    {pick.trend.upper()} · score {pick.score}/100 · "
                        f"confluence {len(pick.confluence)}\n"
                        f"  Why      {pick.reason}\n\n"
                        f"Next: OT WebSocket price sync (bypasses frozen chart).",
                        border_style="green",
                        title=f"Ready after {scan_n} scan(s)",
                        box=box.DOUBLE,
                    )
                )
                return opps

            mb = miss_breakdown(best.block_tags or best.hard_blocks)
            console.print(
                f"[yellow]No high-confidence setup yet.[/] "
                f"Nearest: [bold]{best.ot_name}[/] "
                f"struct={mb.structural} trig={mb.trigger} "
                f"q={best.quality:.2f} · trend={best.trend}\n"
                f"[dim]Auto-rescan in {AUTO_RESCAN_SECONDS}s… Ctrl+C to cancel[/]"
            )
            time.sleep(AUTO_RESCAN_SECONDS)
    except KeyboardInterrupt:
        console.print("\n[yellow]Auto-scan stopped.[/]\n")
        return None


def _parse_ot_price(raw: str) -> float | None:
    text = raw.strip().replace(",", "").replace(" ", "")
    if not text:
        return None
    # allow values copied with currency junk: "1.29000" or "Đ1.29"
    cleaned = "".join(ch for ch in text if ch.isdigit() or ch in ".-")
    if cleaned.count(".") > 1:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _analyze_ot_builder(
    opp: Opportunity,
    builder: OtCandleBuilder,
    interval: str,
    payout_pct: float,
    min_candles: int,
) -> Opportunity | None:
    live_px = builder.last_price()
    # FT 1m must score on true 1-minute bars (not 10s micro-candles)
    df_30s = None
    if interval == "1m":
        from ft_eval import MIN_FT_1M_BARS

        df = builder.to_ohlcv(60)
        # Setup lanes act only on completed 1m candles. The current partial bar
        # cannot trigger a 60s trade and then repaint underneath it.
        if isinstance(df.index, pd.DatetimeIndex) and len(df):
            current_bucket = pd.to_datetime(
                int(time.time() // 60) * 60,
                unit="s",
                utc=True,
            )
            closed_df = df[df.index < current_bucket]
            if len(closed_df) >= MIN_FT_1M_BARS:
                df = closed_df
        try:
            df_30s = builder.to_ohlcv(30)
        except Exception:  # noqa: BLE001
            df_30s = None
        need = max(MIN_FT_1M_BARS, min_candles)
        bar_n = len(df)
        # Allow OT history seed with a live price; don't wait for 30 live ticks
        if live_px is None or (builder.tick_count < 3 and not builder.seeded_from_ot):
            return None
        if builder.tick_count < 3 and bar_n < need:
            return None
    else:
        if builder.tick_count < 30:
            return None
        df = builder.to_dataframe()
        need = min_candles
        bar_n = builder.candle_count
    if bar_n < 8:
        return None
    live = analyze(
        opp.name,
        opp.ticker,
        opp.pair,
        opp.ot_name,
        df,
        interval,
        payout_pct,
        price_source="Olymp Trade OTC (synced)",
        live_override=live_px,
        live_price_text=builder.last_raw or "",
        ot_ticks=builder.tick_count,
        ot_candles=bar_n,
        df_30s=df_30s,
    )
    if bar_n < need and (live.qualifies or live.action in {"UP", "DOWN"}):
        live.qualifies = False
        live.action = "WAIT"
        live.stake_pct = 0.0
        live.expiry = "—"
        unit = "1m bars" if interval == "1m" else "candles"
        live.expiry_range = f"warming up OT {unit} {bar_n}/{need}"
        live.reason = f"OT {unit} still building — keep syncing"
        live.hard_blocks = [f"Need {need} OT {unit} (have {bar_n})"]

    # Settle due shadow candidates when this pair is still being observed.
    shadow_now = time.time()
    shadow_px = live.live_price or live.price
    for shadow_key, pending in list(_PENDING_SHADOWS.items()):
        if pending["pair"] != live.ot_name:
            continue
        if shadow_now - float(pending["placed_ts"]) < 60.0:
            continue
        shadow_side = str(pending["action"])
        entry = float(pending["entry"])
        won = (shadow_side == "UP" and shadow_px > entry) or (
            shadow_side == "DOWN" and shadow_px < entry
        )
        auto_log(
            "shadow_result",
            pair=live.ot_name,
            ticker=live.ticker,
            action=shadow_side,
            setup_id=pending["setup_id"],
            entry=entry,
            exit=shadow_px,
            result="win" if won else "loss",
            duration=round(shadow_now - float(pending["placed_ts"])),
        )
        _PENDING_SHADOWS.pop(shadow_key, None)

    # Staged side gate (LIVE_SIDE_MODE). Shadow the blocked side so labs keep
    # measuring both while only the approved side places.
    mode = (LIVE_SIDE_MODE or "BOTH").upper()
    if live.qualifies and live.action in {"UP", "DOWN"}:
        blocked = (mode == "DOWN" and live.action == "UP") or (
            mode == "UP" and live.action == "DOWN"
        )
        if blocked:
            shadow_ev = "shadow_up" if live.action == "UP" else "shadow_down"
            shadow_key = (live.ot_name, live.action)
            shadow_minute = int(time.time() // 60)
            if _LAST_SHADOW_MINUTE.get(shadow_key) != shadow_minute:
                _LAST_SHADOW_MINUTE[shadow_key] = shadow_minute
                auto_log(
                    shadow_ev,
                    pair=live.ot_name,
                    ticker=live.ticker,
                    setup_id=live.setup_id,
                    reason=f"{live.action} shadow — LIVE_SIDE_MODE={mode}",
                    change_pct=live.change_pct,
                    adx=live.adx,
                    quality=live.quality,
                    score=live.score,
                    entry=live.live_price or live.price,
                    expiry=live.expiry,
                    entry_second=datetime.now(timezone.utc).second,
                )
                _PENDING_SHADOWS[
                    (live.ot_name, live.action, shadow_minute)
                ] = {
                    "pair": live.ot_name,
                    "action": live.action,
                    "setup_id": live.setup_id,
                    "entry": live.live_price or live.price,
                    "placed_ts": time.time(),
                }
            side = live.action
            live.qualifies = False
            live.action = "WAIT"
            live.stake_pct = 0.0
            live.expiry = "—"
            live.hard_blocks = [f"LIVE_SIDE_MODE={mode}: {side} logged as shadow"]
            live.reason = f"{side} shadow — LIVE_SIDE_MODE={mode}"
            live.expiry_range = f"no Fixed Time trade — {side} is shadow-only"

    # Historical live evidence (UP n=160): mid-bar entries underperformed
    # sharply (16–30s 41.7%, 31–45s 43.3%), while 0–15s and 46–59s were
    # materially stronger. Keep DOWN timing unchanged.
    if live.qualifies and live.action == "UP":
        entry_second = datetime.now(timezone.utc).second
        if 16 <= entry_second <= 45:
            live.qualifies = False
            live.action = "WAIT"
            live.stake_pct = 0.0
            live.expiry = "—"
            live.hard_blocks = [
                f"UP timing window: second {entry_second} is mid-bar noise"
            ]
            live.reason = (
                f"Blocked: UP enters only at seconds 0–15 or 46–59 "
                f"(now {entry_second})"
            )
            live.expiry_range = "no Fixed Time trade — wait for UP timing window"

    # Direction-flip cooldown (test2: DOWN→UP in ~1m into chop)
    if live.qualifies and live.action in {"UP", "DOWN"}:
        prev = _LAST_OT_SIGNAL.get(live.ot_name)
        now = time.time()
        if prev is not None:
            prev_action, prev_ts = prev
            if prev_action != live.action and (now - prev_ts) < FLIP_COOLDOWN_S:
                live.qualifies = False
                live.action = "WAIT"
                live.stake_pct = 0.0
                live.expiry = "—"
                wait_left = int(FLIP_COOLDOWN_S - (now - prev_ts))
                msg = (
                    f"Flip cooldown: was {prev_action}, wait {wait_left}s "
                    f"before opposite FT"
                )
                live.hard_blocks = [msg]
                live.reason = f"Blocked: {msg}"
                live.expiry_range = "no Fixed Time trade — filters not met"
        # Cap repeated same-direction taps; do not pretend a higher saturated
        # score makes the next correlated trade safer.
        if live.qualifies and live.action in {"UP", "DOWN"}:
            same_msg = POLICY.same_dir_blocked(live.action, score=None)
            if same_msg:
                live.qualifies = False
                live.action = "WAIT"
                live.stake_pct = 0.0
                live.expiry = "—"
                live.hard_blocks = [same_msg]
                live.reason = f"Blocked: {same_msg}"
                live.expiry_range = "no Fixed Time trade — filters not met"
        # Same-ticker gap remains a direct anti-correlation control.
        if live.qualifies and live.action in {"UP", "DOWN"}:
            gap_msg = POLICY.ticker_gap_blocked(live.ticker or "")
            block = gap_msg
            if block:
                live.qualifies = False
                live.action = "WAIT"
                live.stake_pct = 0.0
                live.expiry = "—"
                live.hard_blocks = [block]
                live.reason = f"Blocked: {block}"
                live.expiry_range = "no Fixed Time trade — filters not met"
    return live


def _render_ot_signal(live: Opportunity, interval: str, prev_live: float | None) -> float:
    console.clear()
    render_pick(live, interval, prev_live=prev_live)
    if live.hard_blocks and not live.qualifies:
        console.print(
            Panel(
                "[bold red]DO NOT TAP[/]\n"
                + "\n".join(f"⛔ {b}" for b in live.hard_blocks)
                + f"\n\nOT live: [bold]{live_price_display(live)}[/]",
                border_style="red",
                title="Blocked — wait",
            )
        )
    elif live.qualifies:
        sig = "green" if live.action == "UP" else "red"
        pause_msg = POLICY.place_blocked() if _DEMO_TRADER is not None else None
        # During circuit-breaker: show the setup but do NOT journal a placeable
        # tap. Last session logged AUDUSD/EURNZD as signals while paused, which
        # looked like missed OT orders.
        if pause_msg:
            console.print(
                Panel(
                    f"[bold yellow]SETUP SEEN — AUTO PAUSED[/]\n"
                    f"{live.action} {live.ot_name} · {live.setup_id or 'setup'}\n"
                    f"{pause_msg}\n\n"
                    f"[dim]{live.reason}[/]",
                    border_style="yellow",
                    title="Circuit-breaker — not an OT miss",
                )
            )
            return float(live.live_price or live.price or 0.0)
        sid = JOURNAL.log_signal(live, interval, policy=POLICY.thresholds().label)
        auto_line = ""
        if sid:
            _LAST_OT_SIGNAL[live.ot_name] = (live.action, time.time())
            POLICY.mark_qualify()
            place_pair = (
                (aliases_for_asset(live.ticker, live.ot_name) or [None])[0]
                or _AUTO_OT_PAIR
            )
            if _DEMO_TRADER is not None and place_pair:
                dur = expiry_to_seconds(live.expiry, interval)
                gap = POLICY.thresholds().min_gap_s
                ok, msg = _DEMO_TRADER.place(
                    place_pair,
                    live.action,
                    duration_s=dur,
                    journal_id=sid,
                    cooldown_s=float(max(dur + 5, gap)),
                    meta={
                        "session_id": JOURNAL.session_id,
                        "ot_name": live.ot_name,
                        "score": live.score,
                        "confidence": live.confidence,
                        "confluence_n": len(live.confluence or []),
                        "trend": live.trend,
                        "live_price": live.live_price,
                        "change_pct": live.change_pct,
                        "expiry": live.expiry,
                        "interval": interval,
                        "reason": (live.reason or "")[:120],
                        "policy": POLICY.thresholds().label,
                        "adx": live.adx,
                        "asset_class": live.asset_class,
                        "payout_pct": live.payout_pct,
                        "breakeven_wr": live.breakeven_wr,
                        "setup_id": live.setup_id,
                        "regime": live.regime,
                        "quality": live.quality,
                        "block_tags": live.block_tags,
                        "indicators": live.indicators,
                        "entry_second": datetime.now(timezone.utc).second,
                    },
                )
                if ok:
                    POLICY.register_place(live.action, ticker=live.ticker)
                    JOURNAL.mark_auto(sid, note=msg)
                    auto_line = (
                        f"\n[bold green]AUTO DEMO TAP[/] {msg}"
                        f"\n[dim]policy={POLICY.thresholds().label} · "
                        f"streak L={POLICY.loss_streak}[/]"
                    )
                else:
                    auto_line = f"\n[yellow]AUTO DEMO skipped:[/] {msg}"
        journal_line = (
            f"\nJournal [bold]#{sid}[/] saved"
            + (
                " — auto demo will fill win/loss when possible"
                if _DEMO_TRADER is not None
                else " — after session mark w/l (Ctrl+C stops sync)"
            )
            if sid
            else ""
        )
        console.print(
            Panel(
                f"[bold {sig}]FIXED TIME SIGNAL: {live.action}[/]\n"
                f"OT live: [bold]{live_price_display(live)}[/] "
                f"({live.change_pct:+.3f}%) @ {live.updated_at}\n"
                f"Open [cyan]{live.ot_name}[/] · expiry [bold]{live.expiry}[/] · "
                f"stake ~{live.stake_pct:.1f}%\n"
                f"[yellow]Confirm OT screen ≈ {live_price_display(live)} before tap[/]"
                f"{journal_line}{auto_line}",
                border_style=sig,
                title="Tap on Olymp Trade Fixed Time",
            )
        )
    else:
        console.print(
            f"[dim]OT {live_price_display(live)} · candles {live.ot_candles} · {live.reason}[/]"
        )
    return live.live_price


def _price_from_tab_title(
    title: str, hint_price: float | None = None
) -> tuple[float | None, str | None]:
    """Parse '1.35818 GBP/USD OTC' from the browser tab — keep exact digit text."""
    if not title:
        return None, None
    m = re.search(r"(\d+\.\d{3,6})", title)
    if not m:
        return None, None
    raw = m.group(1)
    try:
        v = float(raw)
    except ValueError:
        return None, None
    if v <= 0 or v >= 500000:
        return None, None
    if abs(v - 1.0) < 1e-9:
        return None, None
    if hint_price and hint_price > 0 and abs(v - hint_price) / hint_price > 0.12:
        return None, None
    return v, raw


def _browser_read_price(
    page,
    hint_price: float | None = None,
    *,
    allow_dom_fallback: bool = False,
) -> tuple[float | None, str, str | None]:
    """
    Lightweight price read to keep Chromium smooth.

    Prefer tab title via Playwright CDP (does not scan the whole DOM).
    Heavy DOM scrape only as rare fallback — that was freezing the page.
    Returns (price, note, raw_digit_text).
    """
    try:
        title = page.title()
        px, raw = _price_from_tab_title(title, hint_price=hint_price)
        if px is not None:
            return px, f"title · {title[:48]}", raw
        # Title without filter (still light)
        px, raw = _price_from_tab_title(title, hint_price=None)
        if px is not None and not (hint_price and abs(px - hint_price) / hint_price > 0.20):
            return px, f"title-loose · {title[:48]}", raw
    except Exception as exc:  # noqa: BLE001
        title_err = str(exc)
    else:
        title_err = ""

    if not allow_dom_fallback:
        return None, f"no_title_price{(': ' + title_err) if title_err else ''}", None

    # Rare fallback: tiny evaluate — title only inside page (still no DOM walk)
    try:
        tit = page.evaluate("() => document.title")
        px, raw = _price_from_tab_title(str(tit or ""), hint_price=hint_price)
        if px is not None:
            return px, "title-js", raw
    except Exception as exc:  # noqa: BLE001
        return None, f"error:{exc}", None
    return None, "no_read", None


def monitor_ot_browser(opp: Opportunity, interval: str, payout_pct: float) -> None:
    """Auto-read price from Olymp Trade in a Playwright browser (no pasting)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        console.print("[red]Playwright not installed. Run: .venv/bin/pip install playwright && .venv/bin/playwright install chromium[/]")
        return

    bucket = 10  # auto ticks every ~1s → 10s candles
    min_candles = 40
    builder = OtCandleBuilder(seconds=bucket)
    prev_live: float | None = None
    profile = Path(__file__).resolve().parent / ".ot_browser_profile"
    profile.mkdir(exist_ok=True)

    console.print(
        Panel(
            f"[bold]PLAYWRIGHT SYNC · {opp.ot_name}[/]\n\n"
            f"A Chromium window will open. You only need to:\n"
            f"  1. Log in to Olymp Trade (once — session is saved)\n"
            f"  2. Open [cyan]Fixed Time → {opp.ot_name}[/]\n"
            f"  3. Leave that tab visible — script reads the tab title\n"
            f"  4. Press Ctrl+C here when done\n\n"
            f"[yellow]If OT freezes[/] (price stuck while phone still moves), this mode\n"
            f"auto-reloads the page after ~35s of no price change.\n"
            f"[dim]Prefer window-title sync if freezes keep happening.[/]",
            border_style="yellow",
            title="Playwright (can freeze — auto-reload enabled)",
        )
    )
    input("Press Enter to launch browser… ")

    with sync_playwright() as p:
        launch_kwargs = dict(
            user_data_dir=str(profile),
            headless=False,
            viewport={"width": 1400, "height": 900},
            args=[
                "--disable-blink-features=AutomationControlled",
                "--disable-dev-shm-usage",
                "--disable-renderer-backgrounding",
                "--disable-background-timer-throttling",
                "--disable-backgrounding-occluded-windows",
            ],
        )
        # Prefer installed Chrome if present — often stabler than bundled Chromium
        try:
            context = p.chromium.launch_persistent_context(**launch_kwargs, channel="chrome")
            console.print("[dim]Using system Google Chrome via Playwright[/]")
        except Exception:  # noqa: BLE001
            context = p.chromium.launch_persistent_context(**launch_kwargs)
            console.print("[dim]Using Playwright Chromium[/]")
        page = context.pages[0] if context.pages else context.new_page()
        page.goto("https://olymptrade.com/platform", wait_until="domcontentloaded")
        console.print(
            "[yellow]In the browser:[/] log in → Fixed Time → open "
            f"[bold]{opp.ot_name}[/], then come back and press Enter.\n"
        )
        input("Press Enter when the OT chart/price is visible… ")

        hint_price: float | None = None
        try:
            hint_price = fetch_yahoo_ticker(opp.pair)
            console.print(
                f"[dim]Yahoo spot hint for filtering: {format_price(hint_price)} "
                f"(ignores stake=1.00 junk reads)[/]"
            )
        except Exception:  # noqa: BLE001
            hint_price = opp.live_price if opp.live_price > 0 else None

        poll_s = 1.0
        ui_every = 1.0
        stuck_reload_s = 35.0
        console.print(
            f"[green]Title reads every {poll_s:.0f}s · auto-reload if price stuck "
            f"{stuck_reload_s:.0f}s… Ctrl+C to stop.[/]\n"
        )
        last_ui = 0.0
        prev_tick: float | None = None
        no_read_streak = 0
        last_note = ""
        last = None
        loop_i = 0
        last_price_change_ts = time.time()
        last_seen_px: float | None = None
        reload_count = 0
        try:
            while True:
                loop_i += 1
                # Title-only path (no DOM scan). Occasional JS title fallback if needed.
                px, note, raw = _browser_read_price(
                    page,
                    hint_price=hint_price,
                    allow_dom_fallback=(no_read_streak >= 3 and loop_i % 5 == 0),
                )
                last_note = note
                status = "ok"
                if px is not None:
                    if hint_price and abs(px - hint_price) / hint_price > 0.12:
                        status = "far_from_hint"
                    elif abs(px - 1.0) < 1e-6 and (hint_price is None or abs(hint_price - 1.0) > 0.05):
                        status = "junk_one"
                    else:
                        last = builder.last_price()
                        if (
                            last is not None
                            and abs(last - 1.0) < 1e-6
                            and abs(px - 1.0) > 0.05
                        ):
                            builder = OtCandleBuilder(seconds=bucket)
                            last = None
                        if last is None or abs(px - last) / last < 0.08:
                            if last_seen_px is None or abs(px - last_seen_px) > 1e-12:
                                last_price_change_ts = time.time()
                                last_seen_px = px
                            builder.add(px, raw=raw)
                            hint_price = px if hint_price is None else (0.7 * hint_price + 0.3 * px)
                            no_read_streak = 0
                        else:
                            status = "outlier_ignored"
                            no_read_streak = 0
                else:
                    status = "no_price_found"
                    no_read_streak += 1

                now = time.time()
                # Playwright Chromium often freezes OT chart — soft reload unsticks it
                if (
                    last_seen_px is not None
                    and now - last_price_change_ts >= stuck_reload_s
                    and status == "ok"
                ):
                    reload_count += 1
                    console.print(
                        f"\n[yellow]OT price stuck at {format_price(last_seen_px, raw=raw)} "
                        f"for {stuck_reload_s:.0f}s — soft reload #{reload_count}…[/]"
                    )
                    try:
                        page.reload(wait_until="domcontentloaded", timeout=45000)
                    except Exception as exc:  # noqa: BLE001
                        console.print(f"[red]Reload failed:[/] {exc} — reopening platform…")
                        try:
                            page.goto(
                                "https://olymptrade.com/platform",
                                wait_until="domcontentloaded",
                                timeout=45000,
                            )
                        except Exception as exc2:  # noqa: BLE001
                            console.print(f"[red]Navigate failed:[/] {exc2}")
                    last_price_change_ts = time.time()
                    time.sleep(2.0)
                    continue

                if now - last_ui >= ui_every:
                    live = _analyze_ot_builder(opp, builder, interval, payout_pct, min_candles)
                    good_history = (
                        builder.last_price() is not None
                        and (
                            hint_price is None
                            or abs(builder.last_price() - hint_price) / hint_price <= 0.15
                        )
                    )
                    if (
                        live is not None
                        and good_history
                        and builder.candle_count >= min(20, min_candles)
                    ):
                        prev_live = _render_ot_signal(live, interval, prev_live)
                        console.print(
                            f"[dim]auto-sync · OT [bold]{live_price_display(live)}[/] · "
                            f"{last_note} · ticks={builder.tick_count} · "
                            f"candles={builder.candle_count}/{min_candles} · Ctrl+C stop[/]"
                        )
                    else:
                        cur = builder.last_price()
                        chg = ""
                        if cur is not None and prev_tick is not None and prev_tick > 0:
                            delta = cur - prev_tick
                            arrow = "▲" if delta >= 0 else "▼"
                            chg = f"  {arrow} {delta:+.6g}"
                        ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                        if status == "no_price_found":
                            detail = (
                                f"[red]Could not read tab title price[/] (x{no_read_streak})\n"
                                f"  Tab should look like [bold]1.35818 {opp.ot_name}[/].\n"
                                f"  {last_note}"
                            )
                        elif status in {"far_from_hint", "junk_one"}:
                            detail = (
                                f"[yellow]Ignored[/] "
                                f"{format_price(px, raw=raw) if px else '—'} ({status})\n"
                                f"  hint≈{format_price(hint_price) if hint_price else '—'} · {last_note}"
                            )
                        elif status == "outlier_ignored":
                            detail = (
                                f"[yellow]Jump ignored[/] "
                                f"{format_price(px, raw=raw) if px else '?'} "
                                f"(last {builder.display_price()})"
                            )
                        else:
                            match_ok = (
                                cur is not None
                                and hint_price is not None
                                and abs(cur - hint_price) / hint_price <= 0.12
                            )
                            stuck_for = now - last_price_change_ts
                            detail = (
                                f"  Asset        [cyan]{opp.ot_name}[/]\n"
                                f"  OT price     [bold green]{builder.display_price()}[/]"
                                f"{chg}\n"
                                f"  Yahoo hint   {format_price(hint_price) if hint_price else '—'}\n"
                                f"  Read from    {last_note}\n"
                                f"  Updated      {ts}\n"
                                f"  Progress     ticks [bold]{builder.tick_count}[/] · "
                                f"candles [bold]{builder.candle_count}[/]/{min_candles}\n\n"
                                f"  {'[green]OK vs hint[/]' if match_ok else '[yellow]Check OT chart[/]'} · "
                                f"unchanged {stuck_for:.0f}s · auto-reload at {stuck_reload_s:.0f}s "
                                f"(reloads={reload_count})"
                            )
                        # Clear only every UI refresh, not every poll
                        console.clear()
                        console.print(
                            Panel(
                                f"[bold]COLLECTING OT PRICES[/]\n\n{detail}\n\n"
                                f"[dim]Signals at {min_candles} candles · Ctrl+C stop[/]",
                                border_style="cyan",
                                title=f"Playwright sync · {opp.ot_name}",
                                box=box.HEAVY,
                            )
                        )
                        if cur is not None and status == "ok":
                            prev_tick = cur
                    last_ui = now
                time.sleep(poll_s)
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopped browser sync.[/]\n")
        finally:
            context.close()


def monitor_ot_clipboard(opp: Opportunity, interval: str, payout_pct: float) -> None:
    """Watch clipboard — copy price from OT when you want; no typing."""
    try:
        import pyperclip
    except ImportError:
        console.print("[red]pyperclip missing. Run: .venv/bin/pip install pyperclip[/]")
        return

    bucket = 15
    min_candles = 40
    builder = OtCandleBuilder(seconds=bucket)
    prev_live: float | None = None
    last_clip = ""

    console.print(
        Panel(
            f"[bold]CLIPBOARD SYNC · {opp.ot_name}[/]\n\n"
            f"Keep Olymp Trade open. Whenever the price updates (or every few seconds):\n"
            f"  1. Select the live price on OT\n"
            f"  2. Copy it (Ctrl+C / Cmd+C)\n"
            f"  3. Script detects the copy automatically — no pasting here\n\n"
            f"Tip: copy only when price changes. Ctrl+C in this terminal to stop.",
            border_style="cyan",
            title="Easier than typing",
        )
    )

    try:
        while True:
            try:
                clip = pyperclip.paste()
            except Exception:  # noqa: BLE001
                clip = ""
            if clip and clip != last_clip:
                px = _parse_ot_price(clip)
                if px is not None:
                    m = re.search(r"(\d+\.\d+)", clip.replace(",", ""))
                    raw_txt = m.group(1) if m else None
                    last = builder.last_price()
                    if last is None or abs(px - last) / max(last, 1e-12) < 0.25:
                        builder.add(px, raw=raw_txt)
                        last_clip = clip
                        live = _analyze_ot_builder(opp, builder, interval, payout_pct, min_candles)
                        if live is not None:
                            prev_live = _render_ot_signal(live, interval, prev_live)
                        console.print(
                            f"[green]copied OT {builder.display_price()}[/] · "
                            f"ticks={builder.tick_count} · candles={builder.candle_count}/{min_candles}"
                        )
            time.sleep(0.35)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped clipboard sync.[/]\n")


def monitor_ot_manual(opp: Opportunity, interval: str, payout_pct: float) -> None:
    """Legacy: type/paste prices manually."""
    bucket = 30
    min_candles = 40
    builder = OtCandleBuilder(seconds=bucket)
    prev_live: float | None = None
    console.print(
        Panel(
            f"Manual sync for {opp.ot_name}. Type price + Enter. "
            f"[bold]q[/]=quit.",
            border_style="yellow",
        )
    )
    try:
        while True:
            raw = input(f"OT price (ticks={builder.tick_count}): ").strip()
            if raw.lower() in {"q", "quit", "exit"}:
                return
            px = _parse_ot_price(raw)
            if px is None:
                console.print("[red]Invalid price[/]")
                continue
            m = re.search(r"(\d+\.\d+)", raw.replace(",", ""))
            builder.add(px, raw=m.group(1) if m else None)
            live = _analyze_ot_builder(opp, builder, interval, payout_pct, min_candles)
            if live is not None:
                prev_live = _render_ot_signal(live, interval, prev_live)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped manual sync.[/]\n")


def _list_x11_window_titles() -> list[str]:
    """Read all window titles from the desktop (does NOT control the browser)."""
    try:
        from Xlib import X, display
    except ImportError as exc:
        raise RuntimeError("python-xlib missing — pip install python-xlib") from exc

    d = display.Display()
    root = d.screen().root
    atom = d.intern_atom("_NET_CLIENT_LIST")
    prop = root.get_full_property(atom, X.AnyPropertyType)
    if not prop:
        atom = d.intern_atom("_NET_CLIENT_LIST_STACKING")
        prop = root.get_full_property(atom, X.AnyPropertyType)
    if not prop:
        return []

    titles: list[str] = []
    utf8 = d.intern_atom("UTF8_STRING")
    net_name = d.intern_atom("_NET_WM_NAME")
    for wid in prop.value:
        try:
            win = d.create_resource_object("window", wid)
            name_prop = win.get_full_property(net_name, utf8)
            if name_prop and name_prop.value:
                raw = name_prop.value
                title = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
            else:
                title = win.get_wm_name() or ""
            if title:
                titles.append(title)
        except Exception:  # noqa: BLE001
            continue
    return titles


def _price_from_ot_windows(
    ot_name: str,
    hint_price: float | None = None,
) -> tuple[float | None, str, str | None]:
    """
    Find Olymp Trade tab title like '1.35818 GBP/USD OTC' among open windows.
    Zero interaction with the page — cannot freeze Chromium.
    Returns (price, note, raw_digit_text).
    """
    needle = ot_name.lower().replace(" ", "")
    titles = _list_x11_window_titles()
    matches: list[tuple[float, str, str]] = []
    for title in titles:
        compact = title.lower().replace(" ", "")
        if "olymp" not in compact and "otc" not in compact and needle not in compact:
            continue
        if needle not in compact and "otc" not in compact:
            continue
        px, raw = _price_from_tab_title(title, hint_price=hint_price)
        if px is None:
            px, raw = _price_from_tab_title(title, hint_price=None)
        if px is not None and raw is not None:
            matches.append((px, title, raw))

    if not matches:
        # broader: any title that parses as FX price + contains OTC
        for title in titles:
            if "otc" not in title.lower():
                continue
            px, raw = _price_from_tab_title(title, hint_price=hint_price)
            if px is not None and raw is not None:
                matches.append((px, title, raw))

    if not matches:
        sample = ", ".join(t[:40] for t in titles[:5]) or "(no windows visible to script)"
        return None, f"no OT window · seen: {sample}", None

    # Prefer titles that include the exact asset name
    exact = [m for m in matches if ot_name.lower() in m[1].lower()]
    pick = (exact or matches)[0]
    return pick[0], f"window · {pick[1][:56]}", pick[2]


def monitor_ot_window_title(opp: Opportunity, interval: str, payout_pct: float) -> None:
    """Recommended: read price from your normal browser window title — no freeze."""
    bucket = 10
    min_candles = 40
    builder = OtCandleBuilder(seconds=bucket)
    prev_live: float | None = None
    poll_s = 2.0
    ui_every = 3.0

    console.print(
        Panel(
            f"[bold]WINDOW-TITLE SYNC · {opp.ot_name}[/]  (recommended)\n\n"
            f"Uses [bold]your normal Chrome/Firefox[/] — we never control the page,\n"
            f"so Olymp Trade should keep updating like on your phone.\n\n"
            f"[bold]You do:[/]\n"
            f"  1. Open Olymp Trade in [bold]your normal browser[/] (not Playwright)\n"
            f"  2. Fixed Time → [cyan]{opp.ot_name}[/]\n"
            f"  3. Keep that tab focused so the title looks like:\n"
            f"       [bold]1.35818 {opp.ot_name}[/]\n"
            f"  4. Leave it running — we only read the window title every {poll_s:.0f}s\n\n"
            f"[dim]Close the old Playwright Chromium window if it is still open.[/]",
            border_style="green",
            title="Best approach — no browser freeze",
        )
    )
    input("Press Enter when OT is open in your normal browser… ")

    hint_price: float | None = None
    try:
        hint_price = fetch_yahoo_ticker(opp.pair)
        console.print(f"[dim]Yahoo hint: {format_price(hint_price)}[/]")
    except Exception:  # noqa: BLE001
        hint_price = opp.live_price if opp.live_price > 0 else None

    last_ui = 0.0
    prev_tick: float | None = None
    no_read_streak = 0
    last_note = ""
    try:
        while True:
            try:
                px, note, raw = _price_from_ot_windows(opp.ot_name, hint_price=hint_price)
            except Exception as exc:  # noqa: BLE001
                px, note, raw = None, f"x11 error: {exc}", None
            last_note = note
            status = "ok"
            if px is not None:
                if hint_price and abs(px - hint_price) / hint_price > 0.12:
                    status = "far_from_hint"
                else:
                    last = builder.last_price()
                    if last is None or abs(px - last) / last < 0.08:
                        builder.add(px, raw=raw)
                        hint_price = px if hint_price is None else (0.7 * hint_price + 0.3 * px)
                        no_read_streak = 0
                    else:
                        status = "outlier_ignored"
            else:
                status = "no_price_found"
                no_read_streak += 1

            now = time.time()
            if now - last_ui >= ui_every:
                live = _analyze_ot_builder(opp, builder, interval, payout_pct, min_candles)
                cur = builder.last_price()
                chg = ""
                if cur is not None and prev_tick is not None and prev_tick > 0:
                    delta = cur - prev_tick
                    arrow = "▲" if delta >= 0 else "▼"
                    chg = f"  {arrow} {delta:+.6g}"
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")

                if live is not None and live.qualifies and builder.candle_count >= min_candles:
                    prev_live = _render_ot_signal(live, interval, prev_live)
                else:
                    if status == "no_price_found":
                        detail = (
                            f"[red]No matching OT window title[/] (x{no_read_streak})\n"
                            f"  Make the tab title: [bold]1.35818 {opp.ot_name}[/]\n"
                            f"  {last_note}"
                        )
                    elif status == "far_from_hint":
                        detail = (
                            f"[yellow]Ignored[/] "
                            f"{format_price(px, raw=raw) if px else '—'} vs hint "
                            f"{format_price(hint_price) if hint_price else '—'}\n  {last_note}"
                        )
                    else:
                        detail = (
                            f"  Asset        [cyan]{opp.ot_name}[/]\n"
                            f"  OT price     [bold green]{builder.display_price()}[/]{chg}\n"
                            f"  Yahoo hint   {format_price(hint_price) if hint_price else '—'}\n"
                            f"  Read from    {last_note}\n"
                            f"  Updated      {ts}\n"
                            f"  Progress     ticks [bold]{builder.tick_count}[/] · "
                            f"candles [bold]{builder.candle_count}[/]/{min_candles}\n\n"
                            f"  [green]Safe mode[/]: not controlling the browser (no freeze)."
                        )
                    console.clear()
                    console.print(
                        Panel(
                            f"[bold]COLLECTING OT PRICES[/]\n\n{detail}\n\n"
                            f"[dim]Signals at {min_candles} candles · Ctrl+C stop[/]",
                            border_style="green",
                            title=f"Window sync · {opp.ot_name}",
                            box=box.HEAVY,
                        )
                    )
                    if cur is not None and status == "ok":
                        prev_tick = cur
                last_ui = now
            time.sleep(poll_s)
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped window-title sync.[/]\n")


def _ensure_ot_access_token(*, quiet: bool = False) -> str | None:
    """Load or capture Olymp Trade access_token for WebSocket ticks.

    After the first confirmation, later calls (sideways auto-rotate) reuse
    silently — no “Use this saved token?” prompt.
    """
    global _OT_TOKEN_CONFIRMED
    from ot_ws_feed import (
        clear_token,
        extract_token_from_playwright_profile,
        is_token_expired,
        load_token,
        save_token,
        token_exp_unix,
    )

    if quiet and _OT_TOKEN_CONFIRMED:
        if is_token_expired(_OT_TOKEN_CONFIRMED):
            console.print(
                "[yellow]Confirmed token expired mid-session — need fresh access_token[/]"
            )
            clear_token()
            _OT_TOKEN_CONFIRMED = None
        else:
            console.print(
                f"[dim]Reusing confirmed token ({_OT_TOKEN_CONFIRMED[:6]}…) "
                f"— no prompt (auto-rotate)[/]"
            )
            return _OT_TOKEN_CONFIRMED

    tok = load_token()
    if tok and is_token_expired(tok):
        exp = token_exp_unix(tok)
        age = " (JWT exp passed)" if exp else ""
        console.print(
            f"[yellow]Saved access_token is expired{age} — "
            f"need a fresh one from olymptrade.com[/]"
        )
        clear_token()
        _OT_TOKEN_CONFIRMED = None
        tok = None

    if tok:
        if quiet or _OT_TOKEN_CONFIRMED == tok:
            _OT_TOKEN_CONFIRMED = tok
            console.print(
                f"[dim]Reusing saved token ({tok[:6]}…) — no prompt[/]"
            )
            return tok
        console.print(f"[dim]Using saved token from .ot_access_token ({tok[:6]}…)[/]")
        if ask_yes_no("Use this saved token?", default=True):
            _OT_TOKEN_CONFIRMED = tok
            return tok

    console.print(
        Panel(
            "[bold]Get OT access_token (one-time, then reused)[/]\n\n"
            "This talks to Olymp’s price WebSocket — [green]no chart UI[/], so freezes don’t matter.\n\n"
            "[bold]Easiest:[/]\n"
            "  1. In Firefox on olymptrade.com → press [bold]F12[/] → [bold]Network[/]\n"
            "  2. Filter [bold]WS[/] (WebSocket)\n"
            "  3. Click a socket to [cyan]ws.olymptrade.com[/] or [cyan]/ds/v6[/]\n"
            "  4. Headers → Cookie → copy value of [bold]access_token=[/]…\n"
            "  5. Paste below\n\n"
            "Or try auto-extract from the old Playwright Chromium profile.",
            border_style="green",
            title="WebSocket sync setup",
        )
    )
    if ask_yes_no("Try auto-extract token from Playwright profile?", default=True):
        extracted = extract_token_from_playwright_profile()
        if extracted:
            save_token(extracted)
            console.print("[green]Token saved from Playwright profile.[/]")
            _OT_TOKEN_CONFIRMED = extracted
            return extracted
        console.print("[yellow]No access_token cookie found in Playwright profile.[/]")

    pasted = input("Paste access_token (or Enter to cancel): ").strip()
    # Allow pasting full Cookie header fragment
    m = re.search(r"access_token=([^;\s]+)", pasted)
    if m:
        pasted = m.group(1)
    if not pasted or len(pasted) < 10:
        console.print("[red]No token — cannot start WebSocket sync.[/]")
        return None
    save_token(pasted)
    console.print("[green]Token saved to .ot_access_token[/]")
    _OT_TOKEN_CONFIRMED = pasted
    return pasted


def _ask_demo_auto_trader(token: str, *, quiet: bool = False) -> DemoAutoTrader | None:
    """Opt-in DEMO-only auto taps for unattended accuracy tests."""
    global _DEMO_PREFS

    th = POLICY.thresholds()
    if _DEMO_PREFS and _DEMO_PREFS.get("enabled"):
        amount = float(_DEMO_PREFS["amount"])
        max_trades = int(_DEMO_PREFS["max_trades"])
        console.print(
            f"[dim]Reusing DEMO prefs · stake={amount} · max={max_trades} "
            f"(pair rotate — no re-confirm)[/]"
        )
    elif quiet and _DEMO_PREFS and not _DEMO_PREFS.get("enabled"):
        return None
    else:
        console.print(
            Panel(
                "[bold]DEMO auto-trade[/] (optional)\n\n"
                "When a qualified UP/DOWN appears, place the Fixed Time deal on your\n"
                "[green]DEMO[/] account automatically (no mobile tap).\n\n"
                "[bold red]Real account is never used[/] — group is hardcoded to demo.\n"
                "Sideways markets auto-rotate to a new pair; 2 losses harden filters.\n\n"
                f"[bold]Logs:[/] [cyan]ft_signal_journal.csv[/] · "
                f"[cyan]{AUTO_LOG_PATH.name}[/]\n\n"
                f"[bold]Accuracy goals:[/]\n"
                f"  · Breakeven ~{GOALS.breakeven_wr:.0f}% · baseline OT "
                f"{GOALS.baseline_ot_wr:.0f}% · target [green]{GOALS.target_wr:.0f}%[/]\n"
                f"  · FT 1m model [{th.label}]: ADX≥{th.min_adx:.0f}, "
                f"|chg|≥{th.min_abs_chg}%, gap≥{th.min_gap_s:.0f}s, "
                f"Stoch={'required' if th.require_stoch else 'bonus'}, "
                f"same-dir max {th.max_same_dir}",
                border_style="yellow",
                title="Unattended demo testing",
            )
        )
        if not ask_yes_no("Enable DEMO auto-trade?", default=False):
            _DEMO_PREFS = {"enabled": False}
            return None
        conf = input("Type DEMO to confirm (real account will NEVER be used): ").strip()
        if conf != "DEMO":
            console.print("[yellow]Auto-trade not enabled.[/]")
            _DEMO_PREFS = {"enabled": False}
            return None
        raw_amt = input("Demo stake amount (default 1): ").strip() or "1"
        raw_max = input("Max auto trades this session (default 30): ").strip() or "30"
        try:
            amount = float(raw_amt)
        except ValueError:
            amount = 1.0
        try:
            max_trades = int(raw_max)
        except ValueError:
            max_trades = 30
        amount = max(0.1, min(5.0, amount))
        max_trades = max(1, min(200, max_trades))
        _DEMO_PREFS = {
            "enabled": True,
            "amount": amount,
            "max_trades": max_trades,
            "trades_sent_total": 0,
        }

    if _DEMO_PREFS and not _DEMO_PREFS.get("enabled"):
        return None
    amount = float(_DEMO_PREFS["amount"])
    max_trades = int(_DEMO_PREFS["max_trades"])
    already = int(_DEMO_PREFS.get("trades_sent_total") or 0)
    remaining = max_trades - already
    if remaining <= 0:
        console.print(
            f"[yellow]Demo max trades already reached "
            f"({already}/{max_trades}) — auto-trade off.[/]"
        )
        return None

    def on_result(jid: str, result: str, tid: str, detail: dict | None = None) -> None:
        detail = detail or {}
        JOURNAL.mark_result(
            jid,
            result,
            note=f"ot_deal={tid}",
            curs_open=detail.get("curs_open"),
            curs_close=detail.get("curs_close"),
            balance_change=detail.get("balance_change"),
        )
        # Learn pair W/L for rotate + score nudge
        try:
            from ft_memory import MEMORY

            # Resolve ticker from journal row if possible
            ticker = ""
            for row in JOURNAL._load():
                if row.get("id") == jid:
                    ticker = row.get("ticker") or ""
                    break
            mem_note = MEMORY.record(ticker, result)
        except Exception:  # noqa: BLE001
            mem_note = None
        note = POLICY.on_trade_result(result)
        move = ""
        try:
            o, c = detail.get("curs_open"), detail.get("curs_close")
            if o is not None and c is not None and float(o):
                mv = (float(c) - float(o)) / float(o) * 100.0
                move = f" · OT move {mv:+.4f}%"
        except (TypeError, ValueError):
            pass
        console.print(
            f"[cyan]Journal #{jid} auto-result:[/] [bold]{result}[/]{move}"
        )
        if mem_note:
            console.print(f"[yellow]{mem_note}[/]")
            auto_log("pair_memory", note=mem_note)
        if note:
            console.print(f"[bold yellow]{note}[/]")
            auto_log("policy_change", note=note, **POLICY.thresholds().__dict__)
        # Quick insight after every settle
        try:
            from ft_insights import recent_lessons_line

            console.print(f"[dim]{recent_lessons_line(25)}[/]")
        except Exception:  # noqa: BLE001
            pass

    def on_late_place(jid: str, tid: str, msg: str) -> None:
        JOURNAL.mark_auto(jid, note=f"late_confirm {msg}")
        console.print(f"[green]Late DEMO confirm[/] journal #{jid}: {msg}")

    trader = DemoAutoTrader(
        token,
        amount=amount,
        max_trades=remaining,
        on_result=on_result,
        on_late_place=on_late_place,
        on_status=lambda m: console.print(f"[dim]{m}[/]"),
    )
    trader.start()
    for _ in range(80):
        if trader.demo_account_id is not None:
            break
        time.sleep(0.1)
    if trader.demo_account_id is None:
        console.print(
            "[red]Could not find DEMO account_id — auto-trade off. "
            "Check token / try again.[/]"
        )
        trader.stop()
        return None
    auto_log(
        "session_start",
        amount=amount,
        max_trades=max_trades,
        demo_account_id=trader.demo_account_id,
        journal_session=JOURNAL.session_id,
        policy=POLICY.thresholds().label,
    )
    console.print(
        f"[green]DEMO auto-trade ON[/] · stake={amount} · "
        f"remaining={remaining}/{max_trades} · "
        f"account_id={trader.demo_account_id}\n"
        f"[dim]Logging → {AUTO_LOG_PATH.name} + {JOURNAL.path.name}[/]\n"
        f"[cyan]{goals_banner()}[/]"
    )
    return trader


def _opportunity_side(o: Opportunity | None) -> str:
    """UP / DOWN lean from setup lane or action (empty if unknown)."""
    if o is None:
        return ""
    sid = (o.setup_id or "").lower()
    act = (o.action or "").upper()
    if "up_pullback" in sid or "up_reclaim" in sid or act == "UP":
        return "UP"
    if sid == "trend_pullback" or "down" in sid or act == "DOWN":
        return "DOWN"
    return ""


def pick_rotate_pair(
    current: Opportunity,
    interval: str,
    payout_pct: float,
    *,
    exclude: set[str] | None = None,
    prefer_side: str = "",
) -> Opportunity | None:
    """Pick next watchlist pair for sideways auto-rotate (skip recent)."""
    POLICY.remember_ticker(current.ticker)
    skip = set(POLICY.recent_tickers) | {current.ticker}
    if exclude:
        skip |= {(t or "").upper() for t in exclude if t}
    token = _OT_TOKEN_CONFIRMED or _ensure_ot_access_token(quiet=True)
    wl = active_watchlist(
        token,
        min_payout_pct=MIN_MARKET_PAYOUT_PCT,
    )
    try:
        from ft_memory import MEMORY

        cold = {w[1] for w in wl if MEMORY.is_avoided(w[1])}
        skip |= cold
    except Exception:  # noqa: BLE001
        MEMORY = None  # type: ignore
    candidates = [w for w in wl if w[1] not in skip]
    if not candidates:
        hard = {(current.ticker or "").upper()} | {
            (t or "").upper() for t in (exclude or set()) if t
        }
        candidates = [w for w in wl if (w[1] or "").upper() not in hard]
    if not candidates:
        return None

    # Prefer historically warmer pairs when choosing among equals
    if MEMORY is not None:
        candidates = sorted(
            candidates,
            key=lambda w: MEMORY.rotate_penalty(w[1]),
        )

    # Rank rotate targets from OT 1m history (same OTC feed)
    from ot_ws_feed import fetch_watchlist_histories

    scored: list[Opportunity] = []
    if token:
        jobs = [
            (ticker, aliases_for_asset(ticker, ot_name))
            for name, ticker, pair, ot_name in candidates[:16]
        ]
        try:
            histories = fetch_watchlist_histories(
                token,
                jobs,
                per_pair_timeout_s=3.5,
                history_pages=2,
                on_status=None,
            )
            for name, ticker, pair, ot_name in candidates[:16]:
                rows = histories.get(ticker) or []
                if len(rows) < 8:
                    continue
                df = _hist_rows_to_df(rows)
                o = analyze(
                    name,
                    ticker,
                    pair or ticker,
                    ot_name,
                    df,
                    "1m",
                    payout_for_asset(ticker, ot_name, payout_pct),
                    price_source="Olymp Trade OTC (history)",
                    live_override=float(df["Close"].iloc[-1]),
                    ot_candles=len(df),
                )
                scored.append(o)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[dim]OT rotate scan skipped: {exc}[/]")

    if scored:
        scored = prefer_right_regime(
            scored,
            missing_of=lambda o: o.block_tags or o.hard_blocks,
        )
        want = (prefer_side or "").upper()

        def _rot_key(o: Opportunity) -> tuple:
            pen = 0.0
            try:
                from ft_memory import MEMORY as _M

                pen = _M.rotate_penalty(o.ticker)
            except Exception:  # noqa: BLE001
                pass
            side = _opportunity_side(o)
            side_rank = 0 if (want and side == want) else (1 if want else 0)
            return (
                side_rank,
                *proximity_key(
                    o.block_tags or o.hard_blocks,
                    quality=float(o.quality),
                    adx=float(o.adx),
                    rotate_penalty=pen,
                ),
            )

        scored.sort(key=_rot_key)
        pick = scored[0]
        mb = miss_breakdown(pick.block_tags or pick.hard_blocks)
        side_note = ""
        if want:
            got = _opportunity_side(pick)
            side_note = f" · prefer {want}" + (f"→{got}" if got else "")
        console.print(
            f"[cyan]Rotate proximity pick:[/] {pick.ot_name} "
            f"(struct={mb.structural} trig={mb.trigger} · "
            f"q={pick.quality:.2f} · ADX {pick.adx:.0f}{side_note})"
        )
        return make_ot_practice_stub(
            pick.name,
            pick.ticker,
            pick.pair or pick.ticker,
            pick.ot_name,
            payout_for_asset(pick.ticker, pick.ot_name, payout_pct),
        )

    name, ticker, pair, ot_name = candidates[0]
    console.print(f"[cyan]Rotate watchlist pick:[/] {ot_name}")
    return make_ot_practice_stub(
        name,
        ticker,
        pair or ticker,
        ot_name,
        payout_for_asset(ticker, ot_name, payout_pct),
    )


def pick_second_focus(
    primary: Opportunity,
    interval: str,
    payout_pct: float,
) -> Opportunity | None:
    """Second dual-focus pair — never same ticker; prefer opposite side lean."""
    primary_side = _opportunity_side(primary)
    prefer = "UP" if primary_side == "DOWN" else ("DOWN" if primary_side == "UP" else "")
    return pick_rotate_pair(
        primary,
        interval,
        payout_pct,
        exclude={(primary.ticker or "").upper()},
        prefer_side=prefer,
    )


def dual_focus_blacklist(*opps: Opportunity | None) -> set[str]:
    """Tickers currently held by any focus lane — peers may not pick these."""
    out: set[str] = set()
    for o in opps:
        if o is None:
            continue
        t = (o.ticker or "").upper()
        if t:
            out.add(t)
    return out


def monitor_ot_websocket_dual(
    focus_a: Opportunity,
    focus_b: Opportunity,
    interval: str,
    payout_pct: float,
    *,
    auto_rotate: bool = True,
    quiet_auth: bool = False,
    fresh_lanes: tuple[str, ...] = ("A", "B"),
) -> str:
    """
    Dual focus: one WebSocket feed, two independent seats.

    Seats hot-swap in place — when A rescans, B keeps ticking and can still
    place. Peer reseats wait DUAL_PEER_SWAP_COOLDOWN_S after the other seat
    changes so both do not rebuild at once.

    Returns "done" on Ctrl+C / stop (normal). Legacy rescan:* only if hot-swap
    cannot run.
    """
    import asyncio

    from ot_ws_feed import _pair_matches, run_tick_stream

    global _DEMO_TRADER, _AUTO_OT_PAIR

    token = _ensure_ot_access_token(quiet=quiet_auth)
    if not token:
        return "done"

    for lane_key in fresh_lanes:
        if lane_key in {"A", "B"}:
            POLICY.reset_for_new_pair(lane_key)

    lanes: dict[str, dict] = {}

    def _new_lane(opp: Opportunity) -> dict:
        aliases = aliases_for_asset(opp.ticker, opp.ot_name)
        return {
            "opp": opp,
            "aliases": aliases,
            "wanted": set(aliases),
            "builder": OtCandleBuilder(seconds=10),
            "prev_live": None,
            "prev_tick": None,
            "stream_start": 0.0,
            "last_change_ts": 0.0,
            "last_frame_ts": 0.0,
            "last_seen_price": None,
            "change_count": 0,
            "warmed": False,
            "hist_n": 0,
        }

    for key, opp in (("A", focus_a), ("B", focus_b)):
        lanes[key] = _new_lane(opp)
        POLICY.remember_ticker(opp.ticker)

    def _lane_alias_bag(lane: dict) -> list[str]:
        aliases = list(lane["aliases"])
        aliases.sort(key=lambda a: (0 if "OTC" in str(a).upper() else 1))
        return aliases

    all_aliases = list(
        dict.fromkeys(_lane_alias_bag(lanes["A"]) + _lane_alias_bag(lanes["B"]))
    )
    focus_ctl: dict = {
        "aliases": all_aliases,
        "wanted": set(all_aliases),
    }
    _AUTO_OT_PAIR = all_aliases[0] if all_aliases else ""
    if _DEMO_TRADER is not None and getattr(_DEMO_TRADER, "demo_account_id", None):
        console.print(
            "[dim]Reusing DEMO trader across dual session "
            f"(account_id={_DEMO_TRADER.demo_account_id})[/]"
        )
    else:
        _DEMO_TRADER = _ask_demo_auto_trader(token, quiet=quiet_auth)

    from ft_eval import MIN_FT_1M_BARS

    min_candles = MIN_FT_1M_BARS if interval == "1m" else 40
    last_ui = 0.0
    ui_every = 1.0
    status_line = "starting…"
    exit_reason = "done"
    JOURNAL.new_session()

    swap_state: dict = {
        "in_flight": set(),
        "last_swap_ts": 0.0,
        "last_swap_lane": "",
        "deferred": {},  # lane -> reason
        "tasks": set(),
    }

    console.print(
        Panel(
            f"[bold]DUAL FOCUS · {focus_a.ot_name} + {focus_b.ot_name}[/]\n\n"
            f"Independent seats on one feed · [green]hot-swap[/] (peer keeps "
            f"ticking + placing).\n"
            f"Min seat hold [cyan]{DUAL_MIN_SEAT_HOLD_S:.0f}s[/] before hunt rotate · "
            f"peer gap [cyan]{DUAL_PEER_SWAP_COOLDOWN_S:.0f}s[/].\n"
            f"Setup lanes: [cyan]{', '.join(sorted(LIVE_SETUP_LANES))}[/]\n"
            f"Mutual blacklist while held: "
            f"[cyan]{', '.join(sorted(dual_focus_blacklist(focus_a, focus_b)))}[/]\n"
            f"Aliases: [dim]{', '.join(all_aliases)}[/]\n\n"
            f"[dim]Ctrl+C stop[/]",
            border_style="green",
            title="Dual focus FT hunter",
        )
    )

    def _lane_for_pair(pair: str) -> str | None:
        for key, lane in lanes.items():
            if _pair_matches(pair, lane["wanted"]):
                return key
        return None

    def _rebuild_focus_bag() -> None:
        nonlocal all_aliases
        rebuilt = list(
            dict.fromkeys(_lane_alias_bag(lanes["A"]) + _lane_alias_bag(lanes["B"]))
        )
        focus_ctl["aliases"][:] = rebuilt
        focus_ctl["wanted"].clear()
        focus_ctl["wanted"].update(rebuilt)
        all_aliases = rebuilt
        hub = focus_ctl.get("hub")
        if hub is not None:
            hub.request_resub()
        if rebuilt:
            globals()["_AUTO_OT_PAIR"] = rebuilt[0]

    def _peer_cooldown_left(for_lane: str) -> float:
        last_lane = swap_state["last_swap_lane"]
        last_ts = float(swap_state["last_swap_ts"] or 0.0)
        if not last_lane or last_lane == for_lane or last_ts <= 0:
            return 0.0
        left = DUAL_PEER_SWAP_COOLDOWN_S - (time.time() - last_ts)
        return max(0.0, left)

    def _apply_lane_swap(key: str, new_opp: Opportunity, reason: str) -> None:
        old = lanes[key]["opp"]
        peer_key = "B" if key == "A" else "A"
        POLICY.reset_for_new_pair(key)
        POLICY.remember_ticker(new_opp.ticker)
        lanes[key] = _new_lane(new_opp)
        _rebuild_focus_bag()
        swap_state["last_swap_ts"] = time.time()
        swap_state["last_swap_lane"] = key
        swap_state["deferred"].pop(key, None)
        # Fruitless hop counter is global — reset so dual does not advertise
        # hop-1600 and keep thinking the book is permanently dead.
        POLICY.rescan_streak = 0
        console.print(
            Panel(
                f"[bold green]HOT-SWAP {key}[/]\n"
                f"{old.ot_name} → [bold]{new_opp.ot_name}[/]\n"
                f"{reason}\n"
                f"Peer [cyan]{lanes[peer_key]['opp'].ot_name}[/] kept live "
                f"(no feed tear-down).\n"
                f"[dim]Min hold {DUAL_MIN_SEAT_HOLD_S:.0f}s · peer gap "
                f"{DUAL_PEER_SWAP_COOLDOWN_S:.0f}s[/]",
                border_style="green",
                title=f"Independent seat {key}",
            )
        )
        auto_log(
            "pair_hot_swap",
            lane=key,
            reason=reason,
            from_ot=old.ot_name,
            to_ot=new_opp.ot_name,
            peer=lanes[peer_key]["opp"].ot_name,
            cooldown_s=DUAL_PEER_SWAP_COOLDOWN_S,
        )

    async def _hot_swap_lane(key: str, reason: str) -> None:
        if key in swap_state["in_flight"]:
            return
        # Only one seat rebuilds at a time; the other stays live + can place.
        if swap_state["in_flight"]:
            swap_state["deferred"][key] = reason
            busy = next(iter(swap_state["in_flight"]))
            console.print(
                f"[yellow]Seat {key} rescan queued[/] — seat {busy} hot-swap "
                f"in progress; {key} keeps trading."
            )
            return
        left = _peer_cooldown_left(key)
        if left > 0:
            swap_state["deferred"][key] = reason
            console.print(
                f"[yellow]Seat {key} rescan deferred {left:.0f}s[/] "
                f"(peer {swap_state['last_swap_lane']} just swapped) — "
                f"seat keeps trading until then."
            )
            return
        swap_state["in_flight"].add(key)
        peer_key = "B" if key == "A" else "A"
        try:
            current = lanes[key]["opp"]
            peer = lanes[peer_key]["opp"]
            nxt = await asyncio.to_thread(
                lambda: pick_rotate_pair(
                    current,
                    interval,
                    payout_pct,
                    exclude=dual_focus_blacklist(peer),
                )
            )
            # Re-check cooldown: peer may have swapped while we scanned.
            left2 = _peer_cooldown_left(key)
            if left2 > 0:
                swap_state["deferred"][key] = reason
                console.print(
                    f"[yellow]Seat {key} scan ready but peer cooldown "
                    f"{left2:.0f}s left — defer apply, peer still live.[/]"
                )
                return
            if nxt is None:
                console.print(
                    f"[yellow]Hot-swap {key}: no alternate pair — keep "
                    f"{current.ot_name}[/]"
                )
                # Soft-reset idle so we don't spin-scan every second
                POLICY.reset_for_new_pair(key)
                return
            if (nxt.ticker or "").upper() == (current.ticker or "").upper():
                POLICY.reset_for_new_pair(key)
                return
            if (nxt.ticker or "").upper() == (peer.ticker or "").upper():
                console.print(
                    f"[yellow]Hot-swap {key}: pick collided with peer — skip[/]"
                )
                POLICY.reset_for_new_pair(key)
                return
            _apply_lane_swap(key, nxt, reason)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Hot-swap {key} failed:[/] {exc}")
            POLICY.reset_for_new_pair(key)
        finally:
            swap_state["in_flight"].discard(key)

    def _schedule_hot_swap(key: str, reason: str) -> None:
        if key in swap_state["in_flight"]:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            console.print(
                f"[yellow]No async loop for hot-swap {key} — "
                f"keeping seat (peer stays up).[/]"
            )
            return
        task = loop.create_task(_hot_swap_lane(key, reason))
        swap_state["tasks"].add(task)
        task.add_done_callback(lambda t: swap_state["tasks"].discard(t))

    def on_status(msg: str) -> None:
        nonlocal status_line
        status_line = msg
        console.print(f"[dim]{msg}[/]")

    def on_history(pair: str, candles: list[dict]) -> None:
        key = _lane_for_pair(pair)
        if key is None:
            return
        lane = lanes[key]
        n = lane["builder"].seed_1m_history(candles)
        if n >= min_candles:
            POLICY.mark_warmup_done(lane=key)
        if n > lane["hist_n"]:
            lane["hist_n"] = n
            ready = "READY" if n >= min_candles else f"need {min_candles}"
            console.print(
                f"[green]OT 1m history[/] lane {key} {pair}: [bold]{n}[/] bars ({ready})"
            )

    def on_tick(price: float, raw_txt: str, pair: str) -> None:
        nonlocal last_ui
        key = _lane_for_pair(pair)
        if key is None:
            return
        lane = lanes[key]
        builder = lane["builder"]
        now = time.time()
        if lane["stream_start"] == 0.0:
            lane["stream_start"] = now
        last = builder.last_price()
        if last is not None and abs(price - last) / max(last, 1e-12) >= 0.08:
            return
        price_changed = (
            lane["last_seen_price"] is None
            or abs(price - lane["last_seen_price"]) > 1e-12
        )
        heartbeat = lane["last_frame_ts"] == 0.0 or (now - lane["last_frame_ts"]) >= 2.0
        if price_changed or heartbeat or builder.tick_count == 0:
            builder.add(price, raw=raw_txt)
            lane["last_frame_ts"] = now
        if price_changed:
            lane["change_count"] += 1
            lane["last_change_ts"] = now
            lane["last_seen_price"] = price

        if now - last_ui < ui_every:
            return
        last_ui = now

        # Flush deferred peer rescans once cooldown clears (seat stayed live).
        if auto_rotate:
            for dk, dr in list(swap_state["deferred"].items()):
                if dk in swap_state["in_flight"]:
                    continue
                if _peer_cooldown_left(dk) > 0:
                    continue
                swap_state["deferred"].pop(dk, None)
                _schedule_hot_swap(dk, dr)

        panels: list[str] = []
        rotate_requests: list[tuple[str, str]] = []

        def _queue_rotate(k: str, why: str) -> None:
            if k in swap_state["in_flight"] or k in swap_state["deferred"]:
                return
            if any(r[0] == k for r in rotate_requests):
                return
            # Hard stalls (flat feed / no warmup) may leave early; idle hunt
            # must respect min hold or dual just thrash-swaps forever.
            hard = ("no price move" in why) or ("no warmup" in why)
            held = 0.0
            st = float(lanes[k].get("stream_start") or 0.0)
            if st > 0:
                held = now - st
            if not hard and held < DUAL_MIN_SEAT_HOLD_S:
                return
            rotate_requests.append((k, why))

        for k in ("A", "B"):
            ln = lanes[k]
            o = ln["opp"]
            b = ln["builder"]
            live = _analyze_ot_builder(o, b, interval, payout_pct, min_candles)
            bars_now = (
                len(b.to_ohlcv(60)) if interval == "1m" else b.candle_count
            )
            if bars_now >= min_candles:
                ln["warmed"] = True
                POLICY.mark_warmup_done(lane=k)

            if auto_rotate and ln["stream_start"]:
                no_move_s = (
                    (now - ln["last_change_ts"])
                    if ln["last_change_ts"]
                    else (now - ln["stream_start"])
                )
                collecting_s = now - ln["stream_start"]
                if ln["last_change_ts"] and no_move_s >= MAX_NO_MOVE_S:
                    _queue_rotate(k, f"lane {k}: no price move {no_move_s:.0f}s")
                elif not ln["warmed"] and collecting_s >= MAX_COLLECT_S:
                    _queue_rotate(k, f"lane {k}: no warmup after {collecting_s:.0f}s")

            if live is None or bars_now < min(8, min_candles):
                panels.append(
                    _dual_lane_status_block(
                        k,
                        o,
                        b,
                        live=None,
                        bars_now=bars_now,
                        min_candles=min_candles,
                        prev_live=ln.get("prev_live"),
                    )
                )
                continue

            prev_for_ui = ln.get("prev_live")
            if live.qualifies:
                ln["prev_live"] = _render_ot_signal(live, interval, prev_for_ui)
            missing = live.block_tags or live.hard_blocks
            budget, budget_why = POLICY.idle_budget_s(missing, lane=k)
            cool_left = _peer_cooldown_left(k)
            hold_note = budget_why
            if cool_left > 0 and k in swap_state.get("deferred", {}):
                hold_note = f"peer-cooldown {cool_left:.0f}s"
            elif k in swap_state["in_flight"]:
                hold_note = "hot-swap scanning…"
            panels.append(
                _dual_lane_status_block(
                    k,
                    o,
                    b,
                    live=live,
                    bars_now=bars_now,
                    min_candles=min_candles,
                    budget=budget,
                    budget_why=hold_note,
                    prev_live=prev_for_ui,
                )
            )
            if live.live_price:
                ln["prev_live"] = float(live.live_price)

            if bars_now >= min_candles and auto_rotate:
                why = POLICY.note_market(
                    adx=live.adx or None,
                    abs_chg=abs(live.change_pct),
                    qualifies=bool(live.qualifies),
                    candle_range_pct=b.recent_range_pct(30),
                    warming_entry=bool(live.warming_30s),
                    missing=live.block_tags or live.hard_blocks,
                    quality=live.quality,
                    lane=k,
                )
                if why:
                    _queue_rotate(k, f"lane {k}: {why}")

        a_name = lanes["A"]["opp"].ot_name
        b_name = lanes["B"]["opp"].ot_name
        console.print(
            Panel(
                "\n\n".join(panels)
                + f"\n\n[dim]{status_line} · {POLICY.taps_last_hour()}/hr · "
                f"L={POLICY.loss_streak} · A={a_name} · B={b_name} · "
                f"hot-swap · peer-gap {DUAL_PEER_SWAP_COOLDOWN_S:.0f}s[/]",
                border_style="cyan",
                title="Dual focus · independent seats",
            )
        )

        for rk, rwhy in rotate_requests:
            _schedule_hot_swap(rk, rwhy)

    console.print("[green]Connecting dual-focus WebSocket…[/]\n")
    try:
        run_tick_stream(
            token,
            all_aliases,
            on_tick,
            on_status=on_status,
            on_history=on_history,
            focus_ctl=focus_ctl,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped dual-focus WebSocket sync.[/]\n")
        exit_reason = "done"

    if _DEMO_TRADER is not None:
        sent = _DEMO_TRADER.trades_sent
        console.print(
            f"[dim]Stopping demo trader · sent {sent} auto taps this dual window[/]"
        )
        if _DEMO_PREFS and _DEMO_PREFS.get("enabled") and sent:
            _DEMO_PREFS["trades_sent_total"] = int(
                _DEMO_PREFS.get("trades_sent_total") or 0
            ) + sent
        auto_log(
            "session_end",
            trades_sent=sent,
            dual=True,
            focus_a=lanes["A"]["opp"].ot_name,
            focus_b=lanes["B"]["opp"].ot_name,
            exit_reason=exit_reason,
            journal_session=JOURNAL.session_id,
        )
        _DEMO_TRADER.stop()
        _DEMO_TRADER = None

    return exit_reason


def monitor_ot_websocket(
    opp: Opportunity,
    interval: str,
    payout_pct: float,
    *,
    auto_rotate: bool = True,
    quiet_auth: bool = False,
) -> str:
    """
    Stream OT prices over WebSocket — no browser chart required.
    Returns "rescan" to rotate pair, "done" on normal/Ctrl+C stop.

    quiet_auth=True skips token / DEMO confirm prompts (pair auto-rotate).
    """
    from ot_ws_feed import run_tick_stream

    global _DEMO_TRADER, _AUTO_OT_PAIR

    token = _ensure_ot_access_token(quiet=quiet_auth)
    if not token:
        return "done"

    aliases = aliases_for_asset(opp.ticker, opp.ot_name)
    _AUTO_OT_PAIR = aliases[0] if aliases else f"{opp.ticker}_OTC"
    POLICY.reset_for_new_pair()
    POLICY.remember_ticker(opp.ticker)
    _DEMO_TRADER = _ask_demo_auto_trader(token, quiet=quiet_auth)
    # Keep fine ticks; FT 1m eval resamples to true 1-minute OHLC
    from ft_eval import MIN_FT_1M_BARS

    bucket = 10
    min_candles = MIN_FT_1M_BARS if interval == "1m" else 40
    builder = OtCandleBuilder(seconds=bucket)
    prev_live: float | None = None
    last_ui = 0.0
    ui_every = 1.0
    prev_tick: float | None = None
    status_line = "starting…"
    lock_ticks = 0
    last_frame_ts = 0.0
    last_change_ts = 0.0
    change_count = 0
    last_seen_price: float | None = None
    frame_times: list[float] = []
    exit_reason = "done"
    rescan_reason: str | None = None
    stream_start = 0.0
    warmed = False
    th0 = POLICY.thresholds()

    JOURNAL.new_session()
    try:
        from ft_memory import MEMORY
        from ft_insights import recent_lessons_line

        mem_line = MEMORY.banner()
        insight_line = recent_lessons_line(30)
    except Exception:  # noqa: BLE001
        mem_line = "pair-memory: —"
        insight_line = "insights: —"
    console.print(
        Panel(
            f"[bold]WEBSOCKET SYNC · {opp.ot_name}[/]\n\n"
            f"Streaming ticks from Olymp Trade + [bold]1m history seed[/] "
            f"(~180m OHLC via e:10 paged ×3 — same depth as session sim).\n"
            f"Pairs tried: [cyan]{', '.join(aliases)}[/]\n\n"
            f"[bold]FT eval:[/] [cyan]{len(LIVE_SETUP_LANES)} setup lane(s) live[/] · "
            f"{', '.join(sorted(LIVE_SETUP_LANES))}\n"
            f"[bold]Balance:[/] "
            f"{profile_banner(pace_score=th0.min_score).split(chr(10))[0]}\n"
            f"[bold]Adaptive:[/] [{th0.label}] gap≥{th0.min_gap_s:.0f}s · "
            f"3-loss pause only (no score hardening)\n"
            f"[bold]Hunter:[/] idle {POLICY.dead_rescan_s:.0f}s (wrong regime) / "
            f"{POLICY.idle_rescan_s:.0f}s base / "
            f"up to {POLICY.max_idle_rescan_s:.0f}s (near-miss) · "
            f"sideways≥{POLICY.sideways_hold_s:.0f}s → fresh OT shortlist · "
            f"grace {POLICY.rotate_grace_s:.0f}s · "
            f"{POLICY.pace_note()}\n"
            f"[bold]Intelligence:[/] {mem_line}\n"
            f"[dim]{insight_line}[/]\n"
            f"[bold]Journal:[/] [cyan]ft_signal_journal.csv[/] · "
            f"goal target {GOALS.target_wr:.0f}% · "
            f"analyze: [cyan].venv/bin/python ft_insights.py[/]\n\n"
            f"[dim]Ctrl+C to stop · unofficial session socket · demo[/]",
            border_style="green",
            title="Soft-score FT · opportunity hunter",
        )
    )

    def on_status(msg: str) -> None:
        nonlocal status_line
        status_line = msg
        console.print(f"[dim]{msg}[/]")

    hist_announced = {"n": 0}

    def on_history(pair: str, candles: list[dict]) -> None:
        n = builder.seed_1m_history(candles)
        if n >= min_candles:
            POLICY.mark_warmup_done()
        # Announce only when bar count grows (avoid spam on handoffs)
        if n > hist_announced["n"]:
            hist_announced["n"] = n
            ready = "READY" if n >= min_candles else f"need {min_candles}"
            console.print(
                f"[green]OT 1m history[/] {pair}: [bold]{n}[/] closed bars "
                f"({ready}) — same OTC feed, no Yahoo"
            )

    def on_tick(price: float, raw_txt: str, pair: str) -> None:
        nonlocal prev_live, last_ui, prev_tick, lock_ticks, status_line
        nonlocal last_frame_ts, last_change_ts, change_count, last_seen_price
        nonlocal rescan_reason, stream_start, warmed
        now = time.time()
        if stream_start == 0.0:
            stream_start = now
        last = builder.last_price()
        if last is not None and abs(price - last) / max(last, 1e-12) >= 0.08:
            return  # outlier

        price_changed = last_seen_price is None or abs(price - last_seen_price) > 1e-12
        # Always record frames; only advance candle builder on change OR every ~2s heartbeat
        heartbeat = last_frame_ts == 0.0 or (now - last_frame_ts) >= 2.0
        if price_changed or heartbeat:
            builder.add(price, raw=raw_txt)
        lock_ticks += 1
        last_frame_ts = now
        frame_times.append(now)
        # keep ~60s of frame timestamps for rate
        frame_times[:] = [t for t in frame_times if now - t <= 60.0]
        if price_changed:
            change_count += 1
            last_change_ts = now
            last_seen_price = price

        # Hard stall guard — runs every tick, before UI throttle, independent of
        # warmup. A flat or stuck pair must not hold the session hostage.
        if auto_rotate:
            no_move_s = (now - last_change_ts) if last_change_ts else (now - stream_start)
            collecting_s = now - stream_start
            stall_reason = None
            if last_change_ts and no_move_s >= MAX_NO_MOVE_S:
                stall_reason = f"no price move {no_move_s:.0f}s (dead pair)"
            elif not warmed and collecting_s >= MAX_COLLECT_S:
                stall_reason = (
                    f"no warmup after {collecting_s:.0f}s (stuck collecting)"
                )
            if stall_reason:
                rescan_reason = stall_reason
                console.print(
                    Panel(
                        f"[bold yellow]AUTO-ROTATE (stall guard)[/]\n{stall_reason}\n\n"
                        f"Leaving [cyan]{opp.ot_name}[/] — not burning more time here…",
                        border_style="yellow",
                        title="Stalled pair",
                    )
                )
                auto_log(
                    "pair_rescan",
                    reason=stall_reason,
                    ot_name=opp.ot_name,
                    ticker=opp.ticker,
                )
                raise PairRescan(stall_reason)

        if now - last_ui < ui_every:
            return
        last_ui = now
        live = _analyze_ot_builder(opp, builder, interval, payout_pct, min_candles)
        cur = builder.last_price()
        age_frame = now - last_frame_ts if last_frame_ts else 0.0
        age_change = (now - last_change_ts) if last_change_ts else float("inf")
        if frame_times:
            window = max(1.0, now - frame_times[0])
            rate = len(frame_times) * (60.0 / window)
        else:
            rate = 0.0
        if cur is not None and prev_tick is not None and abs(cur - prev_tick) > 1e-12:
            delta = cur - prev_tick
            arrow = "▲" if delta > 0 else "▼"
            chg = f"  {arrow} {delta:+.5f}"
        else:
            chg = "  · unchanged"
        if age_change < 5:
            fresh = "[green]live (price moved <5s)[/]"
        elif age_change < 60:
            fresh = f"[yellow]flat {age_change:.0f}s (feed ok, price not moving)[/]"
        elif age_change < 1e9:
            fresh = f"[red]no price move {age_change:.0f}s[/]"
        else:
            fresh = "[yellow]waiting for first move[/]"

        # FT 1m scores on true 1-minute bars — never compare 10s micro-candles to min_candles
        bars_now = (
            len(builder.to_ohlcv(60)) if interval == "1m" else builder.candle_count
        )
        bar_unit = "1m bars" if interval == "1m" else "candles"
        if bars_now >= min_candles:
            warmed = True
            POLICY.mark_warmup_done()

        # Leave collecting UI once we can score (or show WAIT); don't wait for full warmup
        show_eval = live is not None and bars_now >= min(8, min_candles)
        if show_eval and bars_now >= min_candles:
            # Sideways / dead momentum → leave this pair
            if auto_rotate:
                rescan_why = POLICY.note_market(
                    adx=live.adx or None,
                    abs_chg=abs(live.change_pct),
                    qualifies=bool(live.qualifies),
                    candle_range_pct=builder.recent_range_pct(30),
                    warming_entry=bool(live.warming_30s),
                    missing=live.block_tags or live.hard_blocks,
                    quality=live.quality,
                    lane=opp.ticker or "single",
                )
                if rescan_why:
                    rescan_reason = rescan_why
                    console.print(
                        Panel(
                            f"[bold yellow]AUTO-ROTATE[/]\n{rescan_why}\n\n"
                            f"Leaving [cyan]{opp.ot_name}[/] to find a fresher pair…",
                            border_style="yellow",
                            title="Sideways / low momentum",
                        )
                    )
                    auto_log(
                        "pair_rescan",
                        reason=rescan_why,
                        ot_name=opp.ot_name,
                        ticker=opp.ticker,
                    )
                    raise PairRescan(rescan_why)

            prev_live = _render_ot_signal(live, interval, prev_live)
            mode = POLICY.thresholds().label
            unlock = POLICY.pop_policy_note()
            if unlock:
                console.print(f"[yellow]Policy:[/] {unlock}")
                auto_log("policy_change", note=unlock, **POLICY.thresholds().__dict__)
            unit = "1m" if interval == "1m" else "c"
            seed = " · hist-seed" if builder.seeded_from_ot else ""
            warm30 = (
                f" · 30s={live.ot_bars_30s}/16"
                + (" WARMING" if live.warming_30s else "")
            )
            console.print(
                f"[dim]ws · {pair} · OT [bold]{live_price_display(live)}[/] · "
                f"{fresh} · ~{rate:.1f} updates/min · "
                f"ticks={builder.tick_count} · {unit}={bars_now}/{min_candles}"
                f"{seed}{warm30} · "
                f"score={live.score}/{POLICY.effective_min_score()} · "
                f"ADX={live.adx:.0f} · {mode} · "
                f"{POLICY.taps_last_hour()}/hr · L={POLICY.loss_streak}[/]"
            )
        elif show_eval:
            # Warming up — show WAIT panel with honest 1m bar progress
            prev_live = _render_ot_signal(live, interval, prev_live)
            seed_n = builder.hist_1m_count
            console.print(
                f"[dim]ws · warming up · {bar_unit} "
                f"[bold]{bars_now}[/]/{min_candles} · "
                f"OT hist={seed_n} · ticks={builder.tick_count} · "
                f"~{rate:.1f}/min · Ctrl+C stop[/]"
            )
        else:
            ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
            console.clear()
            seed_n = builder.hist_1m_count
            console.print(
                Panel(
                    f"[bold]COLLECTING OT PRICES (WebSocket)[/]\n\n"
                    f"  Asset        [cyan]{opp.ot_name}[/]\n"
                    f"  OT pair id   {pair}\n"
                    f"  OT price     [bold green]{builder.display_price()}[/]{chg}\n"
                    f"  Last frame   {age_frame:.1f}s ago   ·   price move  {fresh}\n"
                    f"  Feed rate    ~[bold]{rate:.1f}[/] updates/min   "
                    f"(moves: {change_count} / frames: {lock_ticks})\n"
                    f"  Updated      {ts}\n"
                    f"  Progress     ticks [bold]{builder.tick_count}[/] · "
                    f"{bar_unit} [bold]{bars_now}[/]/{min_candles} · "
                    f"OT hist seed [bold]{seed_n}[/]\n"
                    f"  Status       {status_line}\n\n"
                    f"  [dim]Requesting OT 1m history (e:10 size=60). "
                    f"Same price + rising frames = feed OK. "
                    f"If Last frame grows >5s, feed stalled.[/]",
                    border_style="green",
                    title=f"WS sync · {opp.ot_name}",
                    box=box.HEAVY,
                )
            )
            if cur is not None:
                prev_tick = cur

    console.print("[green]Connecting WebSocket…[/]\n")
    try:
        run_tick_stream(
            token,
            aliases,
            on_tick,
            on_status=on_status,
            on_history=on_history,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopped WebSocket sync.[/]\n")
        exit_reason = "done"
    if rescan_reason:
        exit_reason = "rescan"
        console.print(f"\n[yellow]Pair rescan:[/] {rescan_reason}\n")

    if _DEMO_TRADER is not None:
        sent = _DEMO_TRADER.trades_sent
        console.print(
            f"[dim]Stopping demo trader · sent {sent} auto taps this pair[/]"
        )
        if _DEMO_PREFS and _DEMO_PREFS.get("enabled"):
            _DEMO_PREFS["trades_sent_total"] = int(
                _DEMO_PREFS.get("trades_sent_total") or 0
            ) + sent
        auto_log(
            "session_end",
            trades_sent=sent,
            trades_sent_total=_DEMO_PREFS.get("trades_sent_total")
            if _DEMO_PREFS
            else sent,
            journal_session=JOURNAL.session_id,
            exit_reason=exit_reason,
        )
        _DEMO_TRADER.stop()
        _DEMO_TRADER = None
        if exit_reason != "rescan":
            stats = summarize_auto_log()
            wr = stats.get("win_rate_pct")
            wr_txt = f"{wr}%" if wr is not None else "—"
            cmp = compare_session(
                int(stats.get("wins") or 0), int(stats.get("losses") or 0)
            )
            goal_line = (
                f"Session WR {cmp['wr']}% → [bold]{cmp['verdict']}[/] "
                f"(target {GOALS.target_wr:.0f}% · stretch {GOALS.stretch_wr:.0f}% · "
                f"baseline OT {GOALS.baseline_ot_wr:.0f}%)\n"
                f"Δ vs target: {cmp['vs_target']:+.1f} pts · "
                f"Δ vs baseline: {cmp['vs_baseline_ot']:+.1f} pts"
                if cmp.get("wr") is not None
                else "No settled auto results yet — compare to goals after the run."
            )
            console.print(
                Panel(
                    f"Auto log: [cyan]{stats.get('file')}[/]\n"
                    f"Placed: {stats.get('place_ok')} · Skips: {stats.get('place_skip')} · "
                    f"Wins/Losses: {stats.get('wins')}/{stats.get('losses')} · "
                    f"WR: {wr_txt}\n"
                    f"UP: {stats.get('up_wl')} · DOWN: {stats.get('down_wl')}\n"
                    f"Journal: [cyan]{JOURNAL.path.name}[/]\n"
                    f"Policy now: {POLICY.thresholds().label} · "
                    f"session W/L {POLICY.wins}/{POLICY.losses}\n\n"
                    f"{goal_line}",
                    title="Auto-test vs accuracy goals",
                    border_style="cyan",
                )
            )
    _AUTO_OT_PAIR = ""
    if lock_ticks == 0 and exit_reason != "rescan":
        console.print(
            Panel(
                "[yellow]No prices received.[/]\n\n"
                "• Token may be expired — log in on OT, copy a fresh access_token\n"
                "• Delete [bold].ot_access_token[/] and try again\n"
                "• Official OTC id is like [bold]GBPUSD_OTC[/] "
                "(see olymptrade asset page)\n"
                "• Open [bold].ot_ws_debug.log[/] — first WS frames are saved there\n"
                "• Protocol ref: "
                "[link=https://chipadevteam.github.io/OlympTradeAPI/api-reference.html]"
                "OlympTrade API reference[/link]",
                border_style="yellow",
                title="WebSocket — no data",
            )
        )
    return exit_reason


def choose_ot_sync_mode() -> str:
    """Pick how to read OT prices. WebSocket is default (survives UI freezes)."""
    console.print(
        Panel(
            "[bold]How should we read Olymp Trade prices?[/]\n\n"
            "  [bold green]1[/]  WebSocket   — direct OT price socket ([green]recommended[/])\n"
            "       No chart needed. Works when Firefox/Chromium freeze. Needs access_token once.\n\n"
            "  [bold]2[/]  Window-title — read Firefox tab title (unreliable on Wayland)\n"
            "  [bold]3[/]  Playwright  — separate browser + auto-reload if stuck\n"
            "  [bold]4[/]  Clipboard   — you copy the price\n"
            "  [bold]5[/]  Manual      — type/paste price + Enter",
            border_style="green",
            title="OT price sync",
        )
    )
    raw = input("Sync mode [1/2/3/4/5] (default 1 = WebSocket): ").strip() or "1"
    return {
        "1": "websocket",
        "2": "window",
        "3": "playwright",
        "4": "clipboard",
        "5": "manual",
    }.get(raw, "websocket")


def monitor_coin(opp: Opportunity, interval: str, refresh_s: int, payout_pct: float) -> None:
    """OT sync — WebSocket recommended (bypasses frozen browser UI)."""
    del refresh_s
    mode = choose_ot_sync_mode()
    auto_rotate = AUTO_ROTATE_DEFAULT
    dual_focus = False
    peer: Opportunity | None = None
    if mode == "websocket":
        auto_rotate = ask_yes_no(
            "Auto-rotate to a new pair if market goes sideways/flat?",
            default=True,
        )
        dual_focus = False
        if DUAL_FOCUS_DEFAULT:
            dual_focus = ask_yes_no(
                "Dual focus — monitor 2 FX pairs at once (mutual blacklist)?",
                default=True,
            )
        if dual_focus:
            peer = pick_second_focus(opp, interval, payout_pct)
            if peer is None:
                console.print(
                    "[yellow]Could not find a second focus pair — "
                    "falling back to single focus.[/]"
                )
                dual_focus = False
            else:
                console.print(
                    Panel(
                        f"Focus A [cyan]{opp.ot_name}[/] "
                        f"({_opportunity_side(opp) or '—'})\n"
                        f"Focus B [cyan]{peer.ot_name}[/] "
                        f"({_opportunity_side(peer) or '—'})\n"
                        f"Blacklist while held: "
                        f"{', '.join(sorted(dual_focus_blacklist(opp, peer)))}\n"
                        f"Lanes live: {', '.join(sorted(LIVE_SETUP_LANES))}\n"
                        f"[dim]Both seats get OT ticks + deep 1m history[/]",
                        title="Dual focus armed",
                        border_style="green",
                    )
                )
        else:
            console.print("[dim]Single focus · one pair this session[/]\n")
    current = opp
    first_ws = True
    dual_fresh: tuple[str, ...] = ("A", "B")
    while current is not None:
        console.print(
            f"\nStarting [bold cyan]{mode}[/] sync for [cyan]{current.ot_name}[/]"
            + (
                f" + [cyan]{peer.ot_name}[/]"
                if dual_focus and peer is not None
                else ""
            )
            + "…\n"
        )
        outcome = "done"
        try:
            if mode == "websocket" and dual_focus and peer is not None:
                outcome = monitor_ot_websocket_dual(
                    current,
                    peer,
                    interval,
                    payout_pct,
                    auto_rotate=auto_rotate,
                    quiet_auth=not first_ws,
                    fresh_lanes=dual_fresh,
                )
                first_ws = False
            elif mode == "websocket":
                outcome = monitor_ot_websocket(
                    current,
                    interval,
                    payout_pct,
                    auto_rotate=auto_rotate,
                    quiet_auth=not first_ws,
                )
                first_ws = False
            elif mode == "window":
                monitor_ot_window_title(current, interval, payout_pct)
            elif mode == "playwright":
                monitor_ot_browser(current, interval, payout_pct)
            elif mode == "clipboard":
                monitor_ot_clipboard(current, interval, payout_pct)
            else:
                monitor_ot_manual(current, interval, payout_pct)
        except Exception as exc:  # noqa: BLE001
            console.print(f"[red]Sync failed:[/] {exc}")
            if mode != "websocket" and ask_yes_no(
                "Fall back to WebSocket sync (no chart)?", default=True
            ):
                outcome = monitor_ot_websocket(
                    current,
                    interval,
                    payout_pct,
                    auto_rotate=auto_rotate,
                    quiet_auth=not first_ws,
                )
                first_ws = False
            elif mode != "clipboard" and ask_yes_no(
                "Fall back to clipboard sync?", default=False
            ):
                monitor_ot_clipboard(current, interval, payout_pct)
            outcome = "done"

        if dual_focus and peer is not None and outcome.startswith("rescan:"):
            which = outcome.split(":", 1)[1]
            if which == "A":
                nxt = pick_rotate_pair(
                    current,
                    interval,
                    payout_pct,
                    exclude=dual_focus_blacklist(peer),
                )
                if nxt is None:
                    console.print("[yellow]No alternate pair for focus A.[/]")
                    break
                console.print(
                    Panel(
                        f"Focus A [cyan]{current.ot_name}[/] → [bold green]{nxt.ot_name}[/]\n"
                        f"Focus B stays [cyan]{peer.ot_name}[/]",
                        title="Dual rotate A",
                        border_style="green",
                    )
                )
                current = nxt
                dual_fresh = ("A",)
                mode = "websocket"
                continue
            if which == "B":
                nxt = pick_rotate_pair(
                    peer,
                    interval,
                    payout_pct,
                    exclude=dual_focus_blacklist(current),
                )
                if nxt is None:
                    console.print("[yellow]No alternate pair for focus B.[/]")
                    break
                console.print(
                    Panel(
                        f"Focus B [cyan]{peer.ot_name}[/] → [bold green]{nxt.ot_name}[/]\n"
                        f"Focus A stays [cyan]{current.ot_name}[/]",
                        title="Dual rotate B",
                        border_style="green",
                    )
                )
                peer = nxt
                dual_fresh = ("B",)
                mode = "websocket"
                continue

        if outcome == "rescan" and auto_rotate:
            nxt = pick_rotate_pair(current, interval, payout_pct)
            if nxt is None:
                console.print("[yellow]No alternate pair to rotate to.[/]")
                break
            console.print(
                Panel(
                    f"Switching [cyan]{current.ot_name}[/] → [bold green]{nxt.ot_name}[/]\n"
                    f"Policy: {POLICY.thresholds().label} · "
                    f"loss streak {POLICY.loss_streak}\n"
                    f"[dim]Token + DEMO prefs reused — no re-confirm[/]",
                    title="Pair auto-rotate",
                    border_style="green",
                )
            )
            current = nxt
            mode = "websocket"
            continue
        break

    JOURNAL.prompt_session_results()


def main() -> int:
    console.print(
        Panel(
            "[bold]Olymp Trade · FIXED TIME scanner (forex / metals)[/]\n"
            "Step 1: [cyan]Auto-scan[/] OTC shortlist from Olymp 1m history "
            "(rank & pick — no Yahoo)\n"
            "Step 2: [green]WebSocket sync[/] live OT ticks + DEMO taps\n"
            f"[dim]{profile_banner(pace_score=POLICY.effective_min_score()).split(chr(10))[0]}[/]\n"
            f"[dim]soft-score FT · shortlist ≥{HIGH_CONF_SCORE} · "
            f"aim WR {GOALS.target_wr:.0f}% · retune ft_balance.py[/]",
            border_style="magenta",
        )
    )
    console.print("OT Fixed Time names: " + ", ".join(ot for *_, ot in WATCHLIST))

    raw_tf = input("\nChart timeframe [1m/5m/15m] (default 1m for FT): ").strip() or "1m"
    interval = raw_tf if raw_tf in {"1m", "5m", "15m", "30m", "1h"} else "5m"
    if raw_tf == "1h":
        interval = "1h"

    raw_pay = input(f"Typical FT payout % on OT (default {DEFAULT_PAYOUT_PCT:.0f}): ").strip()
    try:
        payout_pct = float(raw_pay) if raw_pay else DEFAULT_PAYOUT_PCT
    except ValueError:
        payout_pct = DEFAULT_PAYOUT_PCT
    payout_pct = max(50.0, min(95.0, payout_pct))

    refresh_s = 15

    while True:
        opps = wait_for_high_confidence(interval, payout_pct)
        if not opps:
            if ask_yes_no("Pick OT pair manually (skip Yahoo)?", default=True):
                stub = pick_watchlist_pair(payout_pct)
                if stub:
                    monitor_coin(stub, interval, refresh_s, payout_pct)
                    continue
            if ask_yes_no("Start auto-scan again?", default=True):
                continue
            console.print("Bye.")
            return 0

        strong = [o for o in opps if is_high_confidence_shortlist(o)]
        best = strong[0] if strong else opps[0]
        label = (
            "high-confidence"
            if strong
            else ("OT practice" if best.score == 0 else "shortlist")
        )

        if ask_yes_no(
            f"Start OT price sync for {label} [cyan]{best.ot_name}[/]?",
            default=True,
        ):
            monitor_coin(best, interval, refresh_s, payout_pct)

        console.print(
            "\nOptions: [bold]y[/]=auto-scan again for next setup  "
            "[bold]1-N[/]=sync another row  "
            "[bold]q[/]=quit"
        )
        choice = input("Continue? ").strip().lower()
        if choice in {"q", "quit", "exit", "n", "no"}:
            console.print("Bye — keep Fixed Time tests tiny on demo.")
            return 0
        if choice in {"y", "yes", "r", "rescan", ""}:
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(opps):
                monitor_coin(opps[idx - 1], interval, refresh_s, payout_pct)
            else:
                console.print("[red]Invalid number — auto-scanning again.[/]")
            continue
        console.print("[dim]Auto-scanning again…[/]")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        console.print("\nBye.")
        sys.exit(0)
