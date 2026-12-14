# AI-Generated Code - 2026-08-07 - Cursor Grok
"""
Fixed Time (1m expiry) evaluation for OTC currency pairs.

Phase A (classic playbook — DEMO learning):
  • 1m EMA20/50 trend + pullback zone
  • Rejection preferred (soft points); DOWN requires rejection (hard)
  • Stoch never against (hard)
  • |chg| band + no EMA chase (hard)
  • DOWN needs ADX≥45 + rejection (evening session lesson)
  • UP needs ADX 40–49 (floor from 10h; ceiling from ~18h: ADX≥50 UP 0W/2L)
  • UP requires a rejection wick, same as DOWN (~18h: 60% with vs 33% without)
  • 5m bias must agree; 15m HTF priority (boost align / veto fight)
  • 30s = timing bonus when warm — not a hard gate on PHASE_A

Education / demo only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# True 1m bars required before FT qualifies.
MIN_FT_1M_BARS = 25
# ~8 minutes of live ticks with shorter 30s Stoch (k=9)
MIN_FT_30S_BARS = 16


@dataclass
class FtEvalResult:
    action: str  # UP / DOWN / WAIT
    score: int
    confidence: str
    qualifies: bool
    reason: str
    confluence: list[str] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)
    hard_blocks: list[str] = field(default_factory=list)
    trend: str = "sideways"
    adx: float = 0.0
    rsi: float = 50.0
    change_pct: float = 0.0
    setup: str = ""  # soft_score | soft_score_30s | none
    bars_1m: int = 0
    bars_30s: int = 0
    min_score_used: int = 0  # pace-adjusted threshold at eval time
    warming_30s: bool = False  # True → stay on pair; don't idle-rotate
    regime: str = ""
    setup_id: str = ""
    quality: float = 0.0  # transparent 0..1 checklist quality, not additive score
    block_tags: list[str] = field(default_factory=list)
    indicators: dict[str, float | str | bool] = field(default_factory=dict)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev).abs(), (low - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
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
    plus_di = (
        100
        * pd.Series(plus_dm, index=df.index).rolling(period).mean()
        / atr_v.replace(0, np.nan)
    )
    minus_di = (
        100
        * pd.Series(minus_dm, index=df.index).rolling(period).mean()
        / atr_v.replace(0, np.nan)
    )
    dx = (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100
    return dx.rolling(period).mean()


def _bollinger(
    series: pd.Series, period: int = 20, n_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    return mid - n_std * std, mid, mid + n_std * std


def _macd(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    line = _ema(series, 12) - _ema(series, 26)
    signal = _ema(line, 9)
    return line, signal, line - signal


def _swing_levels(df: pd.DataFrame, lookback: int = 20) -> tuple[float, float]:
    """Recent swing high/low — simple structure / S-R proxy for 1m FT."""
    if df is None or len(df) < 5:
        return float("nan"), float("nan")
    tail = df.iloc[max(0, len(df) - lookback - 1) : -1]
    if tail.empty:
        return float("nan"), float("nan")
    return float(tail["High"].max()), float(tail["Low"].min())


@dataclass
class SrZone:
    """Clustered price-action zone; support/resistance is contextual by side."""

    lower: float
    upper: float
    center: float
    touches: int
    htf_touches: int
    last_age: int

    @property
    def strength(self) -> int:
        # A 5m pivot carries more structural weight than a single 1m turn.
        return int(self.touches + self.htf_touches)


def _pivot_candidates(
    df: pd.DataFrame,
    *,
    lookback: int,
    span: int = 2,
    htf_weight: int = 0,
) -> list[tuple[float, float, float, int, int]]:
    """
    Confirmed pivot zones as (center, lower, upper, age, HTF weight).

    The active candle and the two newest unconfirmed candles are excluded.
    Bodies anchor the zone; wick extremes set its outer edge.
    """
    if df is None or len(df) < span * 2 + 5:
        return []
    tail = df.iloc[max(0, len(df) - lookback - 1) : -1].copy()
    if len(tail) < span * 2 + 1:
        return []
    highs = tail["High"].to_numpy(dtype=float)
    lows = tail["Low"].to_numpy(dtype=float)
    opens = tail["Open"].to_numpy(dtype=float)
    closes = tail["Close"].to_numpy(dtype=float)
    out: list[tuple[float, float, float, int, int]] = []
    for i in range(span, len(tail) - span):
        age = len(tail) - 1 - i
        h = highs[i]
        if h > max(highs[i - span : i]) and h > max(highs[i + 1 : i + span + 1]):
            body_top = max(opens[i], closes[i])
            lower = min(body_top, h)
            out.append(((lower + h) / 2.0, lower, h, age, htf_weight))
        low = lows[i]
        if low < min(lows[i - span : i]) and low < min(lows[i + 1 : i + span + 1]):
            body_bottom = min(opens[i], closes[i])
            upper = max(body_bottom, low)
            out.append(((low + upper) / 2.0, low, upper, age, htf_weight))
    return out


def _build_sr_zones(df: pd.DataFrame, atr_v: float) -> list[SrZone]:
    """
    Build horizontal S/R zones from repeated 1m turns plus 5m pivots.

    Nearby pivots are clustered because price reacts to areas, not one exact
    quote. Only zones with at least two weighted touches are retained.
    """
    if df is None or len(df) < 9 or atr_v <= 0:
        return []
    candidates = _pivot_candidates(df, lookback=90)
    if isinstance(df.index, pd.DatetimeIndex):
        htf = resample_ohlcv(df, "5min")
        if len(htf) < len(df):
            candidates += _pivot_candidates(htf, lookback=36, span=1, htf_weight=1)
    if not candidates:
        return []

    merge_gap = 0.30 * atr_v
    clusters: list[dict[str, float | int]] = []
    for center, lower, upper, age, htf_weight in sorted(candidates):
        chosen = None
        for c in clusters:
            overlaps = lower <= float(c["upper"]) + merge_gap and upper >= float(c["lower"]) - merge_gap
            if overlaps:
                chosen = c
                break
        if chosen is None:
            clusters.append(
                {
                    "weighted_sum": center * (1 + htf_weight),
                    "weight": 1 + htf_weight,
                    "lower": lower,
                    "upper": upper,
                    "touches": 1,
                    "htf_touches": htf_weight,
                    "last_age": age,
                }
            )
            continue
        weight = 1 + htf_weight
        chosen["weighted_sum"] = float(chosen["weighted_sum"]) + center * weight
        chosen["weight"] = int(chosen["weight"]) + weight
        chosen["lower"] = min(float(chosen["lower"]), lower)
        chosen["upper"] = max(float(chosen["upper"]), upper)
        chosen["touches"] = int(chosen["touches"]) + 1
        chosen["htf_touches"] = int(chosen["htf_touches"]) + htf_weight
        chosen["last_age"] = min(int(chosen["last_age"]), age)

    zones: list[SrZone] = []
    history = df.iloc[:-1].tail(90)
    for c in clusters:
        htf_touches = int(c["htf_touches"])
        center = float(c["weighted_sum"]) / max(1, int(c["weight"]))
        # Prevent one unusually long wick from creating an enormous zone.
        half = min(
            max((float(c["upper"]) - float(c["lower"])) / 2.0, 0.08 * atr_v),
            0.45 * atr_v,
        )
        lower, upper = center - half, center + half
        # Count distinct historical reactions, not raw nearby pivots. Two bars
        # in the same local turn count as one touch.
        reaction_indices: list[int] = []
        for i, row in enumerate(history.itertuples()):
            entered = float(row.Low) <= upper and float(row.High) >= lower
            closed_away = float(row.Close) > upper or float(row.Close) < lower
            if entered and closed_away and (
                not reaction_indices or i - reaction_indices[-1] >= 3
            ):
                reaction_indices.append(i)
        touches = len(reaction_indices)
        if touches < 2:
            continue
        zones.append(
            SrZone(
                lower=lower,
                upper=upper,
                center=center,
                touches=touches,
                htf_touches=htf_touches,
                last_age=int(c["last_age"]),
            )
        )
    return sorted(zones, key=lambda z: z.center)


def _fractal_levels(df: pd.DataFrame, lookback: int = 60) -> tuple[list[float], list[float]]:
    """Compatibility helper used by tests; returns confirmed raw pivot prices."""
    pivots = _pivot_candidates(df, lookback=lookback)
    res = [upper for _center, _lower, upper, _age, _htf in pivots]
    sup = [lower for _center, lower, _upper, _age, _htf in pivots]
    return res, sup


def _zone_map(df: pd.DataFrame, price: float, atr_v: float) -> dict[str, object]:
    zones = _build_sr_zones(df, atr_v)
    containing = [z for z in zones if z.lower <= price <= z.upper]
    above = [z for z in zones if z.lower > price]
    below = [z for z in zones if z.upper < price]
    resistance = min(above, key=lambda z: z.lower) if above else None
    support = max(below, key=lambda z: z.upper) if below else None
    return {
        "zones": zones,
        "containing": containing[0] if containing else None,
        "resistance": resistance,
        "support": support,
    }


def sr_context(
    df: pd.DataFrame,
    price: float,
    atr_v: float,
) -> dict[str, float | bool]:
    """
    Structure map around the live price.

    `headroom_*_atr` is the distance to the first opposing level, expressed in
    ATR. A 60-second Fixed Time trade needs somewhere to go: entering right
    under resistance (or right above support) is the pattern that produced the
    "signal was right, entry was early" losses.
    """
    swing_hi, swing_lo = _swing_levels(df, 20)
    mapped = _zone_map(df, price, atr_v)
    resistance = mapped["resistance"]
    support = mapped["support"]
    containing = mapped["containing"]
    next_res = resistance.lower if isinstance(resistance, SrZone) else float("nan")
    next_sup = support.upper if isinstance(support, SrZone) else float("nan")
    if isinstance(containing, SrZone):
        head_up = 0.0
        head_dn = 0.0
    else:
        head_up = (next_res - price) / atr_v if not np.isnan(next_res) else float("inf")
        head_dn = (price - next_sup) / atr_v if not np.isnan(next_sup) else float("inf")
    return {
        "swing_hi": swing_hi,
        "swing_lo": swing_lo,
        "next_resistance": next_res,
        "next_support": next_sup,
        "headroom_up_atr": head_up,
        "headroom_down_atr": head_dn,
        # Directional reclaim setups may enter from inside a support zone. For
        # them, room means distance to the *next opposing* zone, not distance
        # to the zone currently being rejected.
        "opposing_headroom_up_atr": (
            (next_res - price) / atr_v
            if atr_v > 0 and not np.isnan(next_res)
            else float("inf")
        ),
        "opposing_headroom_down_atr": (
            (price - next_sup) / atr_v
            if atr_v > 0 and not np.isnan(next_sup)
            else float("inf")
        ),
        "resistance_strength": resistance.strength if isinstance(resistance, SrZone) else 0,
        "support_strength": support.strength if isinstance(support, SrZone) else 0,
        "inside_sr_zone": isinstance(containing, SrZone),
        "sr_zone_count": len(mapped["zones"]),
    }


def sr_room_ok(side: str, sr: dict, *, min_atr: float = 0.6) -> bool:
    """True when the trade has at least `min_atr` of room before it hits structure."""
    if side == "UP":
        return float(sr.get("headroom_up_atr", 0.0)) >= min_atr
    if side == "DOWN":
        return float(sr.get("headroom_down_atr", 0.0)) >= min_atr
    return False


def sr_level_broken(
    side: str,
    price: float,
    df: pd.DataFrame,
    atr_v: float,
    *,
    max_beyond_atr: float = 1.0,
) -> bool:
    """
    True only when price has actually traded through the level.

    Direction matters: an UP breakout must be above the broken resistance and a
    DOWN breakout below the broken support. Distance alone (an absolute gap)
    also matches price sitting just in front of an unbroken level, which is
    what caused entries before the break.
    """
    if atr_v <= 0 or df is None or len(df) < 9:
        return False
    mapped = _zone_map(df, float(df["Close"].iloc[-2]), atr_v)
    zones = mapped["zones"]
    previous = float(df["Close"].iloc[-2])
    buffer = 0.08 * atr_v
    if side == "UP":
        broken = [
            z
            for z in zones
            if previous <= z.upper + buffer and price > z.upper + buffer
        ]
        if not broken:
            return False
        level = max(broken, key=lambda z: z.upper)
        return (price - level.upper) <= max_beyond_atr * atr_v
    if side == "DOWN":
        broken = [
            z
            for z in zones
            if previous >= z.lower - buffer and price < z.lower - buffer
        ]
        if not broken:
            return False
        level = min(broken, key=lambda z: z.lower)
        return (level.lower - price) <= max_beyond_atr * atr_v
    return False


def sr_rejection_holds(side: str, df: pd.DataFrame, atr_v: float) -> bool:
    """Range entry must wick into a strong zone and close back away from it."""
    if df is None or len(df) < 9 or atr_v <= 0:
        return False
    last = df.iloc[-1]
    price = float(last["Close"])
    zones = _build_sr_zones(df, atr_v)
    buffer = 0.05 * atr_v
    if side == "UP":
        return any(
            float(last["Low"]) <= z.upper
            and price > z.upper + buffer
            and float(last["Open"]) >= z.lower
            for z in zones
        )
    if side == "DOWN":
        return any(
            float(last["High"]) >= z.lower
            and price < z.lower - buffer
            and float(last["Open"]) <= z.upper
            for z in zones
        )
    return False


def _stoch(
    df: pd.DataFrame, k: int = 14, d: int = 3, smooth: int = 3
) -> tuple[pd.Series, pd.Series]:
    low_min = df["Low"].rolling(k).min()
    high_max = df["High"].rolling(k).max()
    raw_k = 100 * (df["Close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    k_line = raw_k.rolling(smooth).mean()
    d_line = k_line.rolling(d).mean()
    return k_line, d_line


def _stoch_fast(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Shorter Stoch for 30s entry timing (warms faster than 14/3/3)."""
    return _stoch(df, k=9, d=3, smooth=3)


def resample_ohlcv(df: pd.DataFrame, rule: str = "1min") -> pd.DataFrame:
    """Resample fine OT candles to true Fixed Time bars."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        return out
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    cols = [c for c in agg if c in out.columns]
    res = (
        out[cols]
        .resample(rule, label="right", closed="right")
        .agg({c: agg[c] for c in cols})
    )
    return res.dropna(subset=["Close"])


def _candle_feats(row: pd.Series) -> dict[str, float | bool]:
    o = float(row["Open"])
    h = float(row["High"])
    low = float(row["Low"])
    c = float(row["Close"])
    body = abs(c - o)
    rng = max(h - low, 1e-12)
    return {
        "o": o,
        "h": h,
        "low": low,
        "c": c,
        "body": body,
        "rng": rng,
        "lower_wick": min(o, c) - low,
        "upper_wick": h - max(o, c),
        "bull_close": c > o,
        "bear_close": c < o,
        "doji": body / rng < 0.22,
    }


def _rejection(side: str, f: dict[str, float | bool]) -> bool:
    body = float(f["body"])
    rng = float(f["rng"])
    if side == "UP":
        return (
            float(f["lower_wick"]) >= body * 0.5
            and float(f["lower_wick"]) / rng >= 0.2
            and float(f["c"]) >= (float(f["low"]) + rng * 0.4)
        )
    return (
        float(f["upper_wick"]) >= body * 0.5
        and float(f["upper_wick"]) / rng >= 0.2
        and float(f["c"]) <= (float(f["h"]) - rng * 0.4)
    )


def _stoch_turn(side: str, sk: float, sd: float, sk_p: float, sd_p: float) -> bool:
    if side == "UP":
        return (sk_p <= sd_p and sk > sd and sk < 80) or (sk_p < 25 and sk > sd)
    return (sk_p >= sd_p and sk < sd and sk > 20) or (sk_p > 75 and sk < sd)

def _wait(
    reason: str,
    *,
    blocks: list[str] | None = None,
    rejects: list[str] | None = None,
    confluence: list[str] | None = None,
    adx: float = 0.0,
    rsi: float = 50.0,
    change_pct: float = 0.0,
    trend: str = "sideways",
    bars: int = 0,
    bars_30s: int = 0,
    score: int = 15,
    min_score_used: int = 0,
    warming_30s: bool = False,
) -> FtEvalResult:
    return FtEvalResult(
        action="WAIT",
        score=score,
        confidence="low",
        qualifies=False,
        reason=reason,
        hard_blocks=(blocks or [reason])[:6],
        rejected=(rejects or [])[:6],
        confluence=(confluence or [])[:8],
        trend=trend,
        adx=adx,
        rsi=rsi,
        change_pct=change_pct,
        setup="none",
        bars_1m=bars,
        bars_30s=bars_30s,
        min_score_used=min_score_used,
        warming_30s=warming_30s,
    )


def _htf_bias(
    df_1m: pd.DataFrame,
    rule: str,
    *,
    min_bars: int,
    ema_fast: int,
    ema_slow: int,
) -> str | None:
    """Higher-TF bias from 1m history. Returns up/down/flat/None."""
    df_htf = resample_ohlcv(df_1m, rule)
    if df_htf is None or len(df_htf) < min_bars:
        return None
    close = df_htf["Close"]
    ef = float(_ema(close, ema_fast).iloc[-1])
    es = float(_ema(close, ema_slow).iloc[-1])
    px = float(close.iloc[-1])
    if any(np.isnan(x) for x in (ef, es, px)):
        return None
    if ef > es and px >= es * 0.999:
        return "up"
    if ef < es and px <= es * 1.001:
        return "down"
    return "flat"


def _htf_bias_5m(df_1m: pd.DataFrame) -> str | None:
    return _htf_bias(df_1m, "5min", min_bars=15, ema_fast=8, ema_slow=15)


def _htf_bias_15m(df_1m: pd.DataFrame) -> str | None:
    """15m momentum — needs ~2h of 1m history; None if still warming."""
    return _htf_bias(df_1m, "15min", min_bars=8, ema_fast=5, ema_slow=10)


def evaluate_ft_1m(
    df_1m: pd.DataFrame,
    *,
    df_30s: pd.DataFrame | None = None,
    min_adx: float = 28.0,
    require_stoch: bool = False,
    min_abs_chg: float = 0.003,
    max_abs_chg: float = 0.0055,
    live_price: float | None = None,
    min_score: int | None = None,
    ticker: str | None = None,
    shortlist_rank: bool = False,
) -> FtEvalResult:
    """Phase A classic soft-score + optional 30s bonus + 5m bias."""
    from ft_balance import get_profile

    bal = get_profile()
    score_need = int(min_score if min_score is not None else bal.min_score)
    try:
        from ft_memory import MEMORY

        nudge = MEMORY.score_nudge(ticker or "")
        score_need = int(min(100, max(40, score_need + nudge)))
        avoid_msg = MEMORY.is_avoided(ticker or "")
    except Exception:  # noqa: BLE001
        avoid_msg = None

    bars = 0 if df_1m is None else len(df_1m)
    bars_30 = 0 if df_30s is None else len(df_30s)
    if df_1m is None or bars < MIN_FT_1M_BARS:
        return _wait(
            f"Need ≥{MIN_FT_1M_BARS} true 1m candles for FT eval (have {bars})",
            bars=bars,
            bars_30s=bars_30,
            blocks=[f"Warming up 1m FT history ({bars}/{MIN_FT_1M_BARS})"],
            min_score_used=score_need,
        )

    if (
        getattr(bal, "require_30s_entry", False)
        and bars_30 < MIN_FT_30S_BARS
        and not shortlist_rank
    ):
        return _wait(
            f"Warming 30s entry ({bars_30}/{MIN_FT_30S_BARS})",
            bars=bars,
            bars_30s=bars_30,
            blocks=[f"Need ≥{MIN_FT_30S_BARS} live 30s bars (have {bars_30})"],
            min_score_used=score_need,
            warming_30s=True,
        )

    data = df_1m.copy()
    data["ema9"] = _ema(data["Close"], 9)
    data["ema20"] = _ema(data["Close"], 20)
    data["ema50"] = _ema(data["Close"], 50)
    data["atr"] = _atr(data, 14)
    data["rsi"] = _rsi(data["Close"], 14)
    data["adx"] = _adx(data, 14)
    data["bb_lo"], data["bb_mid"], data["bb_hi"] = _bollinger(data["Close"])
    data["stoch_k"], data["stoch_d"] = _stoch(data)

    last = data.iloc[-1]
    prev = data.iloc[-2]
    price = float(last["Close"])
    px_live = float(live_price) if live_price is not None else price
    e9 = float(last["ema9"])
    e20 = float(last["ema20"])
    e50 = float(last["ema50"])
    atr_v = float(last["atr"]) if not np.isnan(last["atr"]) else abs(price) * 0.0004
    rsi_v = float(last["rsi"]) if not np.isnan(last["rsi"]) else 50.0
    adx_v = float(last["adx"]) if not np.isnan(last["adx"]) else 0.0
    bb_lo, bb_hi = float(last["bb_lo"]), float(last["bb_hi"])
    sk1 = float(last["stoch_k"]) if not np.isnan(last["stoch_k"]) else 50.0
    sd1 = float(last["stoch_d"]) if not np.isnan(last["stoch_d"]) else 50.0
    sk1_p = float(prev["stoch_k"]) if not np.isnan(prev["stoch_k"]) else sk1
    sd1_p = float(prev["stoch_d"]) if not np.isnan(prev["stoch_d"]) else sd1

    prev_close = float(prev["Close"])
    change_pct = ((px_live - prev_close) / prev_close * 100.0) if prev_close else 0.0
    abs_chg = abs(change_pct)

    use_30s = bool(
        bal.use_30s_entry
        and df_30s is not None
        and bars_30 >= MIN_FT_30S_BARS
        and not shortlist_rank
    )
    entry_label = "30s" if use_30s else ("1m-rank" if shortlist_rank else "1m")
    if use_30s:
        e_df = df_30s.copy()
        e_df["stoch_k"], e_df["stoch_d"] = _stoch_fast(e_df)
        e_last = e_df.iloc[-1]
        e_prev = e_df.iloc[-2]
        sk = float(e_last["stoch_k"]) if not np.isnan(e_last["stoch_k"]) else sk1
        sd = float(e_last["stoch_d"]) if not np.isnan(e_last["stoch_d"]) else sd1
        sk_p = float(e_prev["stoch_k"]) if not np.isnan(e_prev["stoch_k"]) else sk
        sd_p = float(e_prev["stoch_d"]) if not np.isnan(e_prev["stoch_d"]) else sd
        feat = _candle_feats(e_last)
        entry_open = float(feat["o"])
    else:
        sk, sd, sk_p, sd_p = sk1, sd1, sk1_p, sd1_p
        feat = _candle_feats(last)
        entry_open = float(feat["o"])

    hard: list[str] = []
    if avoid_msg and not shortlist_rank:
        hard.append(avoid_msg)

    if use_30s:
        import time as _time

        sec_in_30 = int(_time.time()) % 30
        if sec_in_30 >= 25:
            hard.append(f"Late in 30s clock ({sec_in_30}s/30)")

    if adx_v < min_adx:
        hard.append(f"ADX {adx_v:.0f} < {min_adx:.0f} (chop)")

    struct_up = e20 > e50 and price > e50 and e9 >= e20 * 0.999
    struct_dn = e20 < e50 and price < e50 and e9 <= e20 * 1.001
    trend = "up" if struct_up else "down" if struct_dn else "sideways"
    if not struct_up and not struct_dn:
        hard.append("No EMA20/50 trend structure")
    side = "UP" if struct_up else "DOWN" if struct_dn else "WAIT"

    htf = None
    htf15 = None
    if getattr(bal, "use_5m_bias", False) and side in {"UP", "DOWN"}:
        htf = _htf_bias_5m(data)
        if htf == "flat":
            hard.append("5m bias flat — no FT continuation")
        elif htf == "up" and side == "DOWN":
            hard.append("5m bias UP — skip 1m DOWN")
        elif htf == "down" and side == "UP":
            hard.append("5m bias DOWN — skip 1m UP")
        # 15m priority: don't fight clear higher-TF momentum (flat = OK, no veto)
        htf15 = _htf_bias_15m(data)
        if htf15 == "up" and side == "DOWN":
            hard.append("15m bias UP — skip 1m DOWN (HTF priority)")
        elif htf15 == "down" and side == "UP":
            hard.append("15m bias DOWN — skip 1m UP (HTF priority)")

    dist_e20 = abs(price - e20)
    ema_atr = (dist_e20 / atr_v) if atr_v > 0 else 99.0
    max_ema = float(getattr(bal, "max_ema_atr", 1.8))
    if side in {"UP", "DOWN"} and ema_atr >= 2.2:
        hard.append("Extended from EMA20 — FT chase risk")
    if side in {"UP", "DOWN"} and ema_atr > max_ema:
        hard.append(f"EMA20 too far ({ema_atr:.1f}·ATR > {max_ema:.1f})")

    if bal.block_opposing_stoch and side == "UP" and sk1 < sd1:
        hard.append(f"1m Stoch against UP (K={sk1:.0f} < D={sd1:.0f})")
    if bal.block_opposing_stoch and side == "DOWN" and sk1 > sd1:
        hard.append(f"1m Stoch against DOWN (K={sk1:.0f} > D={sd1:.0f})")
    if bal.block_opposing_stoch and use_30s and side == "UP" and sk < sd:
        hard.append(f"30s Stoch against UP (K={sk:.0f} < D={sd:.0f})")
    if bal.block_opposing_stoch and use_30s and side == "DOWN" and sk > sd:
        hard.append(f"30s Stoch against DOWN (K={sk:.0f} > D={sd:.0f})")

    if not shortlist_rank:
        if abs_chg < min_abs_chg:
            hard.append(f"Live |chg| {abs_chg:.4f}% < {min_abs_chg}%")
        if abs_chg > max_abs_chg:
            hard.append(f"Live |chg| {abs_chg:.4f}% > {max_abs_chg}%")
        if side == "UP" and change_pct < min_abs_chg:
            hard.append("UP needs positive live momentum")
        if side == "DOWN" and change_pct > -min_abs_chg:
            hard.append("DOWN needs negative live momentum")
        # Directional gates (session evidence, not just profile min_adx)
        up_min_adx = float(getattr(bal, "up_min_adx", 40.0))
        up_max_adx = float(getattr(bal, "up_max_adx", 999.0))
        down_min_adx = float(getattr(bal, "down_min_adx", 45.0))
        if side == "UP" and adx_v < up_min_adx:
            hard.append(f"UP needs ADX≥{up_min_adx:.0f} (have {adx_v:.0f})")
        # UP exhaustion ceiling — ~18h DEMO: UP@ADX≥50 was 0W/2L (late trend)
        if side == "UP" and adx_v >= up_max_adx:
            hard.append(
                f"UP exhausted ADX≥{up_max_adx:.0f} (have {adx_v:.0f}) — late trend"
            )
        if side == "DOWN" and adx_v < down_min_adx:
            hard.append(f"DOWN needs ADX≥{down_min_adx:.0f} (have {adx_v:.0f})")
        if (
            side == "DOWN"
            and getattr(bal, "down_require_rejection", True)
            and not _rejection("DOWN", feat)
        ):
            hard.append(f"DOWN needs bearish rejection wick on {entry_label}")
        # Mirror of the DOWN rule when enabled — structural, not a score cutoff
        if (
            side == "UP"
            and getattr(bal, "up_require_rejection", False)
            and not _rejection("UP", feat)
        ):
            hard.append(f"UP needs bullish rejection wick on {entry_label}")
        if side == "UP" and bool(feat["bear_close"]):
            hard.append(f"UP blocked: last {entry_label} candle is red")
        if side == "DOWN" and bool(feat["bull_close"]):
            hard.append(f"DOWN blocked: last {entry_label} candle is green")

    if use_30s and side == "UP" and px_live < entry_open:
        hard.append("30s micro: live below bar open")
    if use_30s and side == "DOWN" and px_live > entry_open:
        hard.append("30s micro: live above bar open")

    has_reject = side in {"UP", "DOWN"} and _rejection(side, feat)
    strong_cont = (
        side == "UP"
        and bool(feat["bull_close"])
        and float(feat["body"]) / float(feat["rng"]) >= 0.4
    ) or (
        side == "DOWN"
        and bool(feat["bear_close"])
        and float(feat["body"]) / float(feat["rng"]) >= 0.4
    )

    if bal.require_rejection and side in {"UP", "DOWN"} and not has_reject and not shortlist_rank:
        hard.append(f"Need {entry_label} rejection wick")

    stoch_turn_ok = side in {"UP", "DOWN"} and _stoch_turn(side, sk, sd, sk_p, sd_p)
    if (
        use_30s
        and getattr(bal, "require_30s_stoch_turn", False)
        and not stoch_turn_ok
        and not shortlist_rank
    ):
        hard.append(f"Need 30s Stoch turn {side}")
    if require_stoch and not stoch_turn_ok and not shortlist_rank and side in {"UP", "DOWN"}:
        hard.append(f"Need Stochastic {side} cross on {entry_label}")

    # Live taps: hard veto ends here. Shortlist keeps scoring so ranks differ.
    if hard and not shortlist_rank:
        return _wait(
            f"FT hard veto — {hard[0]}",
            blocks=hard,
            adx=adx_v,
            rsi=rsi_v,
            change_pct=change_pct,
            trend=trend,
            bars=bars,
            bars_30s=bars_30,
            score=int(min(45, max(10, adx_v))),
            min_score_used=score_need,
        )

    conf: list[str] = []
    rejects: list[str] = []
    score = 0.0
    setup = (
        "shortlist_1m"
        if shortlist_rank
        else ("phase_a_30s" if use_30s else "phase_a_1m")
    )

    if side not in {"UP", "DOWN"}:
        # Shortlist only (live already returned above): rank by ADX/chop
        score_i = int(max(5, min(28, round(adx_v * 0.55))))
        return FtEvalResult(
            action="WAIT",
            score=score_i,
            confidence="low",
            qualifies=False,
            reason=f"FT shortlist — no EMA structure (ADX {adx_v:.0f})",
            confluence=[f"ADX {adx_v:.0f}"],
            rejected=["No EMA20/50 trend structure"],
            hard_blocks=hard,
            trend=trend,
            adx=adx_v,
            rsi=rsi_v,
            change_pct=change_pct,
            setup=setup,
            bars_1m=bars,
            bars_30s=bars_30,
            min_score_used=score_need,
        )

    conf.append("EMA20>EMA50 trend UP" if side == "UP" else "EMA20<EMA50 trend DOWN")
    score += 18
    if htf in {"up", "down"}:
        conf.append(f"5m bias {htf.upper()}")
        score += 8
    # Prefer with-trend vs higher TF (market condition), not fixed UP/DOWN favoritism
    if htf15 in {"up", "down"}:
        aligned = (htf15 == "up" and side == "UP") or (htf15 == "down" and side == "DOWN")
        if aligned:
            conf.append(f"15m HTF aligned {htf15.upper()}")
            score += 10
        else:
            conf.append(f"15m HTF {htf15.upper()}")
    elif htf15 == "flat":
        conf.append("15m HTF flat")
    if use_30s:
        conf.append("1m + 30s timing bonus")
        score += 6
    elif shortlist_rank:
        conf.append("1m-rank (shortlist)")
        score += 2

    conf.append(f"ADX {adx_v:.0f}")
    score += 14 if adx_v >= 45 else 11 if adx_v >= 35 else 8

    if ema_atr <= 1.0:
        conf.append("Tight pullback @ EMA20")
        score += 16
    elif ema_atr <= max_ema:
        conf.append("Pullback zone @ EMA20")
        score += 12
    else:
        rejects.append("Away from EMA20")

    if has_reject:
        conf.append(
            f"Bullish rejection ({entry_label})"
            if side == "UP"
            else f"Bearish rejection ({entry_label})"
        )
        score += 18
    elif strong_cont:
        conf.append(
            f"Strong green cont. ({entry_label})"
            if side == "UP"
            else f"Strong red cont. ({entry_label})"
        )
        score += 6 if bal.prefer_rejection else 12
        rejects.append("Continuation — no rejection")
    elif bool(feat["doji"]):
        rejects.append(f"Doji {entry_label}")
        score += 2
    else:
        rejects.append(f"Weak trigger {entry_label}")
        score += 4

    if side == "UP":
        if 42 <= rsi_v <= 65:
            conf.append(f"RSI OK ({rsi_v:.0f})")
            score += 12
        elif 36 <= rsi_v < 42 or 65 < rsi_v <= 72:
            conf.append(f"RSI near ({rsi_v:.0f})")
            score += 6
        elif rsi_v > 75:
            rejects.append(f"RSI stretched ({rsi_v:.0f})")
            score -= 4
        else:
            score += 2
    else:
        if 35 <= rsi_v <= 58:
            conf.append(f"RSI OK ({rsi_v:.0f})")
            score += 12
        elif 28 <= rsi_v < 35 or 58 < rsi_v <= 64:
            conf.append(f"RSI near ({rsi_v:.0f})")
            score += 6
        elif rsi_v < 25:
            rejects.append(f"RSI stretched ({rsi_v:.0f})")
            score -= 4
        else:
            score += 2

    if stoch_turn_ok:
        conf.append(f"Stoch turn {side} ({entry_label})")
        score += 10
    else:
        conf.append(f"Stoch aligned {side}")
        score += 4

    if side == "UP" and price >= bb_hi:
        rejects.append("Late at upper BB")
        score -= 8
    elif side == "DOWN" and price <= bb_lo:
        rejects.append("Late at lower BB")
        score -= 8
    else:
        score += 4

    # Deep BT: mid |chg| 0.0035–0.0045 was cold (42.6%); calm + committed warmer.
    if abs_chg < 0.0035:
        score += 8
        conf.append(f"|chg| calm {abs_chg:.4f}%")
    elif abs_chg >= 0.0045:
        score += 6
        conf.append(f"|chg| committed {abs_chg:.4f}%")
    elif side == "DOWN":
        score -= 4
        rejects.append(f"|chg| mid chop {abs_chg:.4f}%")
    else:
        score += 2

    score_i = int(max(0, min(100, round(score))))
    if shortlist_rank and hard:
        # Soft rank with penalty — still sortable; never qualifies on shortlist
        score_i = int(max(5, min(70, score_i - 6 * len(hard))))

    # ~18h DEMO: UP score≤90 was 0W/4L; every UP win was ≥93. DOWN keeps profile floor.
    up_floor = int(getattr(bal, "up_min_score", 0) or 0)
    side_score_need = max(score_need, up_floor) if side == "UP" else score_need
    qualifies = (score_i >= side_score_need) and not shortlist_rank and not hard

    if qualifies:
        return FtEvalResult(
            action=side,
            score=score_i,
            confidence="high" if score_i >= 78 and has_reject else "medium",
            qualifies=True,
            reason=" + ".join(conf[:4]),
            confluence=conf,
            rejected=rejects[:6],
            hard_blocks=[],
            trend=trend,
            adx=adx_v,
            rsi=rsi_v,
            change_pct=change_pct,
            setup=setup,
            bars_1m=bars,
            bars_30s=bars_30,
            min_score_used=side_score_need,
        )

    if shortlist_rank:
        why = hard[0] if hard else (rejects[0] if rejects else f"score {score_i}")
        return FtEvalResult(
            action="WAIT",
            score=score_i,
            confidence="low",
            qualifies=False,
            reason=f"FT shortlist {side} — {why}",
            confluence=conf,
            rejected=rejects[:6],
            hard_blocks=hard,
            trend=trend,
            adx=adx_v,
            rsi=rsi_v,
            change_pct=change_pct,
            setup=setup,
            bars_1m=bars,
            bars_30s=bars_30,
            min_score_used=score_need,
        )

    why = (
        f"score {score_i}/{side_score_need}"
        if not rejects
        else f"score {score_i}/{side_score_need} · {rejects[0]}"
    )
    return FtEvalResult(
        action="WAIT",
        score=score_i,
        confidence="low",
        qualifies=False,
        reason=f"FT {side} soft-score — {why}",
        confluence=conf,
        rejected=rejects[:6],
        hard_blocks=[f"Need soft-score ≥{side_score_need} (have {score_i})"],
        trend=trend,
        adx=adx_v,
        rsi=rsi_v,
        change_pct=change_pct,
        setup=setup,
        bars_1m=bars,
        bars_30s=bars_30,
        min_score_used=side_score_need,
    )


def _lane_result(
    *,
    setup_id: str,
    regime: str,
    side: str,
    checks: list[tuple[str, bool]],
    indicators: dict[str, float | str | bool],
    bars: int,
    shortlist_rank: bool,
) -> FtEvalResult:
    """Build a transparent setup result from named binary checks."""
    failed = [name for name, ok in checks if not ok]
    passed = [name for name, ok in checks if ok]
    quality = sum(1 for _name, ok in checks if ok) / max(1, len(checks))
    qualifies = not failed and side in {"UP", "DOWN"} and not shortlist_rank
    action = side if qualifies else "WAIT"
    reason = (
        f"{setup_id} {side} · " + " + ".join(passed[:4])
        if qualifies
        else f"{setup_id} near {side} · missing {failed[0] if failed else 'live trigger'}"
    )
    return FtEvalResult(
        action=action,
        score=round(quality * 100),
        confidence="high" if qualifies and quality >= 0.99 else "low",
        qualifies=qualifies,
        reason=reason,
        confluence=passed,
        rejected=failed,
        hard_blocks=failed[:6],
        trend=str(indicators.get("trend") or regime),
        adx=float(indicators.get("adx") or 0.0),
        rsi=float(indicators.get("rsi14") or 50.0),
        change_pct=float(indicators.get("change_pct") or 0.0),
        setup=setup_id,
        bars_1m=bars,
        regime=regime,
        setup_id=setup_id,
        quality=quality,
        block_tags=failed,
        indicators=indicators,
    )


def evaluate_ft_setups(
    df_1m: pd.DataFrame,
    *,
    shortlist_rank: bool = False,
    enabled_setups: set[str] | None = None,
) -> FtEvalResult:
    """
    Evaluate independent 1m setup lanes and return the valid/nearest candidate.

    Unlike the legacy additive score, every lane has a regime and named checks.
    Indicators from unrelated regimes cannot compensate for a missing trigger.
    Input bars are treated as completed bars; the next 1m close is the outcome.
    """
    enabled = (
        {
            "trend_pullback",
            "up_pullback_reclaim_v1",
            "up_pullback_reclaim_v2",
            "momentum_breakout",
            "range_reversal",
            "ot_rsi_law",
            "ot_jp_trend",
        }
        if enabled_setups is None
        else set(enabled_setups)
    )
    bars = 0 if df_1m is None else len(df_1m)
    if bars < MIN_FT_1M_BARS:
        return _wait(
            f"Warming setup history ({bars}/{MIN_FT_1M_BARS})",
            bars=bars,
            blocks=["history"],
        )

    data = df_1m.copy()
    close = data["Close"].astype(float)
    data["ema9"] = _ema(close, 9)
    data["ema20"] = _ema(close, 20)
    data["ema50"] = _ema(close, 50)
    data["atr"] = _atr(data, 14)
    data["adx"] = _adx(data, 14)
    data["rsi14"] = _rsi(close, 14)
    data["rsi4"] = _rsi(close, 4)
    data["rsi5"] = _rsi(close, 5)
    data["bb_lo"], data["bb_mid"], data["bb_hi"] = _bollinger(close)
    data["stoch_k"], data["stoch_d"] = _stoch(data)
    data["macd"], data["macd_signal"], data["macd_hist"] = _macd(close)
    data["kc_mid"] = data["ema20"]
    data["kc_hi"] = data["ema20"] + 1.5 * data["atr"]
    data["kc_lo"] = data["ema20"] - 1.5 * data["atr"]

    last, prev = data.iloc[-1], data.iloc[-2]
    price = float(last["Close"])
    prev_close = float(prev["Close"])
    change_pct = ((price - prev_close) / prev_close * 100.0) if prev_close else 0.0
    adx_v = float(last["adx"]) if not np.isnan(last["adx"]) else 0.0
    atr_v = float(last["atr"]) if not np.isnan(last["atr"]) else 0.0
    rsi14 = float(last["rsi14"]) if not np.isnan(last["rsi14"]) else 50.0
    rsi4 = float(last["rsi4"]) if not np.isnan(last["rsi4"]) else 50.0
    rsi5 = float(last["rsi5"]) if not np.isnan(last["rsi5"]) else 50.0
    rsi5_p = float(prev["rsi5"]) if not np.isnan(prev["rsi5"]) else 50.0
    e9, e20, e50 = (float(last[c]) for c in ("ema9", "ema20", "ema50"))
    macd_h = float(last["macd_hist"])
    macd_prev = float(prev["macd_hist"])
    sk, sd = float(last["stoch_k"]), float(last["stoch_d"])
    sk_p, sd_p = float(prev["stoch_k"]), float(prev["stoch_d"])
    feat = _candle_feats(last)
    htf5 = _htf_bias_5m(data)
    htf15 = _htf_bias_15m(data)
    sr = sr_context(data, price, atr_v)
    base_indicators: dict[str, float | str | bool] = {
        "adx": round(adx_v, 3),
        "rsi14": round(rsi14, 3),
        "rsi4": round(rsi4, 3),
        "rsi5": round(rsi5, 3),
        "stoch_k": round(sk, 3),
        "stoch_d": round(sd, 3),
        "macd_hist": macd_h,
        "macd_hist_prev": macd_prev,
        "change_pct": change_pct,
        "ema_atr": abs(price - e20) / atr_v if atr_v > 0 else 99.0,
        "htf5": htf5 or "unavailable",
        "htf15": htf15 or "unavailable",
        **sr,
    }
    candidates: list[FtEvalResult] = []

    if "trend_pullback" in enabled:
        down = e9 < e20 < e50
        side = "DOWN" if down else "WAIT"
        reject = _rejection(side, feat) if side in {"UP", "DOWN"} else False
        stoch_turn = (
            _stoch_turn(side, sk, sd, sk_p, sd_p)
            if side in {"UP", "DOWN"}
            else False
        )
        color_ok = (
            side == "UP" and bool(feat["bull_close"])
        ) or (side == "DOWN" and bool(feat["bear_close"]))
        htf_ok = (
            side == "WAIT"
            or (htf5 not in {"up", "down"} and htf15 not in {"up", "down"})
            or (
                (side == "UP" and htf5 != "down" and htf15 != "down")
                or (side == "DOWN" and htf5 != "up" and htf15 != "up")
            )
        )
        signed_move = (
            (side == "UP" and change_pct >= 0.003)
            or (side == "DOWN" and change_pct <= -0.003)
        )
        # Asymmetric RSI: UP lab (n=4556) needs ≥55 to approach BE; DOWN keeps
        # mid-line (live DEMO edge already proven).
        directional_rsi = (
            (side == "UP" and rsi14 >= 55.0)
            or (side == "DOWN" and rsi14 <= 50.0)
        )
        # Asymmetric MACD: UP requires sign + acceleration (best durable UP
        # filter: hard+macd_pa ≈53% n=81). DOWN keeps sign-only.
        directional_macd = (
            (side == "UP" and macd_h > 0.0 and macd_h > macd_prev)
            or (side == "DOWN" and macd_h < 0.0)
        )
        swing_hi, swing_lo = _swing_levels(data, 20)
        swing_pos = float("nan")
        if (
            atr_v > 0
            and not np.isnan(swing_hi)
            and not np.isnan(swing_lo)
            and swing_hi > swing_lo
        ):
            swing_pos = (price - swing_lo) / (swing_hi - swing_lo)
        # Asymmetric swing: UP lab prefers ≤0.80 (avoid late chase); DOWN keeps
        # only the true extreme (last ~5%).
        not_edge_chase = (
            side == "WAIT"
            or (
                not np.isnan(swing_pos)
                and (
                    (side == "UP" and swing_pos <= 0.80)
                    or (side == "DOWN" and swing_pos >= 0.05)
                )
            )
        )
        pullback_tight = atr_v > 0 and abs(price - e20) <= 1.6 * atr_v
        # Demo 12412256326–12413103340: sole DOWN reject=False tap (AUDNZD)
        # lost; every DOWN win had a real wick rejection. Do not enter DOWN
        # on stoch-turn alone.
        trigger_ok = (
            reject
            if side == "DOWN"
            else (reject or stoch_turn)
        )
        room_ok = sr_room_ok(side, sr, min_atr=0.6)
        # Session 12416120247–12417197962: 0W/3L DOWN — ADX49.8 blow-off,
        # ema_atr1.08 extension, swing0.06 edge, CHFJPY stoch gap +2.4 into
        # DOWN. Floor 35 for pace; ceiling 48; require stoch still down.
        adx_ok = 35.0 <= adx_v <= 48.0
        # Session 12417326184 / 12417971790: rsi4 3.3 and 10.8 DOWN losses
        # (oversold bounce). Indicator-era rsi4 20–55 → 64% n=42.
        down_rsi4_ok = side != "DOWN" or 20.0 <= rsi4 <= 55.0
        down_rsi14_ok = side != "DOWN" or 32.0 <= rsi14 <= 50.0
        down_stoch_ok = side != "DOWN" or (sk - sd) <= 0.0
        down_ema_ok = side != "DOWN" or (
            atr_v > 0 and abs(price - e20) / atr_v <= 1.2
        )
        # Tighten edge floor (was ≥0.05); 0.06 USDCAD loss this session.
        if side == "DOWN":
            not_edge_chase = (
                not np.isnan(swing_pos) and 0.08 <= swing_pos <= 0.95
            )
        ind = {
            **base_indicators,
            "trend": "down" if down else "sideways",
            "rejection": reject,
            "stoch_turn": stoch_turn,
            "swing_hi": swing_hi,
            "swing_lo": swing_lo,
            "swing_pos": swing_pos,
            "down_rsi4_ok": down_rsi4_ok,
            "down_rsi14_ok": down_rsi14_ok,
            "stoch_gap": sk - sd,
        }
        candidates.append(
            _lane_result(
                setup_id="trend_pullback",
                regime="trend",
                side=side,
                checks=[
                    ("ema_stack", side == "DOWN"),
                    ("adx_35_48", adx_ok),
                    ("pullback_tight", pullback_tight),
                    ("htf_not_opposing", htf_ok),
                    ("signed_move", signed_move),
                    ("directional_rsi", directional_rsi),
                    ("directional_macd", directional_macd),
                    ("matching_candle", color_ok),
                    ("rejection_or_stoch_turn", trigger_ok),
                    ("not_edge_chase", not_edge_chase),
                    ("rsi4_20_55_down", down_rsi4_ok),
                    ("rsi14_32_50_down", down_rsi14_ok),
                    ("stoch_gap_le_0_down", down_stoch_ok),
                    ("ema_atr_le_1.2_down", down_ema_ok),
                    ("sr_room_0.6atr", room_ok),
                ],
                indicators=ind,
                bars=bars,
                shortlist_rank=shortlist_rank,
            )
        )

    if {"up_pullback_reclaim_v1", "up_pullback_reclaim_v2"} & enabled:
        prev_e9 = float(prev["ema9"])
        prev_e20 = float(prev["ema20"])
        prev_e50 = float(prev["ema50"])
        prev_atr = float(prev["atr"]) if not np.isnan(prev["atr"]) else atr_v
        prev_rsi = float(prev["rsi14"]) if not np.isnan(prev["rsi14"]) else 50.0
        prev_feat = _candle_feats(prev)
        bullish_structure = (
            e20 > e50
            and price > e50
            and prev_e20 > prev_e50
            and prev_e9 >= prev_e20 * 0.998
        )
        # 0.50 ATR (was 0.35): live hunter near-missed real pullbacks that
        # tagged ema20 a bit wide, which starved UP DEMO frequency.
        controlled_retrace = (
            prev_atr > 0
            and float(prev["Low"]) <= prev_e20 + 0.50 * prev_atr
            and float(prev["Close"]) >= prev_e50
        )
        rejection = _rejection("UP", prev_feat)
        reclaimed = bool(feat["bull_close"]) and (
            price > float(prev["High"])
            or (float(prev["Close"]) <= prev_e20 and price > e20)
        )
        rsi_recovery = rsi14 >= 50.0 and rsi14 > prev_rsi
        macd_turn = macd_h > macd_prev
        # Demo 124102… and 124109…: chase RSI14≥58 and dead wash RSI14<32
        # (NZDJPY loss) both failed; keep reclaim in the washed-but-alive band.
        rsi14_not_chasing = rsi14 <= 58.0
        rsi14_not_dead = rsi14 >= 32.0
        rsi4_not_hot = rsi4 <= 75.0
        up_htf_ok = htf5 != "down" and htf15 != "down"
        up_adx_ok = 20.0 <= adx_v <= 50.0
        up_extension_ok = atr_v > 0 and abs(price - e20) <= 1.0 * atr_v
        up_swing_hi, up_swing_lo = _swing_levels(data, 20)
        up_swing_pos = float("nan")
        if (
            atr_v > 0
            and not np.isnan(up_swing_hi)
            and not np.isnan(up_swing_lo)
            and up_swing_hi > up_swing_lo
        ):
            up_swing_pos = (price - up_swing_lo) / (up_swing_hi - up_swing_lo)
        up_not_chasing = not np.isnan(up_swing_pos) and up_swing_pos <= 0.85
        up_room_ok = sr_room_ok("UP", sr, min_atr=0.6)
        up_ind = {
            **base_indicators,
            "trend": "up",
            "rejection": rejection,
            "reclaim_micro_high": reclaimed,
            "prev_ema9": prev_e9,
            "prev_ema20": prev_e20,
            "prev_ema50": prev_e50,
            "swing_hi": up_swing_hi,
            "swing_lo": up_swing_lo,
            "swing_pos": up_swing_pos,
        }
        if "up_pullback_reclaim_v1" in enabled:
            candidates.append(
                _lane_result(
                    setup_id="up_pullback_reclaim_v1",
                    regime="up_reclaim",
                    side="UP" if bullish_structure else "WAIT",
                    checks=[
                        ("bullish_pullback_structure", bullish_structure),
                        ("controlled_retrace_ema20", controlled_retrace),
                        ("lower_wick_rejection", rejection),
                        ("micro_high_reclaim", reclaimed),
                        ("rsi_neutral_recovery", rsi_recovery),
                        ("macd_slope_turn", macd_turn),
                        ("adx_20_50", up_adx_ok),
                        ("extension_le_1.0atr", up_extension_ok),
                        ("not_near_swing_high", up_not_chasing),
                        ("htf_not_opposing", up_htf_ok),
                        ("sr_room_0.6atr", up_room_ok),
                    ],
                    indicators=up_ind,
                    bars=bars,
                    shortlist_rank=shortlist_rank,
                )
            )

        if "up_pullback_reclaim_v2" in enabled:
            prev_body_high = max(float(prev["Open"]), float(prev["Close"]))
            body_reclaim = bool(feat["bull_close"]) and price > prev_body_high
            # Demo 12410736928 / 59416 / 10906235: body-only reclaim without
            # wick rejection is too weak for 1m FT.
            pullback_end = rejection and body_reclaim
            # Live DEMO 12414898631–12415476438 + 12416163337:
            # stoch_gap≥5 + rsi52–60 held; late swing chase (NZDUSD 0.83)
            # lost while strong-gap reclaim (EURCAD gap+20 swing0.86) won.
            # Tiered swing: ≤0.80 always, or ≤0.88 only with gap≥15.
            ema_atr_v = float(base_indicators["ema_atr"])
            stoch_gap = sk - sd
            stoch_turning_up = stoch_gap >= 5.0 and sk < 80.0
            v2_rsi14_ok = 52.0 <= rsi14 <= 58.0
            v2_rsi4_ok = rsi4 <= 65.0
            v2_ema_atr_ok = ema_atr_v <= 0.7
            v2_adx_ok = adx_v < 50.0
            if np.isnan(up_swing_pos):
                v2_not_chasing = False
            elif up_swing_pos <= 0.80:
                v2_not_chasing = True
            else:
                v2_not_chasing = up_swing_pos <= 0.88 and stoch_gap >= 15.0
            v2_room_ok = (
                float(sr.get("opposing_headroom_up_atr", 0.0)) >= 0.6
            )
            candidates.append(
                _lane_result(
                    setup_id="up_pullback_reclaim_v2",
                    regime="up_reclaim",
                    side="UP" if bullish_structure else "WAIT",
                    checks=[
                        ("bullish_pullback_structure", bullish_structure),
                        ("controlled_retrace_ema20", controlled_retrace),
                        ("lower_wick_rejection", rejection),
                        ("previous_body_reclaim", body_reclaim),
                        ("pullback_end_pattern", pullback_end),
                        ("stoch_gap_ge_5", stoch_turning_up),
                        ("rsi14_52_58", v2_rsi14_ok),
                        ("rsi4_le_65", v2_rsi4_ok),
                        ("ema_atr_le_0.7", v2_ema_atr_ok),
                        ("adx_lt_50", v2_adx_ok),
                        ("not_near_swing_high", v2_not_chasing),
                        ("htf_not_opposing", up_htf_ok),
                        ("opposing_room_0.6atr", v2_room_ok),
                    ],
                    indicators={
                        **up_ind,
                        "previous_body_high": prev_body_high,
                        "pullback_end_pattern": pullback_end,
                        "stoch_turning_up": stoch_turning_up,
                        "stoch_gap": stoch_gap,
                        "rsi14_52_58": v2_rsi14_ok,
                        "rsi4_le_65": v2_rsi4_ok,
                        "ema_atr_le_0.7": v2_ema_atr_ok,
                        "macd_turn": macd_turn,
                    },
                    bars=bars,
                    shortlist_rank=shortlist_rank,
                )
            )

    ema_atr = float(base_indicators["ema_atr"])

    if "momentum_breakout" in enabled:
        up = price > float(last["kc_hi"])
        down = price < float(last["kc_lo"])
        side = "UP" if up else "DOWN" if down else "WAIT"
        macd_ok = (
            side == "UP" and macd_h > 0 and macd_h > macd_prev
        ) or (side == "DOWN" and macd_h < 0 and macd_h < macd_prev)
        rsi_ok = (side == "UP" and rsi14 > 52) or (side == "DOWN" and rsi14 < 48)
        color_ok = (
            side == "UP" and bool(feat["bull_close"])
        ) or (side == "DOWN" and bool(feat["bear_close"]))
        htf_ok = (
            side == "UP" and htf5 != "down"
        ) or (side == "DOWN" and htf5 != "up")
        # Session evidence: momentum 0W/2L live under new S/R; keep diagnostic
        # but refuse exhaustion chases (ADX≥50 / ema_atr≥1.5 / |chg|≥0.02).
        not_overextended = atr_v > 0 and ema_atr <= 1.5
        not_exhausted = adx_v < 50.0
        signed_move = (
            0.003 <= abs(change_pct) < 0.02
            and (
                (side == "UP" and change_pct > 0)
                or (side == "DOWN" and change_pct < 0)
            )
        )
        broke_level = sr_level_broken(side, price, data, atr_v, max_beyond_atr=1.0)
        room_ok = sr_room_ok(side, sr, min_atr=0.5)
        ind = {
            **base_indicators,
            "trend": "up" if side == "UP" else "down" if side == "DOWN" else "sideways",
            "kc_hi": float(last["kc_hi"]),
            "kc_lo": float(last["kc_lo"]),
            "level_broken": broke_level,
        }
        candidates.append(
            _lane_result(
                setup_id="momentum_breakout",
                regime="expansion",
                side=side,
                checks=[
                    ("keltner_break", side in {"UP", "DOWN"}),
                    ("adx_25_50", 25.0 <= adx_v < 50.0),
                    ("macd_acceleration", macd_ok),
                    ("rsi50_confirm", rsi_ok),
                    ("matching_candle", color_ok),
                    ("htf_not_opposing", htf_ok),
                    ("extension_le_1.5atr", not_overextended),
                    ("signed_move_band", signed_move),
                    ("not_exhausted", not_exhausted),
                    ("sr_level_broken", broke_level),
                    ("sr_room_0.5atr", room_ok),
                ],
                indicators=ind,
                bars=bars,
                shortlist_rank=shortlist_rank,
            )
        )

    if "range_reversal" in enabled:
        up = (
            float(prev["Low"]) <= float(prev["bb_lo"])
            and price > float(last["bb_lo"])
        )
        down = (
            float(prev["High"]) >= float(prev["bb_hi"])
            and price < float(last["bb_hi"])
        )
        side = "UP" if up else "DOWN" if down else "WAIT"
        rsi_turn = (
            side == "UP" and float(prev["rsi4"]) <= 20 < rsi4
        ) or (side == "DOWN" and float(prev["rsi4"]) >= 80 > rsi4)
        stoch_turn = (
            _stoch_turn(side, sk, sd, sk_p, sd_p)
            if side in {"UP", "DOWN"}
            else False
        )
        color_ok = (
            side == "UP" and bool(feat["bull_close"])
        ) or (side == "DOWN" and bool(feat["bear_close"]))
        # Range fades that fight HTF structure lost 2 of 3 this session.
        htf_ok = (
            side == "WAIT"
            or (htf5 not in {"up", "down"} and htf15 not in {"up", "down"})
            or (
                (side == "UP" and htf5 != "down" and htf15 != "down")
                or (side == "DOWN" and htf5 != "up" and htf15 != "up")
            )
        )
        # Fade only when a strong zone visibly holds: wick enters the zone and
        # the completed candle closes back away from it.
        at_structure = sr_rejection_holds(side, data, atr_v)
        room_ok = sr_room_ok(side, sr, min_atr=0.8)
        ind = {
            **base_indicators,
            "trend": "range",
            "bb_lo": float(last["bb_lo"]),
            "bb_hi": float(last["bb_hi"]),
            "at_swing_sr": at_structure,
        }
        candidates.append(
            _lane_result(
                setup_id="range_reversal",
                regime="range",
                side=side,
                checks=[
                    ("adx_lt_30", adx_v < 30.0),
                    ("bb_reentry", side in {"UP", "DOWN"}),
                    ("rsi4_exit_extreme", rsi_turn),
                    ("stoch_turn", stoch_turn),
                    ("matching_candle", color_ok),
                    ("htf_not_opposing", htf_ok),
                    ("at_swing_sr", at_structure),
                    ("sr_room_0.8atr", room_ok),
                ],
                indicators=ind,
                bars=bars,
                shortlist_rank=shortlist_rank,
            )
        )

    # Session 12424903175–12425185322 (2.92h, 10.3/hr, 46.4% WR):
    # UP 2W/8L (20%). DOWN 11W/7L (61%). DOWN + HTF15 align 10W/3L (76.9%)
    # at ~4.5/hr. ot_smart_rsi10 was 1W/4L — not live. Keep OT trigger +
    # candle + HTF15 only; do not restack the gates that starved earlier.

    if "ot_rsi_law" in enabled:
        up_cross = rsi5_p < 30.0 <= rsi5
        dn_cross = rsi5_p > 70.0 >= rsi5
        side = "UP" if up_cross else "DOWN" if dn_cross else "WAIT"
        color_ok = (
            (side == "UP" and bool(feat["bull_close"]))
            or (side == "DOWN" and bool(feat["bear_close"]))
        )
        htf15_ok = side == "WAIT" or (htf15 or "") == side.lower()
        candidates.append(
            _lane_result(
                setup_id="ot_rsi_law",
                regime="ot_rsi_law",
                side=side,
                checks=[
                    ("rsi5_exit_extreme", side in {"UP", "DOWN"}),
                    ("matching_candle", color_ok),
                    ("htf15_align", htf15_ok),
                ],
                indicators={
                    **base_indicators,
                    "trend": "reclaim" if side == "UP" else "fade" if side == "DOWN" else "wait",
                    "rsi5_prev": round(rsi5_p, 3),
                },
                bars=bars,
                shortlist_rank=shortlist_rank,
            )
        )

    if "ot_jp_trend" in enabled:
        rsi14_prev = (
            float(prev["rsi14"]) if not np.isnan(prev["rsi14"]) else 50.0
        )
        up_cross = rsi14_prev < 50.0 <= rsi14
        dn_cross = rsi14_prev > 50.0 >= rsi14
        side = "UP" if up_cross else "DOWN" if dn_cross else "WAIT"
        color_ok = (
            (side == "UP" and bool(feat["bull_close"]))
            or (side == "DOWN" and bool(feat["bear_close"]))
        )
        htf15_ok = side == "WAIT" or (htf15 or "") == side.lower()
        candidates.append(
            _lane_result(
                setup_id="ot_jp_trend",
                regime="ot_jp_trend",
                side=side,
                checks=[
                    ("rsi14_cross_50", side in {"UP", "DOWN"}),
                    ("matching_candle", color_ok),
                    ("htf15_align", htf15_ok),
                ],
                indicators={
                    **base_indicators,
                    "trend": "up" if side == "UP" else "down" if side == "DOWN" else "wait",
                    "rsi14_prev": round(rsi14_prev, 3),
                },
                bars=bars,
                shortlist_rank=shortlist_rank,
            )
        )

    if not candidates:
        return _wait("No enabled setup lanes", bars=bars, blocks=["disabled"])
    valid = [c for c in candidates if c.qualifies]
    if valid:
        # Prefer the dedicated UP reclaim lane over legacy/diagnostic lanes when
        # quality ties (v1 previously beat v2 on confluence count alone).
        lane_priority = {
            "ot_rsi_law": 5,
            "ot_jp_trend": 4,
            "up_pullback_reclaim_v2": 3,
            "trend_pullback": 2,
            "up_pullback_reclaim_v1": 1,
        }
        return max(
            valid,
            key=lambda c: (
                c.quality,
                lane_priority.get(c.setup_id or "", 0),
                len(c.confluence),
            ),
        )
    # Near-ready routing: fewest missing independent checks, then quality.
    return min(candidates, key=lambda c: (len(c.block_tags), -c.quality))
