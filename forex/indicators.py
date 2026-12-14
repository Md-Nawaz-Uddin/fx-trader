# AI-Generated Code - 2026-09-18 - Cursor Grok 4.6
"""Indicators for adaptive Forex TFs (5m / 15m / 1h).

Includes classic EMA/ADX/MACD plus OT Market ports: SMA stack, Williams %R,
CCI, Ichimoku, Parabolic SAR, Heikin Ashi.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forex.config import (
    ATR_PERIOD,
    DONCHIAN,
    EMA_FAST,
    EMA_SLOW,
    OT_CCI_PERIOD,
    OT_ICHIMOKU_KIJUN,
    OT_ICHIMOKU_SENKOU_B,
    OT_ICHIMOKU_TENKAN,
    OT_SMA_FAST,
    OT_SMA_MID,
    OT_SMA_SLOW,
    OT_WILLR_PERIOD,
)


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(int(window)).mean()


def atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    prev = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev).abs(), (low - prev).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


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


def macd(series: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    line = ema(series, 12) - ema(series, 26)
    signal = ema(line, 9)
    return line, signal, line - signal


def williams_r(df: pd.DataFrame, period: int = OT_WILLR_PERIOD) -> pd.Series:
    """Williams %R: 0 = overbought extreme, −100 = oversold extreme."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)
    hh = high.rolling(int(period)).max()
    ll = low.rolling(int(period)).min()
    span = (hh - ll).replace(0, np.nan)
    return -100.0 * (hh - close) / span


def cci(df: pd.DataFrame, period: int = OT_CCI_PERIOD) -> pd.Series:
    """Commodity Channel Index (typical price vs SMA)."""
    tp = (
        df["High"].astype(float) + df["Low"].astype(float) + df["Close"].astype(float)
    ) / 3.0
    n = int(period)
    mid = tp.rolling(n).mean()
    # Mean absolute deviation without Python apply (lab walks thousands of bars).
    mad = (tp - mid).abs().rolling(n).mean()
    return (tp - mid) / (0.015 * mad.replace(0, np.nan))


def ichimoku(
    df: pd.DataFrame,
    *,
    tenkan: int = OT_ICHIMOKU_TENKAN,
    kijun: int = OT_ICHIMOKU_KIJUN,
    senkou_b: int = OT_ICHIMOKU_SENKOU_B,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Tenkan, Kijun, Senkou Span A, Senkou Span B (cloud edges, unshifted)."""
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    tenkan_sen = (high.rolling(int(tenkan)).max() + low.rolling(int(tenkan)).min()) / 2.0
    kijun_sen = (high.rolling(int(kijun)).max() + low.rolling(int(kijun)).min()) / 2.0
    span_a = (tenkan_sen + kijun_sen) / 2.0
    span_b = (high.rolling(int(senkou_b)).max() + low.rolling(int(senkou_b)).min()) / 2.0
    return tenkan_sen, kijun_sen, span_a, span_b


def parabolic_sar(
    df: pd.DataFrame, *, af: float = 0.02, max_af: float = 0.2
) -> pd.Series:
    """Classic Parabolic SAR (Wilder). Used by Kind Martin / Jack Tar ports."""
    high = df["High"].astype(float).to_numpy()
    low = df["Low"].astype(float).to_numpy()
    n = len(df)
    out = np.full(n, np.nan)
    if n < 2:
        return pd.Series(out, index=df.index)
    bull = True
    ep = float(high[0])
    sar = float(low[0])
    accel = af
    out[0] = sar
    for i in range(1, n):
        prev_sar = sar
        if bull:
            sar = prev_sar + accel * (ep - prev_sar)
            sar = min(sar, float(low[i - 1]), float(low[i - 2]) if i >= 2 else float(low[i - 1]))
            if float(low[i]) < sar:
                bull = False
                sar = ep
                ep = float(low[i])
                accel = af
            else:
                if float(high[i]) > ep:
                    ep = float(high[i])
                    accel = min(max_af, accel + af)
        else:
            sar = prev_sar + accel * (ep - prev_sar)
            sar = max(sar, float(high[i - 1]), float(high[i - 2]) if i >= 2 else float(high[i - 1]))
            if float(high[i]) > sar:
                bull = True
                sar = ep
                ep = float(high[i])
                accel = af
            else:
                if float(low[i]) < ep:
                    ep = float(low[i])
                    accel = min(max_af, accel + af)
        out[i] = sar
    return pd.Series(out, index=df.index)


def heikin_ashi(df: pd.DataFrame) -> pd.DataFrame:
    """Heikin Ashi OHLC (Japanese Trend / Chasing the Trend fidelity)."""
    o = df["Open"].astype(float).to_numpy()
    h = df["High"].astype(float).to_numpy()
    l = df["Low"].astype(float).to_numpy()
    c = df["Close"].astype(float).to_numpy()
    n = len(df)
    ha_c = (o + h + l + c) / 4.0
    ha_o = np.empty(n)
    ha_o[0] = (o[0] + c[0]) / 2.0
    for i in range(1, n):
        ha_o[i] = (ha_o[i - 1] + ha_c[i - 1]) / 2.0
    ha_h = np.maximum.reduce([h, ha_o, ha_c])
    ha_l = np.minimum.reduce([l, ha_o, ha_c])
    return pd.DataFrame(
        {"Open": ha_o, "High": ha_h, "Low": ha_l, "Close": ha_c},
        index=df.index,
    )


def resample_ohlc(df_1m: pd.DataFrame, rule: str) -> pd.DataFrame:
    if df_1m is None or df_1m.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    out = df_1m.resample(rule).agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def htf_bias(df_1m: pd.DataFrame, rule: str) -> str:
    htf = resample_ohlc(df_1m, rule)
    if len(htf) < 20:
        return "flat"
    close = htf["Close"].astype(float)
    fast = float(ema(close, 8).iloc[-1])
    slow = float(ema(close, 21).iloc[-1])
    px = float(close.iloc[-1])
    if fast > slow and px >= slow:
        return "up"
    if fast < slow and px <= slow:
        return "down"
    return "flat"


HTF_MIN_BARS = 20


def htf_bias_series(df_1m: pd.DataFrame, rule: str) -> pd.Series:
    """HTF bias as it is known when each HTF bar OPENS.

    The value at a bar's label is computed from the HTF bars that closed
    before it, so the bar still forming never votes. This is the one
    definition: the lab walks it and the runner scores with it. Until
    2026-11-23 the runner used the forming bar as well, and a single spike
    flipped its bias inside the bar (NQ #372374858 bought "HTF up" on a tape
    where the last closed 15m bar still read down).
    """
    htf = resample_ohlc(df_1m, rule)
    if htf.empty:
        return pd.Series(dtype=object)
    close = htf["Close"].astype(float)
    fast = ema(close, 8)
    slow = ema(close, 21)
    bias = pd.Series("flat", index=htf.index, dtype=object)
    bias[(fast > slow) & (close >= slow)] = "up"
    bias[(fast < slow) & (close <= slow)] = "down"
    if len(bias) >= 1:
        bias.iloc[: HTF_MIN_BARS - 1] = "flat"
    return bias.shift(1).fillna("flat")


def htf_bias_closed(series: pd.Series | None, bar_open: pd.Timestamp) -> str:
    """Bias for a signal bar that opened at ``bar_open`` (closed HTF bars only)."""
    if series is None or len(series) == 0:
        return "flat"
    ts = pd.Timestamp(bar_open)
    if ts.tzinfo is None and series.index.tz is not None:
        ts = ts.tz_localize(series.index.tz)
    i = int(series.index.searchsorted(ts, side="right")) - 1
    return "flat" if i < 0 else str(series.iloc[i])


def annotate(df_tf: pd.DataFrame) -> pd.DataFrame:
    out = df_tf.copy()
    close = out["Close"].astype(float)
    out["ema_fast"] = ema(close, EMA_FAST)
    out["ema_slow"] = ema(close, EMA_SLOW)
    out["atr"] = atr(out, ATR_PERIOD)
    out["adx"] = adx(out, 14)
    out["rsi"] = rsi(close, 14)
    _l, _s, hist = macd(close)
    out["macd_line"] = _l
    out["macd_hist"] = hist
    out["don_hi"] = out["High"].rolling(DONCHIAN).max().shift(1)
    out["don_lo"] = out["Low"].rolling(DONCHIAN).min().shift(1)
    out["swing_hi"] = out["High"].rolling(8).max().shift(1)
    out["swing_lo"] = out["Low"].rolling(8).min().shift(1)
    # OT Market ports
    out["sma_fast"] = sma(close, OT_SMA_FAST)
    out["sma_mid"] = sma(close, OT_SMA_MID)
    out["sma_slow"] = sma(close, OT_SMA_SLOW)
    out["willr"] = williams_r(out, OT_WILLR_PERIOD)
    out["cci"] = cci(out, OT_CCI_PERIOD)
    tenkan, kijun, span_a, span_b = ichimoku(out)
    out["tenkan"] = tenkan
    out["kijun"] = kijun
    out["span_a"] = span_a
    out["span_b"] = span_b
    out["psar"] = parabolic_sar(out)
    return out
