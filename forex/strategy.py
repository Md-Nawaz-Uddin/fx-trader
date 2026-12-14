# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Back-compat wrapper. New code should call forex.setups."""

from __future__ import annotations

import pandas as pd

from forex.setups import Signal, evaluate, evaluate_any


def signal_from_15m(
    ticker: str,
    df_1m: pd.DataFrame,
    *,
    loc_1m: int | None = None,
) -> Signal | None:
    return evaluate(
        ticker,
        df_1m,
        loc_1m=loc_1m,
        setup_id="ema_pullback",
        tf_rule="15min",
    )


def best_signal(
    ticker: str,
    df_1m: pd.DataFrame,
    *,
    loc_1m: int | None = None,
) -> Signal | None:
    return evaluate_any(ticker, df_1m, loc_1m=loc_1m)
