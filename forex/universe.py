# AI-Generated Code - 2026-09-19 - Cursor Grok 4.6
"""Olymp Trade Forex/CFD book — FX, stocks, metals, crypto, indices, ETFs, composites.

Spot / CFD ids only. Never FT OTC (EURUSD_OTC, Gold OTC, …).
Tickers are OT wire ids confirmed on the live catalog (2026-09-19).
"""

from __future__ import annotations

import re

# name, OT WS ticker, class, extra aliases (tried in order; ticker first)
WATCHLIST: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    # --- FX ---
    ("EUR/USD", "EURUSD", "fx", ()),
    ("GBP/USD", "GBPUSD", "fx", ()),
    ("USD/JPY", "USDJPY", "fx", ()),
    ("USD/CHF", "USDCHF", "fx", ()),
    ("USD/CAD", "USDCAD", "fx", ()),
    ("AUD/USD", "AUDUSD", "fx", ()),
    ("NZD/USD", "NZDUSD", "fx", ()),
    ("EUR/GBP", "EURGBP", "fx", ()),
    ("EUR/JPY", "EURJPY", "fx", ()),
    ("EUR/AUD", "EURAUD", "fx", ()),
    ("EUR/CAD", "EURCAD", "fx", ()),
    ("EUR/CHF", "EURCHF", "fx", ()),
    ("EUR/NZD", "EURNZD", "fx", ()),
    ("GBP/JPY", "GBPJPY", "fx", ()),
    ("GBP/AUD", "GBPAUD", "fx", ()),
    ("GBP/CAD", "GBPCAD", "fx", ()),
    ("GBP/CHF", "GBPCHF", "fx", ()),
    ("GBP/NZD", "GBPNZD", "fx", ()),
    ("AUD/CAD", "AUDCAD", "fx", ()),
    ("AUD/CHF", "AUDCHF", "fx", ()),
    ("AUD/JPY", "AUDJPY", "fx", ()),
    ("CAD/CHF", "CADCHF", "fx", ()),
    ("CAD/JPY", "CADJPY", "fx", ()),
    ("CHF/JPY", "CHFJPY", "fx", ()),
    ("NZD/CHF", "NZDCHF", "fx", ()),
    ("NZD/JPY", "NZDJPY", "fx", ()),
    # --- metals ---
    ("Gold", "XAUUSD", "metal", ()),
    ("Silver", "XAGUSD", "metal", ()),
    # --- crypto (OT wire ids from catalog) ---
    ("Bitcoin", "Bitcoin", "crypto", ("BTC", "BTCUSD")),
    ("Ethereum", "ETHUSD", "crypto", ()),
    ("Litecoin", "LTCUSD", "crypto", ()),
    ("Avax", "AVXUSD", "crypto", ()),
    ("Chainlink", "LNKUSD", "crypto", ()),
    ("Polygon", "POLUSD", "crypto", ()),
    ("Tezos", "XTZUSD", "crypto", ()),
    ("Toncoin", "TONUSD", "crypto", ("TON",)),
    ("Vaulta", "AUSD", "crypto", ()),
    ("Ripple", "XRPUSD", "crypto", ()),
    ("Solana", "SOLUSD", "crypto", ()),
    # --- commodities ---
    ("WTI Crude", "WTI", "commodity", ()),
    ("Natural Gas", "NG", "commodity", ()),
    # --- indices ---
    ("Dow Jones", "YM", "index", ()),
    ("NASDAQ", "NQ", "index", ()),
    ("S&P 500", "ES", "index", ()),
    ("EURO STOXX 50", "FESX", "index", ()),
    ("FTSE 100", "Z", "index", ()),
    ("CAC 40", "FCE", "index", ()),
    ("DAX", "FDAX", "index", ()),
    ("Hang Seng", "HSI", "index", ()),
    # --- composite indices (OT Market movers) ---
    ("Asia Composite Index", "ASIA_X", "composite", ()),
    ("Europe Composite Index", "EUROPE_X", "composite", ()),
    ("Compound Index", "CMDTY_X", "composite", ()),
    # --- US / EU stocks ---
    ("Apple", "AAPL", "stock", ()),
    ("Tesla", "TSLA", "stock", ()),
    ("Amazon", "AMZN", "stock", ()),
    ("Microsoft", "MSFT", "stock", ()),
    ("Alphabet", "GOOGL", "stock", ()),
    ("Meta", "FB", "stock", ()),
    ("Nvidia", "NVDA", "stock", ()),
    ("Netflix", "NFLX", "stock", ()),
    ("Boeing", "BA", "stock", ()),
    ("Coca-Cola", "KO", "stock", ()),
    ("Visa", "V", "stock", ()),
    ("BMW", "BMW", "stock", ()),
    ("IBM", "IBM", "stock", ()),
    ("McDonald's", "MCD", "stock", ()),
    ("Salesforce", "CRM", "stock", ()),
    ("PepsiCo", "PEPSICO", "stock", ()),
    ("Goldman Sachs", "GS", "stock", ()),
    # --- ETFs ---
    ("SPDR S&P 500", "SPY", "etf", ()),
    ("ETF U.S. Real Estate", "IYR", "etf", ()),
    ("ETF NASDAQ Reversal 2x", "QID", "etf", ()),
    ("iShares Bitcoin Trust", "IBIT", "etf", ()),
)

# Back-compat for older tests: currency rows as (name, ticker, ot_title)
FX_WATCHLIST: tuple[tuple[str, str, str], ...] = tuple(
    (name, ticker, name) for name, ticker, cls, _a in WATCHLIST if cls == "fx"
)

_CLASS_BY_TICKER: dict[str, str] = {t: c for _n, t, c, _a in WATCHLIST}

# OT ids that are case-sensitive on the wire (catalog uses mixed case).
_WIRE_CASE: dict[str, str] = {
    "BITCOIN": "Bitcoin",
    "BTC": "Bitcoin",
    "BTCUSD": "Bitcoin",
}


def spot_ticker(raw: str) -> str:
    t = re.sub(r"[^A-Za-z0-9_]", "", raw or "")
    if not t:
        return ""
    for suffix in ("_OTC", "OTC"):
        if t.upper().endswith(suffix):
            t = t[: -len(suffix)]
    key = t.upper()
    if key in _WIRE_CASE:
        return _WIRE_CASE[key]
    # Preserve underscore composites (ASIA_X) while uppercasing letters.
    return "".join(ch.upper() if ch.isalpha() else ch for ch in t)


def spot_aliases(ticker: str, extra: tuple[str, ...] = ()) -> list[str]:
    """OT Forex/CFD subscribe ids. Never include *_OTC."""
    out: list[str] = []
    for raw in (ticker, *extra):
        a = spot_ticker(raw)
        if not a or "OTC" in a.upper():
            continue
        if a not in out:
            out.append(a)
    return out


def asset_class_for(ticker: str) -> str:
    t = spot_ticker(ticker)
    if t in _CLASS_BY_TICKER:
        return _CLASS_BY_TICKER[t]
    if t in {"XAUUSD", "XAGUSD", "XAUEUR", "XAGEUR"}:
        return "metal"
    if t in {"WTI", "NG", "BRENT", "COPPER"}:
        return "commodity"
    if t in {"US100", "US30", "US500", "GER30", "UK100", "JP225", "HSI", "YM", "NQ", "ES", "FESX", "FCE", "FDAX", "Z"}:
        return "index"
    if t in {"ASIA_X", "EUROPE_X", "CMDTY_X"} or t.endswith("_X"):
        return "composite"
    if t in {"Bitcoin", "ETHUSD", "LTCUSD", "AVXUSD", "LNKUSD", "POLUSD", "XTZUSD", "TONUSD", "AUSD", "XRPUSD", "SOLUSD"}:
        return "crypto"
    if t.endswith("USD") and len(t) <= 7 and t[:3].isalpha():
        # ETHUSD, AVXUSD, …
        return "crypto"
    if re.fullmatch(r"[A-Z]{6}", t):
        return "fx"
    return "other"


def hunt_allowed(ticker: str) -> bool:
    """DEMO/hunt: full spot CFD book (FX, metals, stocks, …). Never OTC."""
    from forex.config import HUNT_CLASSES

    return asset_class_for(ticker) in HUNT_CLASSES


# Confirmed on this account's OT Forex/CFD socket (2026-09-15 force-fetch).
EXTRA_FX: tuple[tuple[str, str], ...] = (
    ("USD/SGD", "USDSGD"),
    ("USD/MXN", "USDMXN"),
    ("USD/TRY", "USDTRY"),
)

# Always prefer these in SCAN wake / hunt priority (liquid or 24h).
PRIORITY_WAKE: tuple[str, ...] = (
    "XAUUSD",
    "XAGUSD",
    "Bitcoin",
    "ETHUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCHF",
    "AUDUSD",
    "USDCAD",
    "EURJPY",
    "EURCHF",
    "GBPCHF",
    "NZDCHF",
    "YM",
    "NQ",
    "ASIA_X",
    "EUROPE_X",
    "CMDTY_X",
    "AVXUSD",
    "LNKUSD",
    "POLUSD",
    "LTCUSD",
    "SOLUSD",
    "XRPUSD",
)


def search_jobs() -> list[tuple[str, list[str]]]:
    """Full spot CFD book: static WATCHLIST + EXTRA_FX (no OTC / toxic)."""
    from forex.risk import is_toxic

    jobs: list[tuple[str, list[str]]] = []
    seen: set[str] = set()
    for _name, ticker, _cls, extra in WATCHLIST:
        if is_toxic(ticker):
            continue
        aliases = spot_aliases(ticker, extra)
        if not aliases or any("OTC" in a.upper() for a in aliases):
            continue
        if ticker in seen:
            continue
        seen.add(ticker)
        jobs.append((ticker, aliases))
    for _name, ticker in EXTRA_FX:
        if is_toxic(ticker) or ticker in seen:
            continue
        aliases = spot_aliases(ticker)
        if not aliases:
            continue
        seen.add(ticker)
        jobs.append((ticker, aliases))
    return jobs


def hunt_tickers() -> list[str]:
    return [t for t, _a in search_jobs() if hunt_allowed(t)]


def extended_watch_tickers() -> list[str]:
    """Alias for hunt universe size checks."""
    return hunt_tickers()
