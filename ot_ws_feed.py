# AI-Generated Code - 2026-08-07 - Cursor
"""
Olymp Trade WebSocket price feed (unofficial community protocol).

Real price sources (from live captures):
  e:1  → {"p":"EURGBP_OTC","q":0.84715}                 live tick
  e:10 → {"p":"EURGBP_OTC","candles":[{"close":…}]}     candle snapshot

Dual sockets with make-before-break + shared coordinator:
  • Only ONE socket refreshes at a time
  • New connection must deliver a price BEFORE old one closes
  • Local silence while peer is live → re-subscribe only (no teardown)

Demo / education only. Token in .ot_access_token — do not commit.
See https://chipadevteam.github.io/OlympTradeAPI/api-reference.html
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import string
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

TOKEN_PATH = Path(__file__).resolve().parent / ".ot_access_token"
PROFILE_DIR = Path(__file__).resolve().parent / ".ot_browser_profile"
DEBUG_PATH = Path(__file__).resolve().parent / ".ot_ws_debug.log"
MARKET_CACHE_PATH = Path(__file__).resolve().parent / ".ot_market_catalog.json"

WS_URIS = [
    "wss://ws.olymptrade.com/otp?cid_ver=1&cid_app=web%40OlympTrade%402025.3.26878%4026878"
    "&cid_device=%40%40desktop&cid_os=linux",
    "wss://ws.olymptrade.com/otp?cid_ver=1&cid_app=web%40OlympTrade%402025.2.26123%4026123"
    "&cid_device=%40%40desktop&cid_os=linux",
]

ORIGIN = "https://olymptrade.com"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
)

E_TICK = 1
E_GET_CANDLES = 10
E_GET_CANDLES_RESP = 1003
E_SUBSCRIBE_TICKS = 12
E_SUBSCRIBE_TICKS_REL = 280
E_PING = 90
E_SUBSCRIBE_EVENTS = 98
E_SELECT_ASSET = 95
E_FT_CATALOG = 70

PRICE_EVENTS = {E_TICK, E_GET_CANDLES, E_GET_CANDLES_RESP}

FT_PAYOUT_KEYS = (
    "payout",
    "payout_pct",
    "payout_percent",
    "profitability",
    "profitability_pct",
    "profit_percent",
    "return_percent",
    "win_percent",
)


@dataclass(frozen=True)
class OtMarketAsset:
    """One currently offered Fixed Time instrument."""

    ticker: str
    title: str
    ot_name: str
    asset_class: str
    payout_pct: float
    aliases: tuple[str, ...] = ()
    locked: bool = False
    source: str = "live"
    fetched_at: float = 0.0


def _walk_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)


def _payout_pct(item: dict) -> float | None:
    """Read an FT payout without mistaking Stocks-mode fees for profitability."""
    for key in FT_PAYOUT_KEYS:
        raw = item.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if 0.5 <= value <= 1.0:
            value *= 100.0
        if 50.0 <= value <= 100.0:
            return round(value, 2)
    return None


def _market_ticker(raw: str) -> str:
    ticker = re.sub(r"[^A-Za-z0-9_]", "", raw or "").upper()
    for suffix in ("_OTC", "OTC"):
        if ticker.endswith(suffix):
            ticker = ticker[: -len(suffix)]
            break
    return ticker


def _asset_class(item: dict, ticker: str, title: str) -> str:
    group = str(item.get("asset_class") or item.get("group") or "").lower()
    joined = f"{ticker} {title} {group}".lower()
    if group in {"crypto", "cryptocurrency"} or any(
        word in joined
        for word in ("bitcoin", "ethereum", "solana", "doge", "shib", "pepe", "ripple", "bnb")
    ):
        return "crypto"
    if group in {"metal", "commodity"} or ticker in {"XAUUSD", "XAGUSD"}:
        return "metal"
    if "index" in group or "composite" in group or "index" in joined or ticker.endswith("_X"):
        return "index"
    if group in {"currency", "forex"} or re.fullmatch(r"[A-Z]{6}", ticker):
        return "fx"
    return group or "other"


def parse_ft_market_catalog(raw: str | bytes | dict | list) -> list[OtMarketAsset]:
    """
    Parse old/new OT Fixed Time catalog payloads.

    The current endpoint may acknowledge e:70 without sending its payload; in
    that case this intentionally returns no assets and callers use a verified
    fallback rather than assuming an unknown payout.
    """
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return []
    else:
        payload = raw

    now = time.time()
    found: dict[str, OtMarketAsset] = {}
    for item in _walk_dicts(payload):
        payout = _payout_pct(item)
        if payout is None:
            continue
        raw_id = str(
            item.get("pair")
            or item.get("name")
            or item.get("id")
            or item.get("symbol")
            or ""
        )
        ticker = _market_ticker(raw_id)
        if not ticker:
            continue
        title = str(item.get("title") or item.get("display_name") or raw_id)
        locked = bool(
            item.get("locked")
            or item.get("disabled")
            or item.get("locked_trading")
            or item.get("locked_reason")
            or item.get("locked_trading_reason")
        )
        aliases_raw = item.get("aliases")
        aliases = [raw_id]
        if isinstance(aliases_raw, list):
            aliases.extend(str(a) for a in aliases_raw if a)
        ot_name = str(item.get("ot_name") or title)
        if "otc" not in ot_name.lower() and not ticker.endswith("_X"):
            ot_name += " OTC"
        asset = OtMarketAsset(
            ticker=ticker,
            title=title,
            ot_name=ot_name,
            asset_class=_asset_class(item, ticker, title),
            payout_pct=payout,
            aliases=tuple(dict.fromkeys(a for a in aliases if a)),
            locked=locked,
            source="live",
            fetched_at=now,
        )
        previous = found.get(ticker)
        if previous is None or asset.payout_pct > previous.payout_pct:
            found[ticker] = asset
    return list(found.values())


def _load_market_cache(*, max_age_s: float) -> list[OtMarketAsset]:
    if not MARKET_CACHE_PATH.is_file():
        return []
    try:
        payload = json.loads(MARKET_CACHE_PATH.read_text(encoding="utf-8"))
        fetched_at = float(payload.get("fetched_at") or 0)
        if time.time() - fetched_at > max_age_s:
            return []
        assets = []
        for item in payload.get("assets") or []:
            item = dict(item)
            item["aliases"] = tuple(item.get("aliases") or ())
            item["source"] = "cache"
            item["fetched_at"] = fetched_at
            assets.append(OtMarketAsset(**item))
        return assets
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return []


def _save_market_cache(assets: list[OtMarketAsset]) -> None:
    payload = {
        "fetched_at": time.time(),
        "assets": [
            {
                "ticker": a.ticker,
                "title": a.title,
                "ot_name": a.ot_name,
                "asset_class": a.asset_class,
                "payout_pct": a.payout_pct,
                "aliases": list(a.aliases),
                "locked": a.locked,
                "source": "live",
            }
            for a in assets
        ],
    }
    try:
        MARKET_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass

CANDLE_SIZE_S = 5
# Fixed Time warmup: request true 1m OHLC history on subscribe.
# Page size stays 60; live DEMO pages backward so focus depth matches
# session-sim EVAL_WINDOW (~180 bars), not the old shallow ~60m seed.
HIST_BAR_S = 60
HIST_LOOKBACK_BARS = 60
LIVE_HISTORY_PAGES = 3  # ~180 closed 1m bars — HTF15 / EMA50 parity with sim
CANDLE_POLL_S = 0.8
CANDLE_POLL_FAST_S = 0.35  # peer refreshing or brief quiet
CANDLE_POLL_TURBO_S = 0.25  # global silence — ask OT hard, don't tear down yet
RESUBSCRIBE_S = 50.0
LOCAL_SILENT_RESUB_S = 20.0
SOFT_RESUB_COOLDOWN_S = 40.0
# Brief quiet → turbo poll only. Handoff only after this (and keep old socket reading).
GLOBAL_SILENT_TURBO_S = 3.0
GLOBAL_SILENT_HANDOFF_S = 28.0
HANDOFF_FAIL_COOLDOWN_S = 75.0
RESCUE_COOLDOWN_S = 45.0  # only one global rescue across A/B
MAX_CONN_AGE_A_S = 150.0
MAX_CONN_AGE_B_S = 210.0
SOCKET_B_START_DELAY_S = 5.0
HANDOFF_WAIT_S = 12.0


def load_token() -> str | None:
    if not TOKEN_PATH.is_file():
        return None
    tok = TOKEN_PATH.read_text(encoding="utf-8").strip()
    return tok or None


def save_token(token: str) -> None:
    TOKEN_PATH.write_text(token.strip() + "\n", encoding="utf-8")
    try:
        TOKEN_PATH.chmod(0o600)
    except OSError:
        pass


def clear_token() -> None:
    try:
        TOKEN_PATH.unlink(missing_ok=True)
    except OSError:
        pass


def token_exp_unix(token: str) -> float | None:
    """JWT exp claim (seconds), or None if not a JWT / undecodable."""
    try:
        import base64
        import json

        parts = (token or "").split(".")
        if len(parts) < 2:
            return None
        pad = "=" * ((4 - len(parts[1]) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + pad))
        exp = payload.get("exp")
        return float(exp) if exp is not None else None
    except Exception:  # noqa: BLE001
        return None


def is_token_expired(token: str, *, skew_s: float = 60.0) -> bool:
    exp = token_exp_unix(token)
    if exp is None:
        return False
    return time.time() >= (exp - skew_s)


def is_ws_auth_error(exc: BaseException | str) -> bool:
    s = str(exc).lower()
    return "invalid_token" in s or (
        "1008" in s and ("policy" in s or "invalid" in s)
    )


def pair_aliases(ticker: str, ot_name: str) -> list[str]:
    raw = (ticker or "").strip().upper()
    if raw.endswith("_OTC") or raw.endswith("-OTC"):
        base = raw.replace("-OTC", "").replace("_OTC", "")
        return list(dict.fromkeys([raw, f"{base}_OTC", base]))
    # Olymp native ids (composites): ASIA_X, CRYPTO_X, CMDTY_X
    if "_" in raw:
        ordered = [raw, f"{raw}_OTC", f"{raw}-OTC"]
        if raw == "ASIA_X":
            ordered += ["ASIAX_OTC"]
        if raw == "CRYPTO_X":
            ordered += ["CRYPTOX_OTC"]
        if raw == "CMDTY_X":
            ordered += ["COMPOUND_OTC", "CMDTYX_OTC"]
        seen: set[str] = set()
        out: list[str] = []
        for a in ordered:
            if a and a not in seen:
                seen.add(a)
                out.append(a)
        return out

    base = re.sub(r"[^A-Za-z]", "", ticker).upper()
    is_otc = (
        "otc" in ot_name.lower()
        or "composite" in ot_name.lower()
        or "index" in ot_name.lower()
    )
    otc_forms = [f"{base}_OTC", f"{base}-OTC", f"{base}OTC"]
    spot_forms = [base]
    if base in {"XAUUSD", "GOLD"}:
        otc_forms.extend(["GOLD_OTC", "XAUUSD_OTC"])
        spot_forms.extend(["GOLD", "XAUUSD"])
    if base in {"XAGUSD", "SILVER"}:
        otc_forms.extend(["SILVER_OTC", "XAGUSD_OTC"])
        spot_forms.extend(["SILVER", "XAGUSD"])
    # Official Olymp crypto OTC ids are *USD_OTC (e.g. LTCUSD_OTC on plus.olymptrade.com).
    # Wrong names like LITECOIN_OTC first → scan timeouts / "no data".
    crypto_extra = {
        "BTCUSD": ["BTCUSD_OTC", "BTCUSD", "BITCOIN_OTC", "BTC_OTC"],
        "ETHUSD": ["ETHUSD_OTC", "ETHUSD", "ETHEREUM_OTC", "ETH_OTC"],
        "BNBUSD": ["BNBUSD_OTC", "BNB_OTC", "BNBUSD"],
        "XRPUSD": ["XRPUSD_OTC", "XRPUSD", "RIPPLE_OTC", "XRP_OTC"],
        "LTCUSD": ["LTCUSD_OTC", "LTCUSD", "LITECOIN_OTC", "LTC_OTC"],
        "DOGEUSD": [
            "DOGUSD_OTC",
            "DOGUSD",
            "DOGEUSD_OTC",
            "DOGEUSD",
            "DOGE_OTC",
            "DOGECOIN_OTC",
        ],
        "SHIBUSD": ["SHIBUSD_OTC", "SHIB_OTC", "SHIBUSD", "SHIBA_OTC"],
        "SOLUSD": ["SOLUSD_OTC", "SOLUSD", "SOL_OTC", "SOLANA_OTC"],
        "PEPEUSD": ["PEPEUSD_OTC", "PEPE_OTC", "PEPEUSD"],
    }
    if base in crypto_extra:
        # Put verified *USD_OTC first; keep legacy names as fallback only
        otc_forms = crypto_extra[base] + [a for a in otc_forms if a not in crypto_extra[base]]
        spot_forms = [s for s in spot_forms if s not in crypto_extra[base]]
    ordered = (otc_forms + spot_forms) if is_otc else (spot_forms + otc_forms)
    seen = set()
    out = []
    for a in ordered:
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def extract_token_from_playwright_profile() -> str | None:
    if not PROFILE_DIR.is_dir():
        return None
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None
    try:
        with sync_playwright() as p:
            ctx = p.chromium.launch_persistent_context(
                user_data_dir=str(PROFILE_DIR),
                headless=True,
                args=["--disable-dev-shm-usage"],
            )
            try:
                for name in ("access_token", "session"):
                    for c in ctx.cookies():
                        if c.get("name") == name and c.get("value"):
                            return str(c["value"])
            finally:
                ctx.close()
    except Exception:  # noqa: BLE001
        return None
    return None


@dataclass
class FeedHub:
    """Coordinates dual sockets so refreshes never blank the price feed."""

    last_price_ts: float = 0.0
    refreshing: str | None = None
    last_rescue_ts: float = 0.0
    resub_epoch: int = 0
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    on_focus_resub: Callable[[], None] | None = None

    def note_price(self) -> None:
        self.last_price_ts = time.time()

    def global_age(self) -> float:
        if self.last_price_ts <= 0:
            return 1e9
        return time.time() - self.last_price_ts

    def peer_refreshing(self, me: str) -> bool:
        return self.refreshing is not None and self.refreshing != me

    def can_rescue(self) -> bool:
        return time.time() - self.last_rescue_ts >= RESCUE_COOLDOWN_S

    def request_resub(self) -> None:
        """Bump epoch so live sockets re-subscribe the current focus bag."""
        self.resub_epoch += 1
        if self.on_focus_resub is not None:
            try:
                self.on_focus_resub()
            except Exception:  # noqa: BLE001
                pass


def _req_id() -> str:
    return "".join(random.choice(string.ascii_uppercase) for _ in range(4)) + "-" + "".join(
        random.choice(string.ascii_lowercase) for _ in range(2)
    )


def _fmt(event: int, data: object, with_uuid: bool = True) -> str:
    part: dict = {"t": 2, "e": event, "d": data}
    if with_uuid:
        part["uuid"] = _req_id()
    return json.dumps([part])


def _pair_matches(pair: str, wanted: set[str]) -> bool:
    if not pair:
        return False
    if not wanted or pair in wanted:
        return True
    pu = pair.upper()
    pb = pu.replace("_OTC", "").replace("-OTC", "").replace("OTC", "")
    for w in wanted:
        wu = w.upper()
        wb = wu.replace("_OTC", "").replace("-OTC", "").replace("OTC", "")
        if pu == wu or (wb and pb and wb == pb):
            return True
    return False


def _fmt_price(price: float, raw_hint: str | None = None) -> str:
    if raw_hint and re.fullmatch(r"-?\d+\.\d+", raw_hint):
        return raw_hint
    if price < 30:
        return f"{price:.5f}"
    if price < 200:
        return f"{price:.3f}"
    return f"{price:.2f}"


def _raw_digits(raw: str, key: str = "q") -> str | None:
    m = re.search(rf'"{key}"\s*:\s*"?(\d+\.\d+)"?', raw)
    return m.group(1) if m else None


def _candle_field(c: dict, *keys: str) -> float | None:
    for k in keys:
        if k in c and c[k] is not None:
            try:
                return float(c[k])
            except (TypeError, ValueError):
                continue
    return None


def _normalize_history_candle(c: dict) -> dict | None:
    """Map OT candle dict → {ts, Open, High, Low, Close, Volume}."""
    if not isinstance(c, dict):
        return None
    ts = _candle_field(c, "t", "time", "ts")
    cl = _candle_field(c, "close", "c", "q")
    if ts is None or cl is None or cl <= 0:
        return None
    op = _candle_field(c, "open", "o")
    hi = _candle_field(c, "high", "h", "max")
    lo = _candle_field(c, "low", "l", "min")
    vol = _candle_field(c, "volume", "v") or 1.0
    if op is None:
        op = cl
    if hi is None:
        hi = max(op, cl)
    if lo is None:
        lo = min(op, cl)
    # Some feeds send ms timestamps
    if ts > 1e12:
        ts = ts / 1000.0
    return {
        "ts": int(ts),
        "Open": float(op),
        "High": float(max(hi, op, cl)),
        "Low": float(min(lo, op, cl)),
        "Close": float(cl),
        "Volume": float(vol),
    }


def _parse_history_candles(
    raw: str, wanted: set[str]
) -> list[tuple[str, list[dict]]]:
    """
    Extract full OHLC arrays from e:10 / e:1003 candle payloads.
    Returns [(pair, [normalized candles…]), …] — only when ≥2 bars present.
    """
    out: list[tuple[str, list[dict]]] = []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return out
    msgs = payload if isinstance(payload, list) else [payload]
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        try:
            ev = int(msg.get("e"))
        except (TypeError, ValueError):
            continue
        if ev not in PRICE_EVENTS and ev not in {E_GET_CANDLES, E_GET_CANDLES_RESP}:
            continue
        data = msg.get("d")
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            pair = str(item.get("p") or item.get("pair") or "")
            candles = item.get("candles")
            if not isinstance(candles, list) or len(candles) < 2:
                continue
            # Prefer true 1m history only (never treat 5s poll arrays as FT bars)
            size = item.get("size") or item.get("dim") or item.get("tf")
            try:
                size_i = int(size) if size is not None else None
            except (TypeError, ValueError):
                size_i = None
            if size_i is not None and size_i < 60:
                continue
            if not _pair_matches(pair, wanted):
                continue
            rows: list[dict] = []
            for c in candles:
                norm = _normalize_history_candle(c)
                if norm:
                    rows.append(norm)
            if len(rows) < 8:
                continue
            rows.sort(key=lambda r: r["ts"])
            # If size omitted, infer 1m from median bar spacing (~45–90s)
            if size_i is None and len(rows) >= 3:
                gaps = [
                    rows[i]["ts"] - rows[i - 1]["ts"]
                    for i in range(1, min(len(rows), 12))
                    if rows[i]["ts"] > rows[i - 1]["ts"]
                ]
                if gaps:
                    med = sorted(gaps)[len(gaps) // 2]
                    if med < 45 or med > 120:
                        continue
            out.append((pair, rows))
    return out


def _parse_prices(raw: str, wanted: set[str]) -> list[tuple[str, float, str, str]]:
    """Return (pair, price, display_fmt, source) with source in {tick, candle}.

    Candle closes used to be mixed in as if they were live ticks. FOCUS feed
    polls GET_CANDLES every second, so the same bar close kept overwriting a
    real e:1 quote — Live OT age looked fresh (ms) while the price was frozen
    vs the Olymp mobile app.
    """
    out: list[tuple[str, float, str, str]] = []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return out
    msgs = payload if isinstance(payload, list) else [payload]
    for msg in msgs:
        if not isinstance(msg, dict):
            continue
        try:
            ev = int(msg.get("e"))
        except (TypeError, ValueError):
            continue
        if ev not in PRICE_EVENTS:
            continue
        data = msg.get("d")
        if not isinstance(data, list):
            continue

        if ev == E_TICK:
            for item in data:
                if not isinstance(item, dict):
                    continue
                pair = str(item.get("p") or item.get("pair") or "")
                if not _pair_matches(pair, wanted):
                    continue
                q = item.get("q")
                if q is None:
                    continue
                try:
                    price = float(q)
                except (TypeError, ValueError):
                    continue
                if price <= 0:
                    continue
                out.append(
                    (pair, price, _raw_digits(raw, "q") or _fmt_price(price), "tick")
                )
            continue

        for item in data:
            if not isinstance(item, dict):
                continue
            pair = str(item.get("p") or item.get("pair") or "")
            size = item.get("size") or item.get("dim") or item.get("tf")
            try:
                size_i = int(size) if size is not None else None
            except (TypeError, ValueError):
                size_i = None
            # 1m+ history must not be treated as a live quote.
            if size_i is not None and size_i > 10:
                continue
            candles = item.get("candles")
            if isinstance(candles, list) and candles:
                best = None
                best_t = -1.0
                for c in candles:
                    if not isinstance(c, dict):
                        continue
                    cl = c.get("close")
                    if cl is None:
                        cl = c.get("c")
                    if cl is None:
                        cl = c.get("q")
                    try:
                        t = float(c.get("t") or c.get("time") or c.get("ts") or 0)
                        cl_f = float(cl)
                    except (TypeError, ValueError):
                        continue
                    if t > 1e12:
                        t = t / 1000.0
                    if t >= best_t and cl_f > 0:
                        best_t = t
                        best = cl_f
                if best is not None and _pair_matches(pair, wanted):
                    out.append(
                        (
                            pair,
                            best,
                            _raw_digits(raw, "close") or _fmt_price(best),
                            "candle",
                        )
                    )
    return out


def _discover_otc_names(raw: str, base: str) -> list[str]:
    found: list[str] = []
    bu = base.upper()
    for m in re.finditer(r'"(?:id|name|p|pair)"\s*:\s*"([A-Za-z0-9_\-]+)"', raw):
        name = m.group(1)
        nu = name.upper()
        if (bu in nu and "OTC" in nu) or nu == f"{bu}_OTC" or nu == bu:
            if name not in found:
                found.append(name)
    return found


def _debug_write(line: str) -> None:
    try:
        with DEBUG_PATH.open("a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")
    except OSError:
        pass


async def _session_init(ws, *, light: bool = False) -> None:
    if light:
        # Fast path for handoff — skip heavy catalog spam
        await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [55, 1, 22, 26]))
        await ws.send(_fmt(E_PING, {}))
        return
    subs = [
        [220],
        [110, 700, 112, 140, 1038, 1037, 1039, 141, 22, 26, 111],
        [1054, 1076, 1301, 1097],
        [141, 241],
        [230, 231],
        [75],
        [1055],
        [2223, 2301, 55, 150, 152, 151, 126, 602, 601],
        [2076],
        [126],
        [70],
        [1],
    ]
    for sub in subs:
        await ws.send(_fmt(E_SUBSCRIBE_EVENTS, sub))
        await asyncio.sleep(0.01)
    await ws.send(_fmt(E_PING, {}))


async def _request_history(
    ws,
    aliases: list[str],
    *,
    to_ts: int | None = None,
) -> None:
    """Ask OT for one page of true 1m OHLC (closed bars)."""
    now = int(to_ts or time.time())
    pair = aliases[0]
    # solid=True → closed bars; count when supported by server
    payload = {
        "pair": pair,
        "size": HIST_BAR_S,
        "to": now,
        "solid": True,
        "count": HIST_LOOKBACK_BARS,
    }
    await ws.send(_fmt(E_GET_CANDLES, [payload]))
    # Some builds ignore count — also send plain size=60
    await ws.send(
        _fmt(
            E_GET_CANDLES,
            [{"pair": pair, "size": HIST_BAR_S, "to": now, "solid": True}],
        )
    )


def _focus_subscribe_aliases(aliases: list[str], *, max_n: int = 4) -> list[str]:
    """
    Distinct instruments to subscribe/poll from an alias bag.

    Dual focus concatenates both pairs' aliases; taking aliases[:2] used to
    subscribe twice to pair A and never pair B. One id per base symbol.
    Prefer *_OTC spellings, then keep first-seen lane order (A then B).
    """
    rank = {a: i for i, a in enumerate(aliases or [])}
    ordered = sorted(
        (str(a).strip() for a in (aliases or []) if str(a).strip()),
        key=lambda a: (0 if "OTC" in a.upper() else 1, rank.get(a, 10_000)),
    )
    out: list[str] = []
    seen: set[str] = set()
    for raw in ordered:
        base = (
            raw.upper()
            .replace("_OTC", "")
            .replace("-OTC", "")
            .replace("OTC", "")
        )
        if not base or base in seen:
            continue
        seen.add(base)
        out.append(raw)
        if len(out) >= max(1, max_n):
            break
    if not out and aliases:
        out = [str(aliases[0])]
    return out


async def _request_history_newest(ws, aliases: list[str]) -> None:
    """Newest 1m page for every distinct focus (periodic refresh / handoff)."""
    for focus in _focus_subscribe_aliases(aliases, max_n=4):
        await _request_history(ws, [focus])
        await asyncio.sleep(0.03)


async def _request_history_pages(
    ws,
    aliases: list[str],
    *,
    pages: int = LIVE_HISTORY_PAGES,
) -> None:
    """Page backward for every distinct focus instrument (dual-safe)."""
    n_pages = max(1, int(pages))
    for focus in _focus_subscribe_aliases(aliases, max_n=4):
        now = int(time.time())
        for page in range(n_pages):
            to_ts = now - page * HIST_LOOKBACK_BARS * HIST_BAR_S
            await _request_history(ws, [focus], to_ts=to_ts)
            if page + 1 < n_pages:
                await asyncio.sleep(0.06)
        await asyncio.sleep(0.05)


async def _subscribe(ws, aliases: list[str]) -> None:
    now = int(time.time())
    # Dual focus: one primary id per instrument (not aliases[:2] of one pair).
    for pair in _focus_subscribe_aliases(aliases, max_n=4):
        await ws.send(_fmt(E_SELECT_ASSET, [{"pair": pair}]))
        await ws.send(_fmt(E_SUBSCRIBE_TICKS, [{"pair": pair}]))
        await ws.send(_fmt(E_SUBSCRIBE_TICKS_REL, [{"pair": pair}]))
        # Live micro-candles (price keepalive) + 1m history for FT warmup
        await ws.send(
            _fmt(
                E_GET_CANDLES,
                [{"pair": pair, "size": CANDLE_SIZE_S, "to": now, "solid": True}],
            )
        )
        await ws.send(
            _fmt(
                E_GET_CANDLES,
                [
                    {
                        "pair": pair,
                        "size": HIST_BAR_S,
                        "to": now,
                        "solid": True,
                        "count": HIST_LOOKBACK_BARS,
                    }
                ],
            )
        )
        await asyncio.sleep(0.03)


async def _soft_nudge(ws, aliases: list[str]) -> None:
    """Lightweight wake-up — tick sub + candle ask for each focus seat."""
    now = int(time.time())
    for pair in _focus_subscribe_aliases(aliases, max_n=4):
        await ws.send(_fmt(E_SUBSCRIBE_TICKS, [{"pair": pair}]))
        await ws.send(
            _fmt(
                E_GET_CANDLES,
                [{"pair": pair, "size": CANDLE_SIZE_S, "to": now, "solid": True}],
            )
        )


async def _candle_poll(ws, aliases: list[str]) -> None:
    now = int(time.time())
    for pair in _focus_subscribe_aliases(aliases, max_n=4):
        await ws.send(
            _fmt(
                E_GET_CANDLES,
                [{"pair": pair, "size": CANDLE_SIZE_S, "to": now, "solid": True}],
            )
        )


async def _read_once(
    ws,
    aliases: list[str],
    wanted: set[str],
    emit: Callable[[float, str, str], None],
    *,
    local_ts: list[float],
) -> None:
    """One receive/poll cycle on an existing socket (used during parallel handoff)."""
    try:
        raw = await asyncio.wait_for(ws.recv(), timeout=0.25)
    except asyncio.TimeoutError:
        await _candle_poll(ws, aliases)
        return
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    for pair, price, raw_txt, _src in _parse_prices(raw, wanted):
        local_ts[0] = time.time()
        emit(price, raw_txt, pair)


async def _handoff_parallel(
    old_ws,
    access_token: str,
    new_uri: str,
    aliases: list[str],
    wanted: set[str],
    emit: Callable[[float, str, str], None],
    stop: asyncio.Event,
    local_ts: list[float],
    *,
    on_history: Callable[[str, list[dict]], None] | None = None,
) -> object:
    """
    Open a new socket WHILE keeping the old one reading/polling.
    Swap only after the new socket has delivered a price.
    """
    open_task = asyncio.create_task(
        _open_ready_socket(
            access_token,
            new_uri,
            aliases,
            wanted,
            light_init=True,
            wait_price_s=HANDOFF_WAIT_S,
            on_raw_price=emit,
            on_history=on_history,
        )
    )
    try:
        while not open_task.done() and not stop.is_set():
            try:
                await _read_once(old_ws, aliases, wanted, emit, local_ts=local_ts)
            except Exception:  # noqa: BLE001
                # Old socket died mid-handoff — still wait for new
                try:
                    await asyncio.wait_for(asyncio.shield(open_task), timeout=0.5)
                except Exception:  # noqa: BLE001
                    pass
                break
            await asyncio.sleep(0)  # yield
        if stop.is_set():
            open_task.cancel()
            try:
                await open_task
            except Exception:  # noqa: BLE001
                pass
            raise asyncio.CancelledError()
        return await open_task
    except Exception:
        if not open_task.done():
            open_task.cancel()
            try:
                await open_task
            except Exception:  # noqa: BLE001
                pass
        raise


async def _open_ready_socket(
    access_token: str,
    uri: str,
    aliases: list[str],
    wanted: set[str],
    *,
    light_init: bool,
    wait_price_s: float,
    on_raw_price: Callable[[float, str, str], None] | None = None,
    on_history: Callable[[str, list[dict]], None] | None = None,
):
    """Connect, subscribe, wait until first price — make-before-break helper."""
    import websockets

    ws = await websockets.connect(
        uri,
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={access_token}; session={access_token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=12,
        max_size=8 * 1024 * 1024,
        close_timeout=2,
    )
    try:
        await _session_init(ws, light=light_init)
        await _subscribe(ws, aliases)
        deadline = time.time() + wait_price_s
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.8)
            except asyncio.TimeoutError:
                await _candle_poll(ws, aliases)
                await _request_history_newest(ws, aliases)
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            if on_history:
                for pair, rows in _parse_history_candles(raw, wanted):
                    on_history(pair, rows)
            prices = _parse_prices(raw, wanted)
            if prices:
                if on_raw_price:
                    for pair, price, raw_txt, _src in prices:
                        on_raw_price(price, raw_txt, pair)
                return ws
            await _candle_poll(ws, aliases)
        await ws.close()
        raise TimeoutError("handoff socket got no price in time")
    except Exception:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
        raise


async def _socket_loop(
    name: str,
    access_token: str,
    aliases: list[str],
    wanted: set[str],
    on_tick: Callable[[float, str, str], None],
    stop: asyncio.Event,
    on_status: Callable[[str], None] | None,
    hub: FeedHub,
    *,
    max_age_s: float,
    uri_offset: int = 0,
    on_history: Callable[[str, list[dict]], None] | None = None,
) -> None:
    backoff = 1.0
    uri_i = uri_offset
    base = aliases[0].replace("_OTC", "").replace("-OTC", "").replace("OTC", "")
    first_connect = True

    def status(msg: str) -> None:
        if on_status:
            on_status(f"[{name}] {msg}")

    def emit(price: float, raw_txt: str, pair: str) -> None:
        hub.note_price()
        on_tick(price, raw_txt, pair)

    while not stop.is_set():
        uri = WS_URIS[uri_i % len(WS_URIS)]
        uri_i += 1
        ws = None
        try:
            status("Connecting…")
            ws = await _open_ready_socket(
                access_token,
                uri,
                aliases,
                wanted,
                light_init=not first_connect,
                wait_price_s=HANDOFF_WAIT_S if not first_connect else 15.0,
                on_raw_price=emit,
                on_history=on_history,
            )
            first_connect = False
            backoff = 1.0
            status("live")
            last_ping = time.time()
            last_candle = 0.0
            last_hist = 0.0
            last_full_resub = time.time()
            last_soft_nudge = 0.0
            last_status_soft = 0.0
            handoff_fail_until = 0.0
            local_price_ts = time.time()
            connected_at = time.time()
            dumped: set[int] = set()

            local_ts = [local_price_ts]
            local_resub = hub.resub_epoch
            # Deep 1m seed (paged) so HTF15/EMA50 match session-sim lookback.
            # Periodic refresh below only re-asks the newest page.
            try:
                await _request_history_pages(ws, aliases, pages=LIVE_HISTORY_PAGES)
                last_hist = time.time()
            except Exception:  # noqa: BLE001
                pass

            while not stop.is_set():
                now = time.time()
                # Dual hot-swap: focus bag changed — re-sub + deep-seed without
                # tearing the peer seat's live stream.
                if hub.resub_epoch != local_resub:
                    local_resub = hub.resub_epoch
                    try:
                        status("focus hot-swap resub")
                        await _subscribe(ws, aliases)
                        await _request_history_pages(
                            ws, aliases, pages=LIVE_HISTORY_PAGES
                        )
                        last_hist = time.time()
                        last_full_resub = time.time()
                    except Exception:  # noqa: BLE001
                        break

                local_price_ts = local_ts[0]
                local_age = now - local_price_ts
                global_age = hub.global_age()
                peer_busy = hub.peer_refreshing(name)

                # Adaptive poll: turbo fills the few-second gaps without reconnecting
                if global_age >= GLOBAL_SILENT_TURBO_S or peer_busy:
                    poll_s = CANDLE_POLL_TURBO_S
                elif local_age >= 4.0:
                    poll_s = CANDLE_POLL_FAST_S
                else:
                    poll_s = CANDLE_POLL_S

                want_age_refresh = (
                    now - connected_at >= max_age_s
                    and global_age < 5.0  # only refresh when feed is healthy
                    and now >= handoff_fail_until
                )
                # Last resort only — and only ONE socket across the pair
                want_global_rescue = (
                    global_age >= GLOBAL_SILENT_HANDOFF_S
                    and hub.last_price_ts > 0
                    and now >= handoff_fail_until
                    and hub.can_rescue()
                    and not peer_busy
                )

                did_handoff = False
                if (want_age_refresh or want_global_rescue) and not peer_busy:
                    async with hub.lock:
                        skip = bool(hub.refreshing and hub.refreshing != name)
                        if now < handoff_fail_until:
                            skip = True
                        if want_global_rescue and not hub.can_rescue():
                            skip = True
                        if not skip:
                            hub.refreshing = name
                            if want_global_rescue:
                                hub.last_rescue_ts = time.time()
                            reason = "scheduled" if want_age_refresh else "rescue"
                            status(
                                f"parallel handoff ({reason}) — old socket keeps reading"
                            )
                            try:
                                new_uri = WS_URIS[uri_i % len(WS_URIS)]
                                uri_i += 1
                                new_ws = await _handoff_parallel(
                                    ws,
                                    access_token,
                                    new_uri,
                                    aliases,
                                    wanted,
                                    emit,
                                    stop,
                                    local_ts,
                                    on_history=on_history,
                                )
                                try:
                                    await ws.close()
                                except Exception:  # noqa: BLE001
                                    pass
                                ws = new_ws
                                connected_at = time.time()
                                local_ts[0] = time.time()
                                last_full_resub = time.time()
                                status("handoff complete — seamless")
                                did_handoff = True
                            except Exception as exc:  # noqa: BLE001
                                handoff_fail_until = time.time() + HANDOFF_FAIL_COOLDOWN_S
                                status(
                                    f"handoff failed ({exc}) — keep old · "
                                    f"retry in {HANDOFF_FAIL_COOLDOWN_S:.0f}s"
                                )
                            finally:
                                hub.refreshing = None
                if did_handoff:
                    continue

                # Local quiet but global OK → rare light nudge (status once/min max)
                if (
                    local_age >= LOCAL_SILENT_RESUB_S
                    and global_age < 8.0
                    and now - last_soft_nudge >= SOFT_RESUB_COOLDOWN_S
                    and not peer_busy
                ):
                    try:
                        await _soft_nudge(ws, aliases)
                        last_soft_nudge = now
                        if now - last_status_soft >= 90.0:
                            status("soft nudge")
                            last_status_soft = now
                    except Exception:  # noqa: BLE001
                        break

                if now - last_full_resub >= RESUBSCRIBE_S and not peer_busy and global_age < 5:
                    try:
                        await _subscribe(ws, aliases)
                        await ws.send(_fmt(E_PING, {}))
                    except Exception:  # noqa: BLE001
                        break
                    last_full_resub = now

                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=min(0.35, poll_s + 0.05))
                except asyncio.TimeoutError:
                    now = time.time()
                    if now - last_ping >= 18:
                        try:
                            await ws.send(_fmt(E_PING, {}))
                        except Exception:  # noqa: BLE001
                            break
                        last_ping = now
                    if now - last_candle >= poll_s:
                        try:
                            await _candle_poll(ws, aliases)
                        except Exception:  # noqa: BLE001
                            break
                        last_candle = now
                    continue

                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")

                for disc in _discover_otc_names(raw, base):
                    if disc not in wanted:
                        aliases.insert(0, disc)
                        wanted.add(disc)
                        status(f"discovered {disc}")
                        await _subscribe(ws, [disc])

                try:
                    probe = json.loads(raw)
                    for msg in (probe if isinstance(probe, list) else [probe]):
                        if isinstance(msg, dict) and "e" in msg:
                            ev = int(msg["e"])
                            if ev not in dumped and len(dumped) < 25:
                                dumped.add(ev)
                                _debug_write(f"[{name}] e={ev} {raw[:600]}")
                except Exception:  # noqa: BLE001
                    pass

                if on_history:
                    for pair, rows in _parse_history_candles(raw, wanted):
                        on_history(pair, rows)

                for pair, price, raw_txt, _src in _parse_prices(raw, wanted):
                    local_ts[0] = time.time()
                    emit(price, raw_txt, pair)

                now = time.time()
                if now - last_ping >= 18:
                    try:
                        await ws.send(_fmt(E_PING, {}))
                    except Exception:  # noqa: BLE001
                        break
                    last_ping = now
                if now - last_candle >= poll_s:
                    try:
                        await _candle_poll(ws, aliases)
                    except Exception:  # noqa: BLE001
                        break
                    last_candle = now
                # Refresh 1m history every ~2 min (warmup + drift correction)
                if now - last_hist >= 120.0 and not peer_busy:
                    try:
                        await _request_history_newest(ws, aliases)
                        last_hist = now
                    except Exception:  # noqa: BLE001
                        pass

        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if is_ws_auth_error(exc):
                status(
                    "AUTH FAIL: access_token rejected (invalid/expired). "
                    "Stop · refresh token · delete .ot_access_token"
                )
                stop.set()
                return
            status(f"error: {exc} — retry {backoff:.0f}s")
            # If peer is live, back off longer so we don't both flap
            delay = backoff if hub.global_age() > 5 else min(backoff, 2.0)
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            backoff = min(15.0, backoff * 1.4)
        finally:
            if ws is not None:
                try:
                    await ws.close()
                except Exception:  # noqa: BLE001
                    pass
            if hub.refreshing == name:
                hub.refreshing = None


async def stream_ticks(
    access_token: str,
    aliases: list[str],
    on_tick: Callable[[float, str, str], None],
    *,
    stop_event: asyncio.Event | None = None,
    on_status: Callable[[str], None] | None = None,
    on_history: Callable[[str, list[dict]], None] | None = None,
    focus_ctl: dict | None = None,
) -> None:
    """
    Dual-socket tick stream.

    focus_ctl (optional, dual hot-swap):
      aliases: list[str]  — mutate in place when a seat changes
      wanted: set[str]    — same identity; updated with aliases
      hub is written back after create for request_resub()
    """
    if focus_ctl is not None:
        aliases = focus_ctl.setdefault("aliases", list(aliases))
        wanted = focus_ctl.setdefault("wanted", set(aliases))
        if not isinstance(aliases, list):
            aliases = list(aliases)
            focus_ctl["aliases"] = aliases
        wanted.clear()
        wanted.update(aliases)
        focus_ctl["wanted"] = wanted
    else:
        aliases = list(aliases)
        wanted = set(aliases)
    stop = stop_event or asyncio.Event()
    hub = FeedHub()
    if focus_ctl is not None:
        focus_ctl["hub"] = hub

    def status(msg: str) -> None:
        if on_status:
            on_status(msg)

    try:
        DEBUG_PATH.write_text("", encoding="utf-8")
    except OSError:
        pass

    last_emit = {"price": None, "t": 0.0}
    # Track the [oldest, newest] envelope already forwarded so pagination
    # pages that extend further back are accepted, not dropped as "smaller".
    last_hist_span = {"t0": 0, "t1": 0}

    def _reset_hist_span() -> None:
        last_hist_span["t0"] = 0
        last_hist_span["t1"] = 0

    hub.on_focus_resub = _reset_hist_span

    def merged_tick(price: float, raw_txt: str, pair: str) -> None:
        now = time.time()
        if (
            last_emit["price"] is not None
            and abs(price - float(last_emit["price"])) < 1e-12
            and now - float(last_emit["t"]) < 0.04
        ):
            hub.note_price()
            return
        last_emit["price"] = price
        last_emit["t"] = now
        hub.note_price()
        try:
            on_tick(price, raw_txt, pair)
        except Exception as exc:  # noqa: BLE001
            # Caller can request a clean stop (e.g. sideways pair rescan)
            if getattr(exc, "request_halt", False):
                stop.set()
                return
            raise

    def merged_history(pair: str, rows: list[dict]) -> None:
        if not on_history or len(rows) < 2:
            return
        try:
            t0 = int(rows[0]["ts"])
            t1 = int(rows[-1]["ts"])
        except (KeyError, TypeError, ValueError):
            return
        if t0 > t1:
            t0, t1 = t1, t0
        span_t0 = int(last_hist_span["t0"] or 0)
        span_t1 = int(last_hist_span["t1"] or 0)
        if span_t0 and span_t1:
            fully_inside = t0 >= span_t0 and t1 <= span_t1
            newest_refresh = t1 >= span_t1
            extends_older = t0 < span_t0
            if fully_inside and not newest_refresh and not extends_older:
                return
            last_hist_span["t0"] = min(span_t0, t0)
            last_hist_span["t1"] = max(span_t1, t1)
        else:
            last_hist_span["t0"] = t0
            last_hist_span["t1"] = t1
        try:
            on_history(pair, rows)
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "request_halt", False):
                stop.set()
                return
            raise

    status(
        "Dual feed A+B · make-before-break (one refreshes, the other never drops). "
        "e:1 ticks + e:10 1m history seed · hot-swap focus bag supported."
    )

    async def run_b() -> None:
        await asyncio.sleep(SOCKET_B_START_DELAY_S)
        if not stop.is_set():
            await _socket_loop(
                "B",
                access_token,
                aliases,
                wanted,
                merged_tick,
                stop,
                on_status,
                hub,
                max_age_s=MAX_CONN_AGE_B_S,
                uri_offset=1,
                on_history=merged_history,
            )

    task_a = asyncio.create_task(
        _socket_loop(
            "A",
            access_token,
            aliases,
            wanted,
            merged_tick,
            stop,
            on_status,
            hub,
            max_age_s=MAX_CONN_AGE_A_S,
            uri_offset=0,
            on_history=merged_history,
        )
    )
    task_b = asyncio.create_task(run_b())
    try:
        await asyncio.wait({task_a, task_b}, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        stop.set()
        for t in (task_a, task_b):
            t.cancel()
            try:
                await t
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass


def run_tick_stream(
    access_token: str,
    aliases: list[str],
    on_tick: Callable[[float, str, str], None],
    on_status: Callable[[str], None] | None = None,
    on_history: Callable[[str, list[dict]], None] | None = None,
    focus_ctl: dict | None = None,
) -> None:
    stop = asyncio.Event()

    async def _main() -> None:
        await stream_ticks(
            access_token,
            aliases,
            on_tick,
            stop_event=stop,
            on_status=on_status,
            on_history=on_history,
            focus_ctl=focus_ctl,
        )

    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        stop.set()


async def _fetch_ft_market_catalog_async(
    access_token: str,
    *,
    collect_s: float = 6.0,
) -> list[OtMarketAsset]:
    """Collect the account-specific FT catalog without selecting an asset."""
    import websockets

    ws = await websockets.connect(
        WS_URIS[0],
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={access_token}; session={access_token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=12,
        max_size=8 * 1024 * 1024,
        close_timeout=2,
    )
    found: dict[str, OtMarketAsset] = {}
    try:
        await _session_init(ws, light=False)
        # e:70 was the direct FT catalog in older protocol revisions. Current
        # builds sometimes only acknowledge it, but sending it is harmless.
        await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [E_FT_CATALOG]))
        deadline = time.time() + max(2.0, collect_s)
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.8)
            except asyncio.TimeoutError:
                continue
            for asset in parse_ft_market_catalog(raw):
                if asset.locked:
                    continue
                previous = found.get(asset.ticker)
                if previous is None or asset.payout_pct > previous.payout_pct:
                    found[asset.ticker] = asset
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
    return list(found.values())


def fetch_ft_market_catalog(
    access_token: str,
    *,
    min_payout_pct: float = 85.0,
    cache_max_age_s: float = 900.0,
    force: bool = False,
    on_status: Callable[[str], None] | None = None,
) -> list[OtMarketAsset]:
    """
    Return open FT assets at/above the requested account payout.

    Unknown payouts are never admitted. A recent cache is allowed; if the
    endpoint only acknowledges e:70, callers may merge their known-safe static
    fallback and still validate every candidate through 1m history.
    """
    if not force:
        cached = _load_market_cache(max_age_s=cache_max_age_s)
        if cached:
            if on_status:
                on_status(f"OT FT market cache · {len(cached)} assets")
            return [
                a
                for a in cached
                if not a.locked and a.payout_pct >= min_payout_pct
            ]
    try:
        assets = asyncio.run(_fetch_ft_market_catalog_async(access_token))
    except Exception as exc:  # noqa: BLE001
        if on_status:
            on_status(f"OT FT catalog unavailable: {exc}")
        assets = []
    eligible = [
        a for a in assets if not a.locked and a.payout_pct >= min_payout_pct
    ]
    if eligible:
        _save_market_cache(eligible)
        if on_status:
            on_status(
                f"OT FT live market · {len(eligible)}/{len(assets)} "
                f"assets payout≥{min_payout_pct:.0f}%"
            )
        return eligible
    # Brief outage fallback only. Anything older is rejected as stale.
    cached = _load_market_cache(max_age_s=3600.0)
    if cached and on_status:
        on_status(f"OT FT live payout absent · using {len(cached)} cached assets")
    return [
        a for a in cached if not a.locked and a.payout_pct >= min_payout_pct
    ]


async def _scan_histories_async(
    access_token: str,
    jobs: list[tuple[str, list[str]]],
    *,
    per_pair_timeout_s: float = 4.0,
    history_pages: int = 1,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, list[dict]]:
    """
    One WS connection: for each (ticker, aliases) request size=60 history.
    Returns ticker → normalized OHLC rows (closed 1m bars).

    Tries aliases one-at-a-time (crypto: BTCUSD_OTC alone first). Batching
    wrong ids with good ones previously caused “no history” timeouts.
    """
    import websockets

    out: dict[str, list[dict]] = {}
    if not jobs:
        return out

    uri = WS_URIS[0]

    def status(msg: str) -> None:
        if on_status:
            on_status(msg)

    async def _receive_history(
        ws,
        wanted: set[str],
        *,
        wait_s: float,
        to_ts: int | None = None,
    ) -> list[dict]:
        best: list[dict] = []
        await _request_history(ws, list(wanted), to_ts=to_ts)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            for _pair, rows in _parse_history_candles(raw, wanted):
                if len(rows) > len(best):
                    best = rows
            if len(best) >= 25 and to_ts is None:
                break
            if to_ts is not None and len(best) >= 400:
                break
        return best

    async def _try_alias(ws, alias: str, wait_s: float) -> list[dict]:
        wanted = {alias}
        best: list[dict] = []
        try:
            await _subscribe(ws, [alias])
            best = await _receive_history(ws, wanted, wait_s=wait_s)
        except Exception:  # noqa: BLE001
            return best

        merged = {int(row["ts"]): row for row in best if row.get("ts") is not None}
        oldest = min(merged, default=0)
        for _page in range(1, max(1, history_pages)):
            if oldest <= 0:
                break
            # Jump a full window back. oldest-1m overlaps the same dump (~600 bars).
            step_s = max(len(merged), HIST_LOOKBACK_BARS) * HIST_BAR_S
            try:
                older = await _receive_history(
                    ws,
                    wanted,
                    wait_s=max(2.2, wait_s),
                    to_ts=oldest - step_s,
                )
            except Exception:  # noqa: BLE001
                break
            before = len(merged)
            for row in older:
                if row.get("ts") is not None:
                    merged[int(row["ts"])] = row
            if len(merged) == before:
                break
            oldest = min(merged)
        return [merged[ts] for ts in sorted(merged)]

    ws = await websockets.connect(
        uri,
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={access_token}; session={access_token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=12,
        max_size=8 * 1024 * 1024,
        close_timeout=2,
    )
    try:
        await _session_init(ws, light=False)
        status(f"OT shortlist scan · {len(jobs)} pairs…")
        for ticker, aliases in jobs:
            aliases = [a for a in aliases if a] or [ticker]
            # Prefer official *USD_OTC first; try at most 3, one by one
            try_list = aliases[:3]
            best_rows: list[dict] = []
            used = ""
            # Slightly longer wait on first (usually correct) id
            waits = [max(2.2, per_pair_timeout_s * 0.7), 1.6, 1.4]
            for i, alias in enumerate(try_list):
                rows = await _try_alias(ws, alias, waits[min(i, len(waits) - 1)])
                if len(rows) > len(best_rows):
                    best_rows = rows
                    used = alias
                if len(best_rows) >= 25:
                    break

            if best_rows:
                out[ticker] = best_rows
                status(f"{ticker}: {len(best_rows)} × 1m bars via {used}")
            else:
                status(f"{ticker}: no history (tried {', '.join(try_list)})")
            await asyncio.sleep(0.04)
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
    return out


def fetch_watchlist_histories(
    access_token: str,
    jobs: list[tuple[str, list[str]]],
    *,
    per_pair_timeout_s: float = 4.0,
    history_pages: int = 1,
    on_status: Callable[[str], None] | None = None,
) -> dict[str, list[dict]]:
    """Sync wrapper: ticker → list of {ts,Open,High,Low,Close,Volume}."""
    return asyncio.run(
        _scan_histories_async(
            access_token,
            jobs,
            per_pair_timeout_s=per_pair_timeout_s,
            history_pages=history_pages,
            on_status=on_status,
        )
    )
