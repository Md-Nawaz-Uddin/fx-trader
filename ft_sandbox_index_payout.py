# AI-Generated Code - 2026-12-06 - Grok 4.7
"""
Read-only Fixed Time payout logger. Its own socket. It never sends an order
and never selects an account.

Once a minute, after the platform's payout push, it appends every asset's
payout to .ot_lab_data/60s_index/payout_minute.jsonl and refreshes
payout_now.json. Names and groups come from the asset catalog (e:1054),
which is the same read the forex book already uses.

  .venv/bin/python ft_sandbox_index_payout.py
  .venv/bin/python ft_sandbox_index_payout.py --report
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import websockets

import ot_ws_feed as F
from ft_data_backfill import pick_token
from ot_demo_trader import E_FT_PAYOUT, E_FT_TABLE, _ft_row

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ".ot_lab_data" / "60s_index"
LOG_PATH = OUT / "payout_minute.jsonl"
NOW_PATH = OUT / "payout_now.json"
META_PATH = OUT / "asset_meta.json"
STATUS_PATH = OUT / "payout_logger.json"
E_ASSET_INFO = 1054  # catalog: group / name. Same event as forex.market_hours.
PING_EVERY_S = 10.0
DEAD_AFTER_S = 25.0
# The payout push lands 1–2.5s after the minute. Snapshot once it is in.
SNAPSHOT_AFTER_S = 4.0


def utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _scalars(item: dict) -> dict:
    out = {}
    for key, value in item.items():
        if key == "winperc":
            continue
        if isinstance(value, (str, int, float, bool)) or value is None:
            out[key] = value
    return out


def _name(item: dict) -> str:
    for key in ("name", "title", "display_name", "localized_name", "full_name", "description"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def ingest(raw: str, table: dict, static: dict, meta: dict) -> bool:
    """Fold one frame into the table. True when it carried a full e:74 table."""
    saw_table = False
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return False
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        ev, payload = msg.get("e"), msg.get("d")
        if ev == E_ASSET_INFO and isinstance(payload, list):
            for item in payload:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                pair = str(item["id"])
                rec = meta.setdefault(pair, {})
                if item.get("group"):
                    rec["group"] = item["group"]
                name = _name(item)
                if name:
                    rec["name"] = name
                rec["keys"] = sorted(item)
            continue
        if ev not in (E_FT_TABLE, E_FT_PAYOUT) or not isinstance(payload, list):
            continue
        if ev == E_FT_TABLE and any(isinstance(it, dict) and it.get("min_duration") is not None for it in payload):
            saw_table = True
        for item in payload:
            if not isinstance(item, dict):
                continue
            pair = str(item.get("id") or item.get("pair") or "")
            if not pair or (ev == E_FT_PAYOUT and pair not in table):
                continue
            table[pair] = _ft_row(table.get(pair), item)
            if ev == E_FT_TABLE:
                got = _scalars(item)
                have = static.setdefault(pair, {})
                for key, value in got.items():
                    if key not in have or key in ("min_duration", "max_duration", "locked", "locked_trading"):
                        have[key] = value
    return saw_table


def _row_out(pair: str, row: dict, static: dict, meta: dict) -> dict:
    fields = static.get(pair) or {}
    info = meta.get(pair) or meta.get(pair.upper()) or {}
    # The Fixed Time row already carries group and title. The catalog is only a fill-in.
    return {
        "payout": row.get("payout"),
        "min_s": row.get("min_s"),
        "max_s": row.get("max_s"),
        "locked": bool(row.get("locked")),
        "locked_trading": bool(row.get("locked_trading")),
        "group": fields.get("group") or info.get("group"),
        "name": fields.get("title") or info.get("name"),
        "fields": fields,
    }


def write_minute(minute: int, table: dict, static: dict, meta: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    payouts = {}
    locked = []
    for pair in sorted(table):
        pay = table[pair].get("payout")
        if pay is None:
            continue
        payouts[pair] = pay
        if table[pair].get("locked") or table[pair].get("locked_trading"):
            locked.append(pair)
    line = {"minute": minute, "utc": utc(minute), "n": len(payouts), "payout": payouts, "locked": locked}
    with LOG_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(line, separators=(",", ":")) + "\n")
    now = {
        "written_utc": utc(time.time()),
        "minute": minute,
        "n": len(table),
        "assets": {
            pair: _row_out(pair, table[pair], static, meta)
            for pair in sorted(table)
        },
    }
    tmp = NOW_PATH.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(now), encoding="utf-8")
    tmp.replace(NOW_PATH)
    if meta:
        tmpm = META_PATH.with_suffix(".tmp.json")
        tmpm.write_text(json.dumps(meta), encoding="utf-8")
        tmpm.replace(META_PATH)


def write_status(**fields: object) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fields["utc"] = utc(time.time())
    tmp = STATUS_PATH.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(fields), encoding="utf-8")
    tmp.replace(STATUS_PATH)


async def _run(token: str) -> None:
    table: dict = {}
    static: dict = {}
    meta: dict = {}
    logged: set[int] = set()
    uri_i = 0
    while True:
        uri = F.WS_URIS[uri_i % len(F.WS_URIS)]
        uri_i += 1
        last_rx = time.time()
        last_ping = 0.0
        try:
            async with websockets.connect(
                uri,
                origin=F.ORIGIN,
                additional_headers={
                    "Cookie": f"access_token={token}; session={token}",
                    "User-Agent": F.USER_AGENT,
                },
                ping_interval=None,
                ping_timeout=None,
                open_timeout=15,
                max_size=8 * 1024 * 1024,
                close_timeout=2,
            ) as ws:
                # Payout table only, plus the catalog for group and name.
                # No account select, no order event.
                # A value from the previous socket is not this socket's table.
                table.clear()
                await ws.send(F._fmt(F.E_SUBSCRIBE_EVENTS, [E_FT_PAYOUT, E_FT_TABLE, E_ASSET_INFO]))
                await ws.send(F._fmt(F.E_PING, {}))
                fresh = False
                write_status(state="connected", assets=0)
                print(f"{utc(time.time())} connected · logging payouts", flush=True)
                while True:
                    timeout = 0.5
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
                    except asyncio.TimeoutError:
                        raw = None
                    now = time.time()
                    if raw is not None:
                        last_rx = now
                        if isinstance(raw, bytes):
                            raw = raw.decode("utf-8", errors="replace")
                        if ingest(raw, table, static, meta):
                            fresh = True
                    elif now - last_rx > DEAD_AFTER_S:
                        print(f"{utc(now)} socket silent — reconnecting", flush=True)
                        break
                    if now - last_ping >= PING_EVERY_S:
                        await ws.send(F._fmt(F.E_PING, {}))
                        last_ping = now
                    minute = int(now // 60) * 60
                    if fresh and table and minute not in logged and (now % 60) >= SNAPSHOT_AFTER_S and last_rx >= minute:
                        write_minute(minute, table, static, meta)
                        logged.add(minute)
                        logged = {m for m in logged if m >= minute - 3600}
                        high = sum(
                            1 for row in table.values()
                            if (row.get("payout") or 0) >= 85 and not (row.get("locked") or row.get("locked_trading"))
                        )
                        write_status(state="logging", assets=len(table), catalog=len(meta), open_85=high, minute=minute)
                        print(
                            f"{utc(minute)} snapshot · {len(table)} assets · {high} open at ≥85%",
                            flush=True,
                        )
        except Exception as exc:  # noqa: BLE001 — reconnect; the token is never printed
            print(f"{utc(time.time())} reconnect: {type(exc).__name__}", flush=True)
            write_status(state="reconnecting", error=type(exc).__name__, assets=len(table))
            await asyncio.sleep(2)


def _identity(info: dict) -> tuple[str, str, bool, bool]:
    fields = info.get("fields") or {}
    group = str(fields.get("group") or info.get("group") or "")
    name = str(fields.get("title") or info.get("name") or "")
    otc = "OTC" in str(fields.get("id") or "").upper() or "OTC" in name.upper()
    index = group in {"index", "composite", "stable"} or "index" in name.lower()
    return group, name, otc, index


def _spells(series: list[tuple[int, float]], floor: float) -> list[tuple[int, int, bool]]:
    """Runs of minutes at or above `floor`. A gap of more than one minute ends a run.

    The third value is True when the run is still going at the last logged minute
    (the length is then only a lower bound).
    """
    runs: list[tuple[int, int, bool]] = []
    start = prev = None
    last_minute = series[-1][0] if series else None
    for minute, pay in series:
        if pay >= floor:
            if start is None or prev is None or minute - prev > 60:
                if start is not None:
                    runs.append((start, prev, False))
                start = minute
            prev = minute
        elif start is not None:
            runs.append((start, prev, False))
            start = prev = None
    if start is not None:
        runs.append((start, prev, prev == last_minute))
    return runs


def report() -> None:
    if not LOG_PATH.is_file():
        raise SystemExit(f"no log yet: {LOG_PATH}")
    rows = [json.loads(line) for line in LOG_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("log is empty")
    by_asset: dict[str, list[tuple[int, float]]] = {}
    for row in rows:
        minute = int(row["minute"])
        for pair, pay in row["payout"].items():
            by_asset.setdefault(pair, []).append((minute, float(pay)))
    span_h = (int(rows[-1]["minute"]) - int(rows[0]["minute"])) / 3600
    print(f"minutes logged: {len(rows)}  {rows[0]['utc']} → {rows[-1]['utc']}  ({span_h:.1f}h)")
    now = json.loads(NOW_PATH.read_text(encoding="utf-8")) if NOW_PATH.is_file() else {"assets": {}}
    assets = now.get("assets") or {}

    def show(title: str, pairs: list[str]) -> None:
        print(f"\n{title}")
        for pair in pairs:
            series = by_asset.get(pair) or []
            info = assets.get(pair) or {}
            group, name, _, _ = _identity(info)
            if not series:
                print(f"  {pair}: no minutes")
                continue
            n = len(series)
            ge90 = sum(1 for _, p in series if p >= 90)
            spells = _spells(series, 90.0)
            lengths = [(b - a) // 60 + 1 for a, b, _ in spells]
            open_ended = any(flag for _, _, flag in spells)
            hours: dict[int, int] = {}
            for minute, pay in series:
                if pay >= 90:
                    hour = datetime.fromtimestamp(minute, timezone.utc).hour
                    hours[hour] = hours.get(hour, 0) + 1
            hour_s = ", ".join(f"{h:02d}h×{hours[h]}" for h in sorted(hours)) if hours else "—"
            med = sorted(lengths)[len(lengths) // 2] if lengths else 0
            cens = "  (last spell still open)" if open_ended else ""
            print(
                f"  {pair:16} {group:12} {name:28} now {info.get('payout')}%  "
                f"min {info.get('min_s')}s max {info.get('max_s')}s  "
                f"≥90 {100 * ge90 / n:.1f}% of {n}m  spells {len(lengths)}  "
                f"median {med}m  max {max(lengths) if lengths else 0}m{cens}  hours {hour_s}"
            )

    high, real80 = [], []
    for pair, info in assets.items():
        pay = info.get("payout") or 0
        group, name, otc, index = _identity(info)
        locked = info.get("locked") or info.get("locked_trading")
        if "OTC" in pair.upper():
            otc = True
        if index and not otc and pay >= 85 and not locked:
            high.append(pair)
        if not otc and not index and pay >= 80 and not locked:
            real80.append(pair)
    show("open indices at ≥85% in the latest snapshot", sorted(high, key=lambda p: -(assets[p].get("payout") or 0)))
    show("open real-market (not OTC, not index) at ≥80%", sorted(real80))


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only Fixed Time payout logger")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        report()
        return
    token = pick_token()
    if not token:
        raise SystemExit("No unexpired OT token on disk.")
    asyncio.run(_run(token))


if __name__ == "__main__":
    main()
