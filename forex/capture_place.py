# AI-Generated Code - 2026-09-14 - Claude Opus 4.6
"""
Capture the Olymp Trade Forex place frame (SL/TP).

Uses Chrome DevTools Protocol so we see every WebSocket frame even when
the page reuses sockets. Logs:
  • every client send (t=2) → forex/data/fx_ws_sent.jsonl
  • interesting place/SL/TP hits → forex/data/fx_ws_capture.jsonl

  cd ~/ps-docs && source .venv/bin/activate
  python -m forex.capture_place

In the Chromium window:
  1. Log in if needed
  2. Forex tab · DEMO · set SL+TP · place $1 once
  3. Wait until the terminal prints a green 'sent' line
  4. Ctrl+C
"""

from __future__ import annotations

import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console
from rich.panel import Panel

from forex.config import DATA_DIR

console = Console()
OUT_PATH = DATA_DIR / "fx_ws_capture.jsonl"
SENT_PATH = DATA_DIR / "fx_ws_sent.jsonl"
PROFILE_DIR = _ROOT / ".ot_browser_profile"
PLATFORM = "https://olymptrade.com/platform"

KEEP_RE = re.compile(
    r"stop_loss|take_profit|stopLoss|takeProfit|"
    r"multiplicator|multiplier|sl_price|tp_price|"
    r'"amount"|"volume"|"dir"|"direction"|"buy"|"sell"|'
    r"account_id|group\":\"demo",
    re.I,
)
SKIP_E = {1, 11, 283, 1002, 1003, 1009, 1051, 1097}


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _append(path: Path, row: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _event_codes(raw: str) -> list[int]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    msgs = data if isinstance(data, list) else [data]
    out: list[int] = []
    for msg in msgs:
        if isinstance(msg, dict) and isinstance(msg.get("e"), int):
            out.append(int(msg["e"]))
    return out


def _is_client_request(raw: str) -> bool:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False
    msgs = data if isinstance(data, list) else [data]
    return any(isinstance(m, dict) and m.get("t") == 2 for m in msgs)


def _interesting(raw: str) -> bool:
    if not raw or not raw.strip().startswith(("[", "{")):
        return False
    codes = _event_codes(raw)
    if codes and all(c in SKIP_E for c in codes) and not KEEP_RE.search(raw):
        return False
    if KEEP_RE.search(raw):
        return True
    if _is_client_request(raw):
        # Any non-tick client request — keep for place hunting
        if not codes or any(c not in SKIP_E for c in codes):
            return True
    return False


def _preview(raw: str, n: int = 500) -> str:
    return raw if len(raw) <= n else raw[:n] + "…"


def main() -> int:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        console.print(
            "[red]Playwright missing. "
            "Run: .venv/bin/pip install playwright && "
            ".venv/bin/playwright install chromium[/]"
        )
        return 1

    console.print(
        Panel(
            "[bold]Forex WS place capture (CDP)[/]\n\n"
            "Chromium opens with your OT profile.\n"
            "Forex · DEMO · SL+TP · place [green]$1[/] once.\n"
            f"All client sends → [cyan]{SENT_PATH.name}[/]\n"
            f"Interesting hits → [cyan]{OUT_PATH.name}[/]\n\n"
            "You should see [dim]CDP attached[/] then [dim]WS created[/].\n"
            "Ctrl+C when a green [green]HIT sent[/] line appears.",
            border_style="green",
        )
    )
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"ws": 0, "sent": 0, "recv": 0, "hits": 0, "client": 0}

    with sync_playwright() as p:
        launch_kwargs = {
            "user_data_dir": str(PROFILE_DIR),
            "headless": False,
            "viewport": {"width": 1400, "height": 900},
            "args": ["--disable-blink-features=AutomationControlled"],
        }
        try:
            context = p.chromium.launch_persistent_context(
                **launch_kwargs, channel="chrome"
            )
        except Exception:  # noqa: BLE001
            context = p.chromium.launch_persistent_context(**launch_kwargs)

        # Fresh page so sockets are created after CDP is attached.
        for old in list(context.pages):
            try:
                if old != context.pages[0]:
                    old.close()
            except Exception:  # noqa: BLE001
                pass
        page = context.new_page()

        cdp = context.new_cdp_session(page)
        cdp.send("Network.enable")
        console.print("[dim]CDP Network.enable attached[/]")

        request_urls: dict[str, str] = {}

        def on_ws_created(params: dict) -> None:
            rid = str(params.get("requestId") or "")
            url = str(params.get("url") or "")
            request_urls[rid] = url
            stats["ws"] += 1
            console.print(f"[dim]WS created[/] {url[:100]}")

        def on_ws_sent(params: dict) -> None:
            stats["sent"] += 1
            rid = str(params.get("requestId") or "")
            url = request_urls.get(rid, "")
            resp = params.get("response") or {}
            raw = str(resp.get("payloadData") or "")
            if not raw:
                return
            if "olymptrade" not in url and "otp" not in url and url:
                return
            if _is_client_request(raw):
                stats["client"] += 1
                _append(
                    SENT_PATH,
                    {
                        "ts_utc": _ts(),
                        "dir": "sent",
                        "url": url,
                        "e": _event_codes(raw),
                        "raw": raw[:30000],
                    },
                )
                console.print(
                    f"[yellow]client send e={_event_codes(raw)}[/] {_preview(raw, 220)}"
                )
            if _interesting(raw):
                stats["hits"] += 1
                _append(
                    OUT_PATH,
                    {
                        "ts_utc": _ts(),
                        "dir": "sent",
                        "url": url,
                        "e": _event_codes(raw),
                        "raw": raw[:30000],
                    },
                )
                console.print(f"[green]HIT sent[/] {_preview(raw)}")

        def on_ws_recv(params: dict) -> None:
            stats["recv"] += 1
            rid = str(params.get("requestId") or "")
            url = request_urls.get(rid, "")
            resp = params.get("response") or {}
            raw = str(resp.get("payloadData") or "")
            if not raw:
                return
            if "olymptrade" not in url and "otp" not in url and url:
                return
            if _interesting(raw):
                stats["hits"] += 1
                _append(
                    OUT_PATH,
                    {
                        "ts_utc": _ts(),
                        "dir": "recv",
                        "url": url,
                        "e": _event_codes(raw),
                        "raw": raw[:30000],
                    },
                )
                console.print(f"[cyan]HIT recv[/] {_preview(raw)}")

        cdp.on("Network.webSocketCreated", on_ws_created)
        cdp.on("Network.webSocketFrameSent", on_ws_sent)
        cdp.on("Network.webSocketFrameReceived", on_ws_recv)

        console.print(f"[dim]Opening {PLATFORM} …[/]")
        page.goto(PLATFORM, wait_until="domcontentloaded", timeout=120_000)
        # Force a reload so the OT socket is created under this CDP session.
        page.reload(wait_until="domcontentloaded", timeout=120_000)
        console.print(
            "[green]Ready.[/] Place the DEMO Forex trade with SL+TP now.\n"
            "[dim]Every client send prints in yellow; place/SL hits in green.[/]"
        )

        try:
            while True:
                time.sleep(0.4)
                # Soft heartbeat so user knows it is alive
                if int(time.time()) % 30 == 0:
                    console.print(
                        f"[dim]alive · ws={stats['ws']} sent={stats['sent']} "
                        f"client={stats['client']} hits={stats['hits']}[/]"
                    )
                    time.sleep(1.0)
        except KeyboardInterrupt:
            console.print(
                f"\n[bold]Stopped.[/] ws={stats['ws']} · "
                f"frames_sent={stats['sent']} · client_sends={stats['client']} · "
                f"hits={stats['hits']}\n"
                f"  {SENT_PATH}\n  {OUT_PATH}"
            )
        finally:
            try:
                context.close()
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
