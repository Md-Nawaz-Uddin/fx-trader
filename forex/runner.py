# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Paper / hunt runner — isolated token + DEMO account opt-in."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console
from rich.panel import Panel

from forex.cache import fetch_histories, load_cache
from forex.config import DATA_DIR, TOKEN_PATH
from forex.live import start_live
from forex.ot_trader import DemoForexTrader
from forex.scan import hunt_snapshot
from forex.session import DemoPrefs, ask_demo_prefs, ensure_token

console = Console()
SESSION_LOG = DATA_DIR / "fx_auto_trade.jsonl"


def _log(event: str, **kwargs: object) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        **kwargs,
    }
    with SESSION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Forex paper hunt (isolated DEMO)")
    ap.add_argument("--paper", action="store_true")
    ap.add_argument("--force-fetch", action="store_true")
    ap.add_argument(
        "--once",
        action="store_true",
        help="One hunt snapshot then exit (no live ticks)",
    )
    ap.add_argument(
        "--no-prompt",
        action="store_true",
        help="Skip DEMO questions (paper/hunt only)",
    )
    args = ap.parse_args()

    tok = ensure_token(interactive=not args.no_prompt)
    console.print(
        Panel(
            "[bold]Forex hunter[/] · Olymp Trade spot CFD · live ticks like 1m FT\n"
            f"Token file: [cyan]{TOKEN_PATH}[/] · {'ok' if tok else 'MISSING'}\n"
            "[bold red]Real account never used[/] · group=demo · Ctrl+C stops live",
            border_style="green",
        )
    )
    prefs = ask_demo_prefs(interactive=not args.no_prompt)
    trader: DemoForexTrader | None = None
    if prefs.enabled and tok:
        trader = DemoForexTrader(prefs, tok)
        console.print("[dim]Discovering DEMO account_id (e:55)…[/]")
        prefs = trader.discover_accounts()
        if prefs.demo_account_id is None:
            console.print(
                "[yellow]No DEMO account_id on this token — auto-place stays off. "
                "Paper hunt still runs.[/]"
            )
            prefs.enabled = False
        else:
            ok, why = prefs.place_allowed()
            console.print(
                f"[green]DEMO auto-trade ON[/] · cap=${prefs.amount:g} · "
                f"max={prefs.max_trades} · account_id={prefs.demo_account_id}\n"
                f"[dim]real ids blocked={prefs.real_ids_blocked or 'none yet'} · "
                f"place gate={'ready' if ok else why}[/]"
            )
            _log(
                "session_start",
                demo_account_id=prefs.demo_account_id,
                amount=prefs.amount,
                stake_cap=prefs.amount,
                max_trades=prefs.max_trades,
                real_ids_blocked=prefs.real_ids_blocked,
                group="demo",
            )
    elif prefs.enabled and not tok:
        console.print("[red]DEMO requested but no Forex token — hunt only.[/]")
        prefs.enabled = False

    hist = fetch_histories(force=args.force_fetch) if args.force_fetch else load_cache()
    if not hist:
        console.print(
            "[red]No Forex cache. Run: python -m forex.test --force-fetch[/]"
        )
        return
    from forex.config import MIN_WARM_1M
    from forex.live import warm_summary

    warm = warm_summary(hist)
    console.print(
        f"Warm 1m candles · pairs={warm['n']} · median={warm['median']} · "
        f"min={warm['min']} · thin(<{MIN_WARM_1M})={warm['thin']}"
    )
    if not warm["ok"]:
        console.print(
            "[yellow]Cache looks thin for setups — refreshing OT history…[/]"
        )
        hist = fetch_histories(force=True)
        warm = warm_summary(hist)
        console.print(
            f"After fetch · pairs={warm['n']} · median={warm['median']} · "
            f"thin={warm['thin']}"
        )
    # Freshness gate: a deep but month-old tape scores setups on dead
    # prices (2026-10-20: 758h-old cache passed every warm check).
    from forex.cache import newest_bar_age_s
    from forex.config import CACHE_MAX_AGE_S

    bar_age = newest_bar_age_s(hist)
    if bar_age is not None and bar_age > CACHE_MAX_AGE_S:
        console.print(
            f"[yellow]Warm tape is stale — newest bar is "
            f"{bar_age / 3600:.1f}h old (limit {CACHE_MAX_AGE_S / 3600:.0f}h) "
            "— refreshing OT history before any decisions…[/]"
        )
        hist = fetch_histories(force=True)
        warm = warm_summary(hist)
        bar_age = newest_bar_age_s(hist)
        age_txt = f"{bar_age / 60:.0f}m" if bar_age is not None else "unknown"
        console.print(
            f"After fetch · pairs={warm['n']} · median={warm['median']} · "
            f"newest bar age={age_txt}"
        )
    snap = hunt_snapshot(hist, now=datetime.now(timezone.utc).timestamp())
    mem_n = len(snap.get("lab_memory") or [])
    console.print(
        f"Scanned {snap['pairs_scanned']} CFD assets · "
        f"{snap['qualifying']} qualifying now · lab +EV remembered {mem_n}"
    )
    from forex.memory import gate_status

    gate = gate_status()
    if not gate["open"]:
        fwd = gate.get("forward_ev_r")
        detail = (
            f" (rows picked on earlier trades scored {float(fwd):+.2f}R on the "
            f"{gate.get('forward_n')} trades after them)"
            if fwd is not None
            else ""
        )
        console.print(
            Panel(
                f"[bold]No new trades.[/] {gate['why']}{detail}.\n"
                "An open trade is still managed to its exit. Entries resume "
                "when [cyan]python -m forex.test[/] rebuilds a lab that passes.\n"
                "Meanwhile every signal a candidate row would have taken is "
                "logged to data/fx_shadow.jsonl; [cyan]python -m forex.replay[/] "
                "checks the lab against them.",
                title="GATE CLOSED",
                border_style="red",
            )
        )
    _log("gate_status", **gate)
    for item in snap["top"]:
        mark = " +EV" if item.get("lab_plus_ev") else ""
        cls = item.get("asset_class") or ""
        console.print(
            f"  [cyan]{item['ticker']:8}[/] {cls:8} {item['tf']:6} "
            f"{item['setup']:16} {item['side']:4} {item['reason']}{mark}"
        )
    if not snap["top"]:
        console.print("[dim]No live setup on cache snapshot — live loop will wait for ticks.[/]")
    if trader and prefs.enabled:
        console.print(
            "[green]OT Forex place ready[/] · e:1032 with amount-type SL/TP · "
            "DEMO only · real ids blocked"
        )
    if args.paper:
        from forex.lab import run_lab
        from forex.memory import persist_lab
        from forex.tape import load_lab_histories

        # The lab walks Olymp Trade's own candles when the deep tape exists.
        lab_hist, lab_src = load_lab_histories()
        console.print(f"[dim]Paper lab on {lab_src}[/]")
        payload = run_lab(lab_hist or hist)
        taps = list(payload.get("taps") or [])
        persist_lab(payload, taps)
        o = payload["overall"]
        console.print(
            f"Paper lab n={o['n']} WR={o['wr_pct']}% EV={o['expectancy_r']}R → stored in forex/data/"
        )
    if args.once or not tok:
        return
    live_prefs = prefs if prefs.enabled else DemoPrefs(enabled=False)
    start_live(
        tok,
        hist,
        live_prefs,
        trader if live_prefs.enabled else None,
    )


if __name__ == "__main__":
    main()
