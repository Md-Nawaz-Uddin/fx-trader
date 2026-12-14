# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Forex strategy lab — run this.

  python -m forex.test
  python -m forex.test --force-fetch

Works from ~/ps-docs or ~/ps-docs/forex (uses the project venv via `python`
shim, or .venv/bin/python).

Loads isolated forex cache (Olymp Trade *spot Forex* 1m bars — not FT OTC).
Scores every professional setup on 5m / 15m / 1h, paths SL/TP with breakeven
trail, prints WR / EV, and stores scores under forex/data/ so the next hunt
can prefer +EV combos.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from forex.cache import fetch_histories, load_cache
from forex.config import DATA_DIR, LAB_HISTORY_PATH, LAB_REPORT_PATH, LAB_TAPS_PATH
from forex.lab import run_lab
from forex.memory import load_history, persist_lab


def main() -> None:
    ap = argparse.ArgumentParser(description="Forex setup lab + hunt report")
    ap.add_argument("--force-fetch", action="store_true", help="Refresh forex/.ot_fx_cache (OT Forex/CFD: FX, stocks, metals, … — not OTC)")
    ap.add_argument("--no-trail", action="store_true", help="Disable breakeven trail")
    ap.add_argument(
        "--cache",
        action="store_true",
        help="Walk the runner's warm cache instead of the official tape",
    )
    ap.add_argument(
        "--days",
        type=float,
        default=None,
        help="Walk only the newest N days of the official tape",
    )
    args = ap.parse_args()
    console = Console()
    source = "forex/.ot_fx_cache"
    if args.force_fetch:
        hist = fetch_histories(force=True)
    elif args.cache:
        hist = load_cache()
    else:
        # Olymp Trade's own candles, months deep (python -m forex.backfill).
        from forex.tape import load_lab_histories, load_tape

        if args.days is not None:
            hist, source = load_tape(since_days=args.days), "official tape (forex/.ot_fx_tape)"
        else:
            hist, source = load_lab_histories()
    if not hist:
        hist = fetch_histories(force=True)
    if not hist:
        console.print(
            "[red]No Forex history.[/] Put a token in forex/.ot_access_token "
            "then: python -m forex.test --force-fetch"
        )
        return
    prev = load_history()
    payload = run_lab(hist, manage=not args.no_trail)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    taps = list(payload.get("taps") or [])
    persist_lab(payload, taps)
    payload.pop("taps", None)

    o = payload["overall"]
    prev_line = ""
    if prev:
        po = (prev[-1].get("overall") or {})
        prev_line = (
            f"\nPrevious lab {prev[-1].get('generated_at')}: "
            f"n={po.get('n')} WR={po.get('wr_pct')}% EV={po.get('expectancy_r')}R"
        )
    # Every stop is priced with the commission table in force; say how old it is.
    import time as _time

    from forex.costs import commission_table_at

    read_at = commission_table_at()
    if read_at is None:
        cost_line = "\n[yellow]Costs: no dated commission table — run python -m forex.backfill[/]"
    else:
        age_d = (_time.time() - read_at) / 86400.0
        cost_line = (
            "\nCosts: Olymp Trade's commission table read "
            f"{_time.strftime('%Y-%m-%d %H:%M', _time.gmtime(read_at))} UTC"
        )
        if age_d > 7:
            cost_line += (
                f" [yellow]({age_d:.0f} days old; the rates move — "
                "run python -m forex.backfill)[/]"
            )
    console.print(
        Panel(
            f"[bold]Forex lab[/] · {len(hist)} OT CFD assets (FX/stocks/metals/…) from {source}\n"
            f"{payload['pair_hours']} pair-hours · n={o['n']} · "
            f"settled WR={o['wr_pct']}% · EV={o['expectancy_r']}R"
            f"{prev_line}{cost_line}\n"
            f"{payload['note']}",
            border_style="cyan",
        )
    )
    t = Table(title="By setup", box=None)
    t.add_column("Setup")
    t.add_column("n")
    t.add_column("W/L")
    t.add_column("WR%")
    t.add_column("EV(R)")
    t.add_column("Wilson90")
    for name, b in payload["by_setup"].items():
        t.add_row(
            name,
            str(b["n"]),
            f"{b['wins']}/{b['losses']}",
            str(b["wr_pct"]),
            str(b["expectancy_r"]),
            str(b["wilson90_lower_pct"]),
        )
    console.print(t)

    t2 = Table(title="By timeframe (scanner picks these live)", box=None)
    t2.add_column("TF")
    t2.add_column("n")
    t2.add_column("WR%")
    t2.add_column("EV(R)")
    for name, b in payload["by_tf"].items():
        t2.add_row(name, str(b["n"]), str(b["wr_pct"]), str(b["expectancy_r"]))
    console.print(t2)

    t_cls = Table(title="By asset class (OT Forex/CFD book)", box=None)
    t_cls.add_column("class")
    t_cls.add_column("n")
    t_cls.add_column("WR%")
    t_cls.add_column("EV(R)")
    for name, b in (payload.get("by_class") or {}).items():
        t_cls.add_row(name, str(b["n"]), str(b["wr_pct"]), str(b["expectancy_r"]))
    console.print(t_cls)

    t_sess = Table(title="By UTC session (5m+15m+1h taps)", box=None)
    for col in ("session", "n", "WR%", "EV(R)", "time stops"):
        t_sess.add_column(col)
    for name, b in (payload.get("by_session") or {}).items():
        t_sess.add_row(name, str(b["n"]), str(b["wr_pct"]), str(b["expectancy_r"]), str(b["time_stops"]))
    console.print(t_sess)

    t3 = Table(title="Best +EV combos (n≥20) — stored for next hunt", box=None)
    t3.add_column("combo")
    t3.add_column("n")
    t3.add_column("WR%")
    t3.add_column("EV(R)")
    for row in payload["best_positive"][:12]:
        t3.add_row(row["combo"], str(row["n"]), str(row["wr_pct"]), str(row["expectancy_r"]))
    console.print(t3)

    gate_open = bool(payload.get("gate_open", True))
    live_rows = (
        (payload.get("hunter") or {}).get("lab_memory")
        if gate_open
        else payload.get("gate_candidates")
    ) or []
    t_live = Table(
        title=(
            "LIVE GATE — setup@tf × asset class × UTC session the hunter may take"
            if gate_open
            else "CANDIDATE ROWS — shown for reference, the hunter takes none of them"
        ),
        box=None,
    )
    for col in ("combo", "class", "session", "n", "WR%", "Wilson90", "EV(R)"):
        t_live.add_column(col)
    for row in live_rows:
        t_live.add_row(
            row["combo"],
            str(row.get("asset_class") or "*"),
            str(row.get("session") or "all"),
            str(row["n"]),
            str(row["wr_pct"]),
            str(row.get("wilson90_lower_pct", "")),
            str(row["expectancy_r"]),
        )
    if not live_rows:
        t_live.add_row("— none —", "", "", "", "", "", "")
    console.print(t_live)

    chk = payload.get("gate_check") or {}
    if chk.get("gate_n") is not None:
        ok = bool(chk.get("passes"))
        console.print(
            Panel(
                f"On the trades it was chosen from: n={chk['gate_n']} "
                f"EV={chk['gate_ev_r']:+.3f}R (whole 5m book {chk['book_ev_r']:+.3f}R)\n"
                f"Fitted on the past, scored on the trades after: n={chk['forward_n']} "
                f"EV={chk['forward_ev_r']:+.3f}R\n"
                f"Same results dealt at random, gate refitted: "
                f"EV={chk['shuffle_mean_ev_r']:+.3f}R on average · "
                f"{chk['shuffle_p'] * 100:.0f}% of shuffles do at least as well\n"
                f"[bold]{chk['verdict']}[/]\n"
                + (
                    "[green]Gate OPEN — the hunter may take the rows above.[/]"
                    if gate_open
                    else "[red]Gate CLOSED — the hunter takes no new trade until "
                    "a rebuild passes this check.[/]"
                ),
                title="Is the gate real?",
                border_style="green" if ok else "red",
            )
        )
    elif chk.get("verdict"):
        console.print(
            f"[dim]Gate check: {chk['verdict']}[/]"
            + ("" if gate_open else " [red]· gate CLOSED, no new trades[/]")
        )

    ot_rows = payload.get("ot_ports_ranked") or []
    if ot_rows:
        t_ot = Table(title="OT Market ports (lab rank — promote +EV@5min to HUNT)", box=None)
        t_ot.add_column("combo")
        t_ot.add_column("n")
        t_ot.add_column("WR%")
        t_ot.add_column("EV(R)")
        for row in ot_rows[:18]:
            t_ot.add_row(
                row["combo"],
                str(row["n"]),
                str(row["wr_pct"]),
                str(row["expectancy_r"]),
            )
        console.print(t_ot)

    hunt = payload["hunter"]
    mem = hunt.get("lab_memory") or []
    console.print(
        f"[bold]Hunt now[/] · scanned {hunt['pairs_scanned']} "
        f"(5m +EV combos only) · qualifying {hunt['qualifying']} · "
        f"lab +EV combos remembered {len(mem)}"
    )
    for item in hunt["top"]:
        mark = " [green]+EV[/]" if item.get("lab_plus_ev") else ""
        console.print(
            f"  [cyan]{item['ticker']}[/] {item.get('asset_class','')} {item['tf']} {item['setup']} "
            f"{item['side']} — {item['reason']}{mark}"
        )
    console.print(
        f"[dim]Scores stored → {LAB_REPORT_PATH}\n"
        f"  taps {len(taps)} → {LAB_TAPS_PATH}\n"
        f"  history append → {LAB_HISTORY_PATH}[/]"
    )


if __name__ == "__main__":
    main()
