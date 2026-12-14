# AI-Generated Code - 2026-09-15 - Composer
"""Fast experiment harness — compare exit modes / costs without DEMO hours.

  python -m forex.sweep              # exit modes, with costs
  python -m forex.sweep --gross      # also show cost-free numbers

Each variant re-walks the cached OT 1m tape, so a whole "what if" study takes
seconds instead of waiting for live SL/TP fills.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rich.console import Console
from rich.table import Table

from forex.cache import load_cache
from forex.config import (
    HUNT_SETUP_IDS,
    MAX_COST_R,
    RR,
    SL_ATR,
    STOP_PROFILE_HIGH,
    STOP_PROFILE_LOW,
    STOP_PROFILE_MID,
    TIMEFRAMES,
)
from forex.lab import pack, walk_combo
from forex.risk import StopProfile

console = Console()
MODES = ("be", "chandelier", "be_then_atr")


def variant(
    hist: dict,
    *,
    mode: str,
    with_costs: bool,
    setups: tuple[str, ...],
    specs: list[dict],
    max_cost_r: float | None = None,
) -> tuple[dict, dict[str, dict]]:
    taps: list[dict] = []
    for ticker, df in hist.items():
        for sid in setups:
            for spec in specs:
                taps.extend(
                    walk_combo(
                        ticker,
                        df,
                        sid,
                        spec,
                        mode=mode,
                        with_costs=with_costs,
                        max_cost_r=None,  # gate is applied below, per variant
                    )
                )
    if max_cost_r is not None:
        taps = [t for t in taps if float(t.get("cost_r") or 0.0) <= max_cost_r]
    by_setup: dict[str, list] = {}
    for t in taps:
        by_setup.setdefault(t["setup_id"], []).append(t)
    return pack(taps), {k: pack(v) for k, v in sorted(by_setup.items())}


def profile_table(hist: dict, setups: tuple[str, ...], rule: str = "5min") -> None:
    """Score the confidence stop profiles against the flat geometry they replace.

    The live book only ever ran one shape (SL_ATR 1.2 / RR 2.0 / 2.5xATR clamp),
    so the tiers in config need evidence before they go live.
    """
    spec = next((s for s in TIMEFRAMES if s["rule"] == rule), None)
    if spec is None:
        return
    variants = [
        ("flat (was live)", (SL_ATR, RR, 0.4, 2.5, 1.0)),
        ("low", STOP_PROFILE_LOW),
        ("mid", STOP_PROFILE_MID),
        ("high", STOP_PROFILE_HIGH),
    ]
    t = Table(title=f"Confidence stop profiles · {rule} · net of costs", box=None)
    for col in ("profile", "SL×ATR", "RR", "clamp", "n", "WR%", "EV(R)", "Wilson90", "time stops", "median min"):
        t.add_column(col)
    for label, vals in variants:
        sl_atr, rr, mn, mx, tscale = vals
        prof = StopProfile(
            name=label, sl_atr=sl_atr, rr=rr,
            min_atr_mult=mn, max_atr_mult=mx, time_stop_scale=tscale,
        )
        taps: list[dict] = []
        for ticker, df in hist.items():
            for sid in setups:
                taps.extend(
                    walk_combo(
                        ticker, df, sid, spec,
                        profile=prof, time_stop_scale=tscale, max_cost_r=MAX_COST_R,
                    )
                )
        o = pack(taps)
        held = sorted(float(x["held_min"]) for x in taps)
        med = held[len(held) // 2] if held else 0.0
        t.add_row(
            label, f"{sl_atr:.1f}", f"{rr:.1f}", f"{mx:.1f}",
            str(o["n"]), str(o["wr_pct"]), str(o["expectancy_r"]),
            str(o["wilson90_lower_pct"]), str(o["time_stops"]), f"{med:.0f}",
        )
    console.print(t)
    console.print(
        "[dim]Live picks a row by confidence score (config CONF_TIER_*). "
        "Median minutes is why long trades happen — the time stop caps it.[/]"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Forex exit/cost sweep")
    ap.add_argument("--gross", action="store_true", help="also run without costs")
    ap.add_argument(
        "--profiles",
        action="store_true",
        help="score the confidence stop/target profiles instead of exit modes",
    )
    args = ap.parse_args()

    hist = load_cache()
    if not hist:
        console.print("[red]No cache.[/] Run: python -m forex.test --force-fetch")
        return

    setups = tuple(HUNT_SETUP_IDS)
    if args.profiles:
        console.print(f"[cyan]Profile sweep[/] {len(hist)} assets · setups {list(setups)}")
        profile_table(hist, setups)
        return
    console.print(f"[cyan]Sweep[/] {len(hist)} assets · setups {list(setups)}")

    table = Table(title="Timeframe × exit mode, net of real costs", box=None)
    for col in ("TF", "mode", "cost gate", "n", "WR%", "EV(R)", "R sum", "avg cost R"):
        table.add_column(col)

    best: tuple[float, str, str, str] | None = None
    detail: dict[str, dict[str, dict]] = {}
    for spec in TIMEFRAMES:
        for mode in MODES:
            for gate in (None, MAX_COST_R):
                overall, by_setup = variant(
                    hist,
                    mode=mode,
                    with_costs=True,
                    setups=setups,
                    specs=[spec],
                    max_cost_r=gate,
                )
                if overall["n"] < 25:
                    continue
                key = f"{spec['rule']}|{mode}|{gate}"
                detail[key] = by_setup
                if best is None or overall["expectancy_r"] > best[0]:
                    best = (overall["expectancy_r"], spec["rule"], mode, key)
                table.add_row(
                    spec["rule"],
                    mode,
                    "off" if gate is None else f"≤{gate}R",
                    str(overall["n"]),
                    str(overall["wr_pct"]),
                    str(overall["expectancy_r"]),
                    str(overall["r_sum"]),
                    str(overall.get("avg_cost_r", "-")),
                )
    console.print(table)

    if args.gross:
        g = Table(title="Same, but ignoring costs (the old, wrong view)", box=None)
        for col in ("TF", "mode", "n", "WR%", "EV(R)"):
            g.add_column(col)
        for spec in TIMEFRAMES:
            for mode in MODES:
                o, _ = variant(
                    hist, mode=mode, with_costs=False, setups=setups, specs=[spec]
                )
                if o["n"] < 25:
                    continue
                g.add_row(
                    spec["rule"], mode, str(o["n"]), str(o["wr_pct"]), str(o["expectancy_r"])
                )
        console.print(g)

    if best:
        console.print(
            f"[green]Best net config:[/] {best[1]} · {best[2]} (EV {best[0]}R)"
        )
        t2 = Table(title=f"By setup · {best[1]} · {best[2]} · net", box=None)
        for col in ("setup", "n", "WR%", "EV(R)", "Wilson90"):
            t2.add_column(col)
        for sid, b in detail[best[3]].items():
            t2.add_row(
                sid,
                str(b["n"]),
                str(b["wr_pct"]),
                str(b["expectancy_r"]),
                str(b["wilson90_lower_pct"]),
            )
        console.print(t2)
    console.print(
        "[dim]Costs = spread+commission estimate per asset class "
        "(forex/config.py COST_BPS_BY_CLASS). Calibrate from real DEMO fills.[/]"
    )


if __name__ == "__main__":
    main()
