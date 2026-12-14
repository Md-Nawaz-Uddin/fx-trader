# AI-Generated Code - 2026-08-08 - GPT-5.4
"""
Trade intelligence from DEMO journal + auto-log.

Run anytime:
  .venv/bin/python ft_insights.py
  .venv/bin/python ft_insights.py --last 30
  .venv/bin/python ft_insights.py --pair AUDUSD

Prints WR by direction, pair, score band, |chg| band, setup tags,
and actionable lessons so we tighten filters from evidence — not guesses.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

ROOT = Path(__file__).resolve().parent
JOURNAL = ROOT / "ft_signal_journal.csv"
AUTO_LOG = ROOT / "ft_auto_trade.jsonl"


def _f(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _setup_tags(reason: str) -> list[str]:
    r = (reason or "").lower()
    tags: list[str] = []
    if "rejection (30s)" in r or "30s entry" in r:
        tags.append("entry_30s")
    elif "rejection (1m)" in r or "(1m)" in r:
        tags.append("entry_1m")
    if "rejection" in r:
        tags.append("rejection")
    if "strong green" in r or "strong red" in r:
        tags.append("strong_color")
    if "loose" in r:
        tags.append("loose_ema")
    if "tight pullback" in r:
        tags.append("tight_ema")
    if "pullback zone" in r:
        tags.append("zone_ema")
    if "stoch turn" in r:
        tags.append("stoch_turn")
    return tags or ["untagged"]


def load_journal_settled(limit: int | None = None) -> list[dict[str, str]]:
    if not JOURNAL.is_file():
        return []
    with JOURNAL.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r.get("result") in {"win", "loss"}]
    if limit:
        rows = rows[-limit:]
    return rows


def load_auto_results(limit_lines: int = 8000) -> dict[str, dict]:
    """journal_id → latest result event with OT open/close."""
    out: dict[str, dict] = {}
    if not AUTO_LOG.is_file():
        return out
    lines = AUTO_LOG.read_text(encoding="utf-8").splitlines()[-limit_lines:]
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") != "result":
            continue
        jid = str(row.get("journal_id") or "")
        if jid:
            out[jid] = row
    return out


def load_auto_places(limit_lines: int = 8000) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not AUTO_LOG.is_file():
        return out
    lines = AUTO_LOG.read_text(encoding="utf-8").splitlines()[-limit_lines:]
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "place_ok" and row.get("journal_id"):
            out[str(row["journal_id"])] = row
    return out


def _wl(rows: list[dict]) -> tuple[int, int, float | None]:
    w = sum(1 for r in rows if r.get("result") == "win")
    l = sum(1 for r in rows if r.get("result") == "loss")
    n = w + l
    return w, l, (100.0 * w / n if n else None)


def _bucket_chg(chg: float) -> str:
    a = abs(chg)
    if a < 0.003:
        return "<0.003"
    if a < 0.004:
        return "0.003–0.004"
    if a < 0.005:
        return "0.004–0.005"
    if a < 0.006:
        return "0.005–0.006"
    return "≥0.006"


def _bucket_score(s: float) -> str:
    if s < 70:
        return "<70"
    if s < 80:
        return "70–79"
    if s < 90:
        return "80–89"
    return "90–100"


def _bucket_move(move: float | None) -> str:
    if move is None:
        return "n/a"
    a = abs(move)
    if a < 0.005:
        return "micro <0.005%"
    if a < 0.015:
        return "small 0.005–0.015%"
    return "larger ≥0.015%"


def enrich_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    results = load_auto_results()
    places = load_auto_places()
    out: list[dict[str, Any]] = []
    for r in rows:
        e: dict[str, Any] = dict(r)
        jid = r.get("id") or ""
        res = results.get(jid, {})
        pl = places.get(jid, {})
        e["tags"] = _setup_tags(r.get("reason") or pl.get("reason") or "")
        e["score_f"] = _f(r.get("score") or pl.get("score"))
        e["chg_f"] = _f(r.get("change_pct") or pl.get("change_pct"))
        e["adx_f"] = _f(r.get("adx") or pl.get("adx"))
        e["policy"] = r.get("policy") or pl.get("policy") or ""
        e["setup_id"] = r.get("setup_id") or pl.get("setup_id") or "legacy"
        e["regime"] = r.get("regime") or pl.get("regime") or "legacy"
        e["quality_f"] = _f(r.get("quality") or pl.get("quality"))
        o, c = res.get("curs_open"), res.get("curs_close")
        e["curs_open"] = o
        e["curs_close"] = c
        try:
            if o is not None and c is not None and float(o) != 0:
                e["move_pct"] = (float(c) - float(o)) / float(o) * 100.0
            else:
                e["move_pct"] = None
        except (TypeError, ValueError):
            e["move_pct"] = None
        out.append(e)
    return out


def lessons_from(rows: list[dict[str, Any]]) -> list[str]:
    """Evidence-based suggestions (need enough sample)."""
    tips: list[str] = []
    if len(rows) < 5:
        return ["Need ≥5 settled trades for reliable lessons — keep DEMO running."]

    def wr_of(subset: list[dict]) -> tuple[float | None, int]:
        w, l, wr = _wl(subset)
        return wr, w + l

    # entry TF
    for tag, label in [("entry_1m", "1m-wick entries"), ("entry_30s", "30s entries")]:
        sub = [r for r in rows if tag in r["tags"]]
        wr, n = wr_of(sub)
        if n >= 3 and wr is not None:
            tips.append(f"{label}: {wr:.0f}% WR on {n} trades")

    # strong color
    sc = [r for r in rows if "strong_color" in r["tags"]]
    wr, n = wr_of(sc)
    if n >= 3 and wr is not None and wr < 50:
        tips.append(
            f"Strong-color (no rejection) is weak ({wr:.0f}% / {n}) — keep hard-blocked."
        )

    # loose ema
    loose = [r for r in rows if "loose_ema" in r["tags"]]
    wr, n = wr_of(loose)
    if n >= 3 and wr is not None and wr < 55:
        tips.append(f"Loose EMA taps underperform ({wr:.0f}% / {n}) — keep veto.")

    # high score losses (false confidence)
    hi = [r for r in rows if r["score_f"] >= 90]
    wr, n = wr_of(hi)
    if n >= 4 and wr is not None and wr < 60:
        tips.append(
            f"Score 90+ only {wr:.0f}% WR ({n}) — score≠edge; trust entry timing more."
        )

    # chg exhaustion
    hot = [r for r in rows if abs(r["chg_f"]) >= 0.005]
    wr, n = wr_of(hot)
    if n >= 3 and wr is not None and wr < 50:
        tips.append(f"|chg|≥0.005 weak ({wr:.0f}% / {n}) — keep cap tight.")

    # micro adverse
    micro_loss = [
        r
        for r in rows
        if r.get("result") == "loss"
        and r.get("move_pct") is not None
        and abs(r["move_pct"]) < 0.015
    ]
    if len(micro_loss) >= 3:
        tips.append(
            f"{len(micro_loss)} losses were micro moves (<0.015%) — "
            "timing/noise; 30s Stoch turn + micro-confirm matter."
        )

    # worst pairs
    by_pair: dict[str, list] = defaultdict(list)
    for r in rows:
        by_pair[r.get("ticker") or "?"].append(r)
    cold = []
    for pair, rs in by_pair.items():
        wr, n = wr_of(rs)
        if n >= 3 and wr is not None and wr < 40:
            cold.append((pair, wr, n))
    cold.sort(key=lambda x: x[1])
    for pair, wr, n in cold[:3]:
        tips.append(f"Cold pair {pair}: {wr:.0f}% on {n} — memory will soft-avoid.")

    # direction
    for act in ("UP", "DOWN"):
        sub = [r for r in rows if r.get("action") == act]
        wr, n = wr_of(sub)
        if n >= 5 and wr is not None:
            tips.append(f"{act} overall: {wr:.0f}% ({n})")

    if not tips:
        tips.append("No strong anti-pattern yet — keep collecting with current TARGET rules.")
    return tips


def print_report(limit: int | None = None, pair_filter: str | None = None) -> dict[str, Any]:
    raw = load_journal_settled(limit=limit)
    if pair_filter:
        pf = pair_filter.upper().replace("/", "").replace("_", "")
        raw = [
            r
            for r in raw
            if pf in (r.get("ticker") or "").upper()
            or pf in (r.get("ot_name") or "").upper().replace("/", "").replace(" ", "")
        ]
    rows = enrich_rows(raw)
    w, l, wr = _wl(rows)

    console.print(
        Panel(
            f"[bold]FT insights[/] · settled {w}W / {l}L"
            + (f" · WR [bold]{wr:.1f}%[/]" if wr is not None else "")
            + (f" · last {limit}" if limit else " · all journal")
            + (f" · pair={pair_filter}" if pair_filter else ""),
            border_style="cyan",
            title="Trade intelligence",
        )
    )
    if not rows:
        console.print("[yellow]No settled trades yet.[/]")
        return {"n": 0}

    def add_group_table(title: str, key_fn) -> None:
        groups: dict[str, list] = defaultdict(list)
        for r in rows:
            groups[key_fn(r)].append(r)
        t = Table(title=title, box=None)
        t.add_column("Bucket")
        t.add_column("W/L")
        t.add_column("WR%")
        t.add_column("n")
        items = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        for name, rs in items:
            ww, ll, wrp = _wl(rs)
            t.add_row(
                name,
                f"{ww}/{ll}",
                f"{wrp:.0f}" if wrp is not None else "—",
                str(ww + ll),
            )
        console.print(t)

    add_group_table("By direction", lambda r: r.get("action") or "?")
    add_group_table("By setup lane", lambda r: r.get("setup_id") or "legacy")
    add_group_table("By market regime", lambda r: r.get("regime") or "legacy")
    add_group_table("By score band", lambda r: _bucket_score(r["score_f"]))
    add_group_table("By |chg| band", lambda r: _bucket_chg(r["chg_f"]))
    add_group_table(
        "By setup tag",
        lambda r: ",".join(r["tags"][:3]),
    )
    add_group_table(
        "By OT move size",
        lambda r: _bucket_move(r.get("move_pct")),
    )

    # Top pairs
    by_pair: dict[str, list] = defaultdict(list)
    for r in rows:
        by_pair[r.get("ticker") or "?"].append(r)
    t = Table(title="By pair (min 2 trades)", box=None)
    t.add_column("Pair")
    t.add_column("W/L")
    t.add_column("WR%")
    for pair, rs in sorted(by_pair.items(), key=lambda kv: -len(kv[1])):
        if len(rs) < 2:
            continue
        ww, ll, wrp = _wl(rs)
        t.add_row(pair, f"{ww}/{ll}", f"{wrp:.0f}" if wrp is not None else "—")
    console.print(t)

    tips = lessons_from(rows)
    console.print(
        Panel(
            "\n".join(f"• {x}" for x in tips),
            border_style="yellow",
            title="Actionable lessons",
        )
    )

    try:
        from ft_goals import GOALS, compare_session

        cmp = compare_session(w, l)
        console.print(
            f"[cyan]vs goals:[/] {cmp['verdict']} · "
            f"target {GOALS.target_wr:.0f}% (Δ {cmp.get('vs_target')}) · "
            f"breakeven {GOALS.breakeven_wr:.0f}%"
        )
    except Exception:  # noqa: BLE001
        pass

    return {"n": w + l, "wins": w, "losses": l, "wr": wr, "lessons": tips}


def recent_lessons_line(n: int = 20) -> str:
    """One-liner for UI banners."""
    rows = enrich_rows(load_journal_settled(limit=n))
    if len(rows) < 3:
        return "insights: need more settled trades"
    tips = lessons_from(rows)
    return "insights: " + tips[0]


def main() -> None:
    ap = argparse.ArgumentParser(description="FT DEMO trade intelligence")
    ap.add_argument("--last", type=int, default=None, help="Only last N settled trades")
    ap.add_argument("--pair", type=str, default=None, help="Filter ticker/pair")
    args = ap.parse_args()
    print_report(limit=args.last, pair_filter=args.pair)


if __name__ == "__main__":
    main()
