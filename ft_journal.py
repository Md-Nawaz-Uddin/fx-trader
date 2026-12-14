# AI-Generated Code - 2026-08-07 - Cursor
"""
Fixed Time signal / trade journal.

Logs each NEW qualified UP/DOWN signal from the OT sync.
Auto DEMO fills win/loss + OT open/close/move when deals settle.
"""

from __future__ import annotations

import csv
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

JOURNAL_PATH = Path(__file__).resolve().parent / "ft_signal_journal.csv"

FIELDS = [
    "id",
    "session_id",
    "ts_utc",
    "ot_name",
    "ticker",
    "asset_class",
    "payout_pct",
    "breakeven_wr",
    "setup_id",
    "regime",
    "quality",
    "block_tags",
    "indicators_json",
    "entry_second",
    "action",
    "expiry",
    "interval",
    "score",
    "confidence",
    "confluence_n",
    "trend",
    "live_price",
    "change_pct",
    "reason",
    "taken",  # yes / no / auto / ""
    "result",  # win / loss / skip / ""
    "notes",
    # enriched (optional on older rows)
    "setup_tags",
    "policy",
    "adx",
    "bars_30s",
    "entry_tf",
    "curs_open",
    "curs_close",
    "move_pct",
    "balance_change",
]

DEDUPE_S = 90.0


def _tags_from_reason(reason: str) -> str:
    r = (reason or "").lower()
    tags: list[str] = []
    if "30s" in r:
        tags.append("entry_30s")
    elif "1m" in r:
        tags.append("entry_1m")
    if "rejection" in r:
        tags.append("rejection")
    if "stoch turn" in r:
        tags.append("stoch_turn")
    if "tight" in r:
        tags.append("tight_ema")
    if "loose" in r:
        tags.append("loose_ema")
    return "|".join(tags)


class SignalJournal:
    def __init__(self) -> None:
        self.path = JOURNAL_PATH
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._last_key: tuple[str, str] | None = None
        self._last_log_ts = 0.0
        self.session_ids: list[str] = []
        self._ensure_header()

    def new_session(self) -> None:
        self.session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self._last_key = None
        self._last_log_ts = 0.0
        self.session_ids = []

    def _ensure_header(self) -> None:
        if not self.path.is_file() or self.path.stat().st_size == 0:
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()
            return
        # Migrate: rewrite header if new columns missing
        with self.path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields = reader.fieldnames or []
            rows = list(reader)
        if list(old_fields) == FIELDS:
            return
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})

    def log_signal(self, opp, interval: str, *, policy: str = "") -> str | None:
        if not getattr(opp, "qualifies", False):
            return None
        action = getattr(opp, "action", "")
        if action not in {"UP", "DOWN"}:
            return None

        key = (opp.ot_name, action)
        now = time.time()
        if key == self._last_key and now - self._last_log_ts < DEDUPE_S:
            return None

        reason = (opp.reason or "")[:120]
        sid = uuid.uuid4().hex[:8]
        entry_tf = "30s" if "30s" in reason else "1m" if "1m" in reason else ""
        row = {
            "id": sid,
            "session_id": self.session_id,
            "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "ot_name": opp.ot_name,
            "ticker": opp.ticker,
            "asset_class": str(getattr(opp, "asset_class", "") or ""),
            "payout_pct": f"{float(getattr(opp, 'payout_pct', 0) or 0):.1f}",
            "breakeven_wr": f"{float(getattr(opp, 'breakeven_wr', 0) or 0):.1f}",
            "setup_id": str(getattr(opp, "setup_id", "") or ""),
            "regime": str(getattr(opp, "regime", "") or ""),
            "quality": f"{float(getattr(opp, 'quality', 0) or 0):.3f}",
            "block_tags": "|".join(getattr(opp, "block_tags", []) or []),
            "indicators_json": json.dumps(
                getattr(opp, "indicators", {}) or {},
                separators=(",", ":"),
                default=str,
            ),
            "entry_second": str(datetime.now(timezone.utc).second),
            "action": action,
            "expiry": opp.expiry,
            "interval": interval,
            "score": str(opp.score),
            "confidence": opp.confidence,
            "confluence_n": str(len(opp.confluence or [])),
            "trend": opp.trend,
            "live_price": f"{opp.live_price:.5f}" if opp.live_price else "",
            "change_pct": f"{opp.change_pct:.4f}",
            "reason": reason,
            "taken": "",
            "result": "",
            "notes": "",
            "setup_tags": _tags_from_reason(reason),
            "policy": policy,
            "adx": f"{float(getattr(opp, 'adx', 0) or 0):.1f}",
            "bars_30s": str(getattr(opp, "ot_bars_30s", "") or ""),
            "entry_tf": entry_tf,
            "curs_open": "",
            "curs_close": "",
            "move_pct": "",
            "balance_change": "",
        }
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow(row)

        self._last_key = key
        self._last_log_ts = now
        self.session_ids.append(sid)
        return sid

    def _load(self) -> list[dict[str, str]]:
        if not self.path.is_file():
            return []
        with self.path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _save_all(self, rows: list[dict[str, str]]) -> None:
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})

    def mark_auto(self, signal_id: str, note: str = "", notes: str = "") -> None:
        text = note or notes
        rows = self._load()
        for r in rows:
            if r.get("id") == signal_id:
                r["taken"] = "auto"
                if text:
                    r["notes"] = ((r.get("notes") or "") + " " + text).strip()
                break
        self._save_all(rows)

    def mark_result(
        self,
        signal_id: str,
        result: str,
        note: str = "",
        notes: str = "",
        *,
        curs_open: float | str | None = None,
        curs_close: float | str | None = None,
        balance_change: float | str | None = None,
        ticker: str | None = None,
    ) -> None:
        """Set win/loss/skip + optional OT settle fields."""
        result = result.lower().strip()
        if result not in {"win", "loss", "skip"}:
            return
        text = note or notes
        rows = self._load()
        for r in rows:
            if r.get("id") == signal_id:
                if result != "skip":
                    r["taken"] = r.get("taken") or "auto"
                else:
                    r["taken"] = "no"
                r["result"] = result
                if text:
                    r["notes"] = ((r.get("notes") or "") + " " + text).strip()
                if curs_open is not None and str(curs_open) != "":
                    r["curs_open"] = str(curs_open)
                if curs_close is not None and str(curs_close) != "":
                    r["curs_close"] = str(curs_close)
                if balance_change is not None and str(balance_change) != "":
                    r["balance_change"] = str(balance_change)
                try:
                    o = float(r.get("curs_open") or "")
                    c = float(r.get("curs_close") or "")
                    if o:
                        r["move_pct"] = f"{(c - o) / o * 100.0:.5f}"
                except (TypeError, ValueError):
                    pass
                if ticker:
                    r["ticker"] = r.get("ticker") or ticker
                break
        self._save_all(rows)

    def prompt_session_results(self) -> None:
        if not self.session_ids:
            console.print("[dim]Journal: no new UP/DOWN signals this session.[/]")
            return

        rows = self._load()
        pending = [
            r
            for r in rows
            if r.get("id") in self.session_ids and not (r.get("result") or "").strip()
        ]
        if not pending:
            console.print("[dim]Journal: all signals this session already marked.[/]")
            self.print_summary()
            return

        console.print(
            Panel(
                f"[bold]Mark trade results[/] ({len(pending)} signals this session)\n\n"
                f"For each signal you tapped on mobile:\n"
                f"  [green]w[/]=win  [red]l[/]=loss  [yellow]s[/]=skipped / not taken  "
                f"[dim]Enter=skip for now[/]\n\n"
                f"Log file: [cyan]{self.path.name}[/]",
                border_style="cyan",
                title="Trade journal",
            )
        )

        by_id = {r["id"]: r for r in rows}
        for r in pending:
            console.print(
                f"\n[bold]#{r['id']}[/]  {r['ts_utc']} UTC  "
                f"[cyan]{r['ot_name']}[/]  "
                f"[bold]{r['action']}[/]  expiry={r['expiry']}  "
                f"score={r['score']}  px={r['live_price']}"
            )
            ans = input("  Result [w/l/s/Enter]: ").strip().lower()
            if ans in {"w", "win", "y", "yes"}:
                by_id[r["id"]]["taken"] = "yes"
                by_id[r["id"]]["result"] = "win"
            elif ans in {"l", "loss", "n", "no"}:
                by_id[r["id"]]["taken"] = "yes"
                by_id[r["id"]]["result"] = "loss"
            elif ans in {"s", "skip", "x"}:
                by_id[r["id"]]["taken"] = "no"
                by_id[r["id"]]["result"] = "skip"

        self._save_all(list(by_id.values()))
        console.print(f"[green]Saved → {self.path}[/]")
        self.print_summary()

    def print_summary(self) -> None:
        rows = self._load()
        taken = [r for r in rows if r.get("result") in {"win", "loss"}]
        if not taken:
            console.print("[dim]Journal: no win/loss rows yet.[/]")
            return
        wins = sum(1 for r in taken if r["result"] == "win")
        losses = sum(1 for r in taken if r["result"] == "loss")
        n = wins + losses
        wr = 100.0 * wins / n if n else 0.0
        up = [r for r in taken if r.get("action") == "UP"]
        down = [r for r in taken if r.get("action") == "DOWN"]
        up_w = sum(1 for r in up if r["result"] == "win")
        down_w = sum(1 for r in down if r["result"] == "win")

        table = Table(title="FT journal summary (taken trades)", box=None)
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Trades", str(n))
        table.add_row("Wins / Losses", f"{wins} / {losses}")
        table.add_row("Win rate", f"{wr:.1f}%")
        table.add_row(
            "UP",
            f"{up_w}/{len(up)} ({100*up_w/len(up):.0f}%)" if up else "—",
        )
        table.add_row(
            "DOWN",
            f"{down_w}/{len(down)} ({100*down_w/len(down):.0f}%)" if down else "—",
        )
        console.print(table)
        try:
            from ft_goals import GOALS, compare_session

            cmp = compare_session(wins, losses)
            console.print(
                f"[cyan]vs goals:[/] {cmp['verdict']} · "
                f"target {GOALS.target_wr:.0f}% (Δ {cmp['vs_target']:+.1f}) · "
                f"baseline OT {GOALS.baseline_ot_wr:.0f}% · "
                f"stretch {GOALS.stretch_wr:.0f}%"
            )
        except Exception:  # noqa: BLE001
            pass
        try:
            from ft_insights import print_report

            console.print("[dim]—— last-20 insight slice ——[/]")
            print_report(limit=20)
        except Exception:  # noqa: BLE001
            pass
        console.print(
            f"[dim]Need ~54%+ at 85% payout to break even · "
            f"full log: {self.path.name} · "
            f"run: .venv/bin/python ft_insights.py[/]"
        )


JOURNAL = SignalJournal()
