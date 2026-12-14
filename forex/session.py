# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""DEMO opt-in for Forex — same gates as the 1m bot, isolated files."""

from __future__ import annotations

from dataclasses import dataclass, field

from rich.console import Console
from rich.panel import Panel

from forex.config import JOURNAL_PATH, MAX_DEMO_STAKE, TOKEN_PATH
from forex.ot_token import is_token_expired, load_token, save_token

console = Console()

MAX_SESSION_TRADES = 200
DEFAULT_STAKE = 1.0
DEFAULT_MAX_TRADES = 30


@dataclass
class DemoPrefs:
    enabled: bool = False
    amount: float = DEFAULT_STAKE
    max_trades: int = DEFAULT_MAX_TRADES
    group: str = "demo"
    demo_account_id: int | None = None
    real_ids_blocked: list[int] = field(default_factory=list)

    def place_allowed(self) -> tuple[bool, str]:
        if not self.enabled:
            return False, "DEMO auto-trade not enabled"
        if self.group != "demo":
            return False, "refused: group is not demo"
        if self.demo_account_id is None:
            return False, "no DEMO account_id discovered"
        if self.demo_account_id in self.real_ids_blocked:
            return False, "refused: account_id is REAL"
        if self.amount <= 0 or self.amount > MAX_DEMO_STAKE:
            return False, f"stake must be 0–{MAX_DEMO_STAKE}"
        return True, "ok"


def is_demo_confirm(text: str) -> bool:
    """Must be exactly DEMO — 'demo' / 'yes' do not count."""
    return text.strip() == "DEMO"


def clamp_stake(amount: float) -> float:
    return max(0.1, min(MAX_DEMO_STAKE, float(amount)))


def clamp_max_trades(n: int) -> int:
    return max(1, min(MAX_SESSION_TRADES, int(n)))


def ask_yes_no(prompt: str, default: bool = False) -> bool:
    suffix = " [Y/n] " if default else " [y/N] "
    raw = input(prompt + suffix).strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes"}


def ensure_token(*, interactive: bool = True) -> str | None:
    tok = load_token()
    if tok and not is_token_expired(tok):
        return tok
    if tok and is_token_expired(tok):
        console.print("[red]Forex access_token expired.[/]")
    else:
        console.print(f"[yellow]No Forex token at {TOKEN_PATH}[/]")
    if not interactive:
        return None
    console.print(
        Panel(
            "Paste the Olymp Trade [bold]access_token[/] cookie.\n"
            "Saved only to [cyan]forex/.ot_access_token[/] — not the 1m FT file.",
            title="Forex token",
            border_style="yellow",
        )
    )
    pasted = input("access_token: ").strip()
    if len(pasted) < 20:
        console.print("[red]Token too short — aborted.[/]")
        return None
    save_token(pasted)
    console.print(f"[green]Saved {TOKEN_PATH}[/]")
    return pasted


def ask_demo_prefs(*, interactive: bool = True) -> DemoPrefs:
    """Prompt like the 1m FT bot: yes/no, type DEMO, stake, max trades."""
    if not interactive:
        return DemoPrefs(enabled=False)
    console.print(
        Panel(
            "[bold]DEMO auto-trade[/] (optional)\n\n"
            "Paper hunt always runs. Live ticks stay on (like 1m FT) until Ctrl+C.\n"
            "When a Forex setup qualifies, paper SL/TP on the live price.\n"
            "[green]DEMO[/] account only — [bold red]real never used[/].\n\n"
            "[bold red]Real account is never used[/] — group is hardcoded to [cyan]demo[/].\n"
            "Stake cap is the bankroll. Each trade risks 5–10% of it, sized from the stop. "
            "You must type DEMO to enable placing.\n\n"
            f"[dim]Logs → {JOURNAL_PATH.name} · fx_auto_trade.jsonl[/]",
            title="Forex DEMO session",
            border_style="yellow",
        )
    )
    if not ask_yes_no("Enable DEMO auto-trade?", default=False):
        console.print("[dim]Paper / hunt only — no orders.[/]")
        return DemoPrefs(enabled=False)
    conf = input("Type DEMO to confirm (real account will NEVER be used): ").strip()
    if not is_demo_confirm(conf):
        console.print("[yellow]Auto-trade not enabled (confirmation was not DEMO).[/]")
        return DemoPrefs(enabled=False)
    raw_amt = input(f"Max stake cap (default {DEFAULT_STAKE:g}): ").strip() or str(DEFAULT_STAKE)
    raw_max = (
        input(f"Max auto trades this session (default {DEFAULT_MAX_TRADES}): ").strip()
        or str(DEFAULT_MAX_TRADES)
    )
    try:
        amount = float(raw_amt)
    except ValueError:
        amount = DEFAULT_STAKE
    try:
        max_trades = int(raw_max)
    except ValueError:
        max_trades = DEFAULT_MAX_TRADES
    requested = amount
    amount = clamp_stake(amount)
    if abs(requested - amount) > 1e-9:
        console.print(
            f"[yellow]Cap clamped[/] requested=${requested:g} → "
            f"${amount:g} (DEMO cap ${MAX_DEMO_STAKE:g})"
        )
    else:
        console.print(
            f"[dim]Stake cap ${amount:g} is the bankroll — each trade risks "
            f"5–10% of it, sized from the stop[/]"
        )
    return DemoPrefs(
        enabled=True,
        amount=amount,
        max_trades=clamp_max_trades(max_trades),
        group="demo",
    )
