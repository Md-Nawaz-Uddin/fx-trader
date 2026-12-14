# AI-Generated Code - 2026-08-08 - GPT-5.4
"""
Adaptive Fixed Time session policy from multi-test lessons.

• Setup-specific rules decide entries; score is display-only
• Hard vetoes stay in ft_eval (Stoch against, |chg|, chase…)
• After 3 losses: circuit-breaker pause (15m), then same validated rules
• Per-ticker place gap (~8m) — stop CHFJPY triple-stacks
• HARDENED auto-reverts after ~1h with no new tap (avoid 3h starvation)
• Sideways / idle: opportunity hunter
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

# Checks that can flip on the very next candle — worth waiting a bit longer for.
# Everything else (EMA stack, ADX band, HTF, S/R structure) describes the pair's
# regime and will not change inside a minute, so camping on it is dead time.
TRIGGER_CHECKS: frozenset[str] = frozenset(
    {
        "up_rejection",
        "rejection_or_stoch_turn",
        "stoch_turn",
        "matching_candle",
        "signed_move",
        "signed_move_band",
        "directional_rsi",
        "directional_macd",
        "not_edge_chase",
        "macd_acceleration",
        "rsi50_confirm",
        "keltner_break",
        "pullback_tight",
        "not_near_swing_high",
        "controlled_retrace_ema20",
        "lower_wick_rejection",
        "micro_high_reclaim",
        "rsi_neutral_recovery",
        "macd_slope_turn",
        "pullback_end_pattern",
        "previous_body_reclaim",
        "momentum_recovery",
        "rsi14_52_68",
        "rsi14_52_60",
        "rsi14_52_58",
        "rsi4_le_65",
        "ema_atr_le_0.7",
        "stoch_gap_ge_5",
        "adx_lt_50",
        "signed_lift_ge_0.004",
        "rsi4_not_hot",
        "stoch_turning_up",
        "lower_wick_rejection",
        "rsi4_not_hot_down",
        "rsi4_le_55_down",
        "rsi4_20_55_down",
        "rsi14_36_50_down",
        "rsi14_32_50_down",
        "rsi14_36_48_down",
        "stoch_gap_le_0_down",
        "ema_atr_le_1.2_down",
        "stoch_gap_le_m2_down",
        "rsi14_not_dead",
        "rsi5_exit_extreme",
        "rsi14_cross_50",
        "matching_candle",
    }
)


def is_trigger_check(name: str) -> bool:
    return str(name).strip() in TRIGGER_CHECKS


@dataclass(frozen=True)
class MissBreakdown:
    """Split missing checks into regime (slow) vs trigger (next-candle)."""

    structural: int
    trigger: int
    total: int
    tags: tuple[str, ...]


def miss_breakdown(missing: Sequence[str] | None) -> MissBreakdown:
    tags = tuple(str(m).strip() for m in (missing or []) if str(m).strip())
    trigger = sum(1 for m in tags if is_trigger_check(m))
    structural = len(tags) - trigger
    return MissBreakdown(
        structural=structural,
        trigger=trigger,
        total=len(tags),
        tags=tags,
    )


def is_wrong_regime(
    missing: Sequence[str] | None,
    *,
    min_structural: int = 2,
) -> bool:
    """Two+ structural misses ⇒ camping here cannot produce a tap soon."""
    return miss_breakdown(missing).structural >= min_structural


def is_near_ready(
    missing: Sequence[str] | None,
    *,
    max_structural: int = 0,
    max_trigger: int = 2,
) -> bool:
    """Right regime and only a few next-candle triggers still open."""
    mb = miss_breakdown(missing)
    return mb.structural <= max_structural and mb.trigger <= max_trigger


def proximity_key(
    missing: Sequence[str] | None,
    *,
    quality: float = 0.0,
    adx: float = 0.0,
    rotate_penalty: float = 0.0,
) -> tuple:
    """
    Ascending sort key: closer to an actual live tap ranks first.

    Order: wrong-regime flag → structural misses → trigger misses →
    memory penalty → higher quality/ADX.
    """
    mb = miss_breakdown(missing)
    wrong = 1 if mb.structural >= 2 else 0
    return (
        wrong,
        mb.structural,
        mb.trigger,
        float(rotate_penalty),
        -float(quality or 0.0),
        -float(adx or 0.0),
    )


def prefer_right_regime(
    items: Sequence,
    missing_of,
) -> list:
    """If any right-regime candidates exist, drop hard wrong-regime hops."""
    rows = list(items)
    if not rows:
        return rows
    alive = [x for x in rows if not is_wrong_regime(missing_of(x))]
    return alive if alive else rows


@dataclass
class Thresholds:
    min_adx: float
    min_abs_chg: float
    max_abs_chg: float
    require_stoch: bool
    max_same_dir: int
    min_gap_s: float
    label: str
    min_score: int = 55

    @property
    def require_macd(self) -> bool:
        return self.require_stoch


@dataclass
class SessionPolicy:
    """Process-wide adaptive state for auto demo runs."""

    loss_streak: int = 0
    hardened: bool = False
    hardened_since: float = 0.0  # when HARDENED engaged
    # If no place while HARDENED for this long → back to soft (session lesson)
    hardened_idle_revert_s: float = 3600.0  # 1 hour
    wins: int = 0
    losses: int = 0
    same_dir_action: str | None = None
    same_dir_count: int = 0
    same_dir_reset_s: float = 420.0
    same_dir_ts: float = 0.0
    same_dir_2_score_bump: int = 6
    same_dir_3_score_bump: int = 12
    same_dir_score_override: int = 88
    sideways_since: float | None = None
    last_qualify_ts: float = field(default_factory=time.time)
    last_place_ts: float = 0.0
    warmup_done_ts: float | None = None
    sideways_hold_s: float = 90.0
    # Market scan now selects near-ready setups; if its missing trigger does
    # not arrive quickly, return to all 28 FX pairs instead of tunnel vision.
    idle_rescan_s: float = 60.0
    # A flat cut setups that completed just after the budget. The idle budget
    # still flexes with how close the pair actually is, inside a hard ceiling.
    near_miss_extra_s: float = 60.0
    max_idle_rescan_s: float = 150.0
    # UP-only DEMO starved at ~2 taps/hr while hopping every 90–180s on wrong
    # regime; scan the book faster without returning to the 45s thrash.
    dead_rescan_s: float = 60.0
    progress_grace_s: float = 40.0
    # Repeated fruitless rotations mean the shortlist, not the pair, is the
    # problem — sit longer each hop instead of spinning through the book.
    rescan_streak: int = 0
    rescan_streak_bonus_s: float = 10.0
    max_rescan_streak_bonus: int = 2
    lane_best_quality: dict[str, float] = field(default_factory=dict)
    lane_progress_ts: dict[str, float] = field(default_factory=dict)
    # Dual-focus: each lane keeps its own idle / sideways clock so peer
    # activity cannot rotate a near-ready pair away.
    lane_idle_ts: dict[str, float] = field(default_factory=dict)
    lane_sideways_since: dict[str, float | None] = field(default_factory=dict)
    rotate_grace_s: float = 90.0
    recent_tickers: list[str] = field(default_factory=list)
    place_times: list[float] = field(default_factory=list)
    # ticker → last place unix (anti stack on same pair)
    ticker_place_ts: dict[str, float] = field(default_factory=dict)
    ticker_gap_s: float = 480.0  # 8m between taps on same ticker
    loss_score_bump: int = 0
    pause_until: float = 0.0
    circuit_pause_s: float = 900.0  # 15 min after 3-loss (was 5m — bled through)
    last_policy_note: str | None = None
    # HARDENED: DOWN only with elite ADX+score (Aug4 evening DOWN 14% WR)
    block_down_when_hardened: bool = True
    hardened_down_min_adx: float = 55.0
    hardened_down_min_score: int = 95
    # Session sim injects a virtual clock; live DEMO keeps wall time.
    clock: Callable[[], float] = field(default=time.time, repr=False)

    def now(self) -> float:
        return float(self.clock())

    def pop_policy_note(self) -> str | None:
        n = self.last_policy_note
        self.last_policy_note = None
        return n

    def maybe_revert_hardened(self) -> str | None:
        """Leave HARDENED if idle too long — win is not required to unlock."""
        if not self.hardened:
            return None
        now = self.now()
        # Idle clock: time since last place (the 2-loss tap), else when harden engaged
        anchor = self.last_place_ts if self.last_place_ts > 0 else self.hardened_since
        if anchor <= 0:
            return None
        idle = now - anchor
        if idle < self.hardened_idle_revert_s:
            return None
        self.hardened = False
        self.hardened_since = 0.0
        self.loss_streak = 0
        self.loss_score_bump = max(0, self.loss_score_bump - 6)
        mins = int(idle / 60)
        note = (
            f"HARDENED idle {mins}m ≥{int(self.hardened_idle_revert_s / 60)}m "
            f"with no tap → back to soft PHASE_A (anti-starvation)"
        )
        self.last_policy_note = note
        return note

    def thresholds(self) -> Thresholds:
        from ft_balance import get_profile

        # Check idle unlock before computing gates
        self.maybe_revert_hardened()

        p = get_profile()
        min_score = self.effective_min_score()
        return Thresholds(
            min_adx=p.min_adx,
            min_abs_chg=p.min_abs_chg,
            max_abs_chg=p.max_abs_chg,
            require_stoch=p.require_stoch_cross,
            max_same_dir=p.max_same_dir,
            min_gap_s=p.min_gap_s,
            label=f"FT-{p.name}-soft",
            min_score=min_score,
        )

    def taps_last_hour(self) -> int:
        now = self.now()
        self.place_times = [t for t in self.place_times if now - t <= 3600.0]
        return len(self.place_times)

    def effective_min_score(self) -> int:
        """Legacy display threshold; setup lanes no longer gate on this score."""
        from ft_balance import get_profile

        p = get_profile()
        base = int(p.min_score)
        n = self.taps_last_hour()
        if n < p.pace_low_taps:
            deficit = p.pace_low_taps - n
            relax = min(p.pace_relax, deficit * 2)
            return max(p.pace_floor, base - relax)
        if n > p.pace_high_taps:
            surplus = n - p.pace_high_taps
            tighten = min(p.pace_tighten, surplus * 2)
            return min(100, base + tighten)
        return min(100, base)

    def pace_note(self) -> str:
        from ft_balance import get_profile

        self.maybe_revert_hardened()
        p = get_profile()
        n = self.taps_last_hour()
        need = self.effective_min_score()
        bump = f" · loss-bump+{self.loss_score_bump}" if self.loss_score_bump else ""
        pause = ""
        left = self.pause_seconds_left()
        if left > 0:
            pause = f" · PAUSED {left}s"
        hard = ""
        if self.hardened:
            anchor = self.last_place_ts if self.last_place_ts > 0 else self.hardened_since
            left_h = max(0, int(self.hardened_idle_revert_s - (self.now() - anchor))) if anchor else 0
            hard = f" · HARDENED (soft-revert in {left_h}s)"
        return (
            f"pace {n}/hr taps · soft-score≥{need} "
            f"(base {p.min_score}, floor {p.pace_floor}){bump}{pause}{hard}"
        )

    def pause_seconds_left(self) -> int:
        left = int(self.pause_until - self.now())
        return max(0, left)

    def place_blocked(self) -> str | None:
        """Hard stop on auto-place during circuit-breaker pause."""
        left = self.pause_seconds_left()
        if left > 0:
            return (
                f"Circuit-breaker: {self.loss_streak} losses in a row — "
                f"no new DEMO taps for {left}s (cool-off)"
            )
        return None

    def direction_blocked(
        self,
        action: str,
        *,
        adx: float | None = None,
        score: int | float | None = None,
    ) -> str | None:
        """In HARDENED, DOWN only if ADX≥55 and score≥95; else block."""
        if not self.block_down_when_hardened:
            return None
        self.maybe_revert_hardened()
        if not self.hardened or (action or "").upper() != "DOWN":
            return None
        try:
            adx_v = float(adx) if adx is not None else -1.0
        except (TypeError, ValueError):
            adx_v = -1.0
        try:
            sc = int(score) if score is not None else -1
        except (TypeError, ValueError):
            sc = -1
        if adx_v >= self.hardened_down_min_adx and sc >= self.hardened_down_min_score:
            return None
        return (
            f"HARDENED: DOWN needs ADX≥{self.hardened_down_min_adx:.0f} and "
            f"score≥{self.hardened_down_min_score} "
            f"(have ADX={adx_v:.0f} score={sc})"
        )

    def ticker_gap_blocked(self, ticker: str) -> str | None:
        """Stop same-pair stacks (CHFJPY 3 taps / 7m on Aug4 evening)."""
        t = (ticker or "").upper()
        if not t:
            return None
        prev = self.ticker_place_ts.get(t, 0.0)
        if prev <= 0:
            return None
        left = int(self.ticker_gap_s - (self.now() - prev))
        if left <= 0:
            return None
        return f"Same-pair gap: {t} tapped {int(self.ticker_gap_s - left)}s ago — wait {left}s"

    def on_trade_result(self, result: str) -> str | None:
        result = (result or "").lower().strip()
        note = None
        if result == "loss":
            self.losses += 1
            self.loss_streak += 1
            if self.loss_streak >= 3:
                self.pause_until = self.now() + self.circuit_pause_s
                note = (
                    f"3-loss circuit-breaker → pause {int(self.circuit_pause_s / 60)}m; "
                    "resume the same validated setup rules"
                )
        elif result == "win":
            self.wins += 1
            self.loss_streak = 0
            self.loss_score_bump = 0
            self.hardened = False
            self.hardened_since = 0.0
        return note

    def register_place(self, action: str, ticker: str | None = None) -> None:
        action = action.upper()
        now = self.now()
        if (
            self.same_dir_action == action
            and (now - self.same_dir_ts) < self.same_dir_reset_s
        ):
            self.same_dir_count += 1
        else:
            self.same_dir_action = action
            self.same_dir_count = 1
        self.same_dir_ts = now
        self.last_place_ts = now
        self.last_qualify_ts = now
        self.sideways_since = None
        self.place_times.append(now)
        if ticker:
            self.ticker_place_ts[(ticker or "").upper()] = now
        self.taps_last_hour()

    def _same_dir_active(self, action: str) -> bool:
        action = action.upper()
        now = self.now()
        if self.same_dir_action != action:
            return False
        if (now - self.same_dir_ts) >= self.same_dir_reset_s:
            return False
        return True

    def same_dir_score_need(self, action: str, base_min: int) -> tuple[int, str | None]:
        """Compatibility shim: setup quality is never changed by tap history."""
        return int(base_min), None

    def same_dir_blocked(self, action: str, score: int | float | None = None) -> str | None:
        """Hard-stop runaway same-dir spam after soft cap (unless override score)."""
        th = self.thresholds()
        action = action.upper()
        if not self._same_dir_active(action):
            return None
        limit = int(th.max_same_dir)
        if self.same_dir_count < limit:
            return None
        try:
            sc = int(score) if score is not None else -1
        except (TypeError, ValueError):
            sc = -1
        left = int(self.same_dir_reset_s - (self.now() - self.same_dir_ts))
        return (
            f"Same-dir soft-cap: {action} x{self.same_dir_count} "
            f"(cap {limit}; override needs score≥{self.same_dir_score_override}) — "
            f"wait {left}s or opposite"
        )

    def mark_qualify(self, lane: str = "") -> None:
        now = self.now()
        self.last_qualify_ts = now
        self.sideways_since = None
        if lane:
            self.lane_idle_ts[lane] = now
            self.lane_sideways_since[lane] = None

    def mark_warmup_done(self, lane: str = "") -> None:
        now = self.now()
        if self.warmup_done_ts is None:
            self.warmup_done_ts = now
            self.last_qualify_ts = now
        if lane and lane not in self.lane_idle_ts:
            self.lane_idle_ts[lane] = now

    def note_progress(
        self, lane: str, quality: float | None, now: float | None = None
    ) -> bool:
        """Record a new best quality for a lane (setup is assembling)."""
        if quality is None:
            return False
        now = self.now() if now is None else now
        seen = lane in self.lane_best_quality
        best = self.lane_best_quality.get(lane, 0.0)
        if quality > best + 0.01:
            self.lane_best_quality[lane] = float(quality)
            # The first reading is a baseline, not progress — otherwise every
            # freshly attached lane would buy itself extra dwell for nothing.
            if seen:
                self.lane_progress_ts[lane] = now
                return True
        return False

    def idle_budget_s(
        self,
        missing: Sequence[str] | None = None,
        lane: str = "",
        now: float | None = None,
    ) -> tuple[float, str]:
        """How long this pair earns before the hunter moves on, and why."""
        now = self.now() if now is None else now
        budget = self.idle_rescan_s
        label = "base"
        dead = False
        if missing is not None:
            miss = [str(m) for m in missing if str(m).strip()]
            fast = [m for m in miss if is_trigger_check(m)]
            slow = [m for m in miss if not is_trigger_check(m)]
            if miss and not slow and len(fast) <= 2:
                budget = self.idle_rescan_s + self.near_miss_extra_s
                label = f"near-miss: waiting on {'+'.join(fast)}"
            elif len(slow) >= 2:
                dead = True
                budget = self.dead_rescan_s
                label = f"wrong regime: {len(slow)} structural misses"

        prog_ts = self.lane_progress_ts.get(lane, 0.0)
        # Rising quality inside the wrong regime is still the wrong regime.
        if not dead and prog_ts and (now - prog_ts) < self.progress_grace_s:
            budget += self.progress_grace_s
            label += " + improving"

        if self.rescan_streak > 0:
            bonus = (
                min(self.rescan_streak, self.max_rescan_streak_bonus)
                * self.rescan_streak_bonus_s
            )
            budget += bonus
            label += f" + {int(bonus)}s hop-{self.rescan_streak} patience"

        # Starvation guard: with 0 taps/hr the 60–80s hunt just thrash-rotates
        # (2026-08-10 evening: 75 rescans / 2.5h, 0 places). Sit longer.
        from ft_balance import get_profile

        pace = self.taps_last_hour()
        pace_low = int(get_profile().pace_low_taps)
        ceil = self.max_idle_rescan_s
        if pace <= 0:
            budget = max(budget, 180.0 if not dead else 120.0)
            ceil = max(ceil, 300.0)
            label += " + starve-hold"
        elif pace < pace_low:
            budget = max(budget, 120.0 if not dead else 90.0)
            ceil = max(ceil, 240.0)
            label += " + slow-pace"

        return min(budget, ceil), label

    def note_market(
        self,
        *,
        adx: float | None,
        abs_chg: float,
        qualifies: bool,
        candle_range_pct: float | None = None,
        warming_entry: bool = False,
        missing: Sequence[str] | None = None,
        quality: float | None = None,
        lane: str = "",
    ) -> str | None:
        """Returns rescan reason if pair looks dead/idle — opportunity hunter."""
        now = self.now()
        lane_key = lane or "default"
        # New seat clock starts NOW — never inherit a stale session last_qualify_ts
        # (that caused dual-focus instant rotate storms after the first hop).
        if lane_key not in self.lane_idle_ts:
            self.lane_idle_ts[lane_key] = now

        if qualifies:
            self.rescan_streak = 0
            self.mark_qualify(lane_key)
            return None

        self.note_progress(lane_key, quality, now)

        if self.last_place_ts and (now - self.last_place_ts) < self.rotate_grace_s:
            return None

        # Stay put while 30s entry bars are still building (don't kill timing warmup)
        if warming_entry:
            self.lane_idle_ts[lane_key] = now
            self.last_qualify_ts = now
            return None

        # During circuit-breaker pause: stay put. Rotating every 75s only
        # produces journal "signals" that cannot place and burns the cool-off.
        if self.pause_seconds_left() > 0:
            return None

        from ft_balance import get_profile

        p = get_profile()
        weak_adx = adx is not None and adx < p.min_adx
        weak_chg = abs_chg < 0.002
        tight_range = candle_range_pct is not None and candle_range_pct < 0.035
        weak = (weak_adx and weak_chg) or (tight_range and weak_chg)

        budget, budget_why = self.idle_budget_s(missing, lane_key, now)
        near_ready = budget_why.startswith("near-miss")

        sideways = self.lane_sideways_since.get(lane_key)
        if weak:
            if sideways is None:
                self.lane_sideways_since[lane_key] = now
            else:
                # A pair one live trigger away is not "dead", even if ADX and
                # |chg| read flat — let the setup finish before we abandon it.
                hold = max(self.sideways_hold_s, budget) if near_ready else self.sideways_hold_s
                if now - sideways >= hold:
                    held = int(now - sideways)
                    self.rescan_streak += 1
                    return (
                        f"opportunity hunt: sideways/low momentum ~{held}s "
                        f"(ADX={adx if adx is not None else '—'}, "
                        f"|chg|={abs_chg:.4f}%"
                        + (
                            f", range={candle_range_pct:.3f}%"
                            if candle_range_pct is not None
                            else ""
                        )
                        + ") — fresh OT shortlist"
                    )
        else:
            self.lane_sideways_since[lane_key] = None

        idle_anchor = self.lane_idle_ts.get(lane_key, self.last_qualify_ts)
        if self.warmup_done_ts and (now - idle_anchor) >= budget:
            idle = int(now - idle_anchor)
            self.rescan_streak += 1
            return (
                f"opportunity hunt: no qualify for {idle}s ≥ {int(budget)}s "
                f"[{budget_why}] — rank best OTC pair now ({self.pace_note()})"
            )
        return None

    def remember_ticker(self, ticker: str) -> None:
        if ticker and ticker not in self.recent_tickers:
            self.recent_tickers.append(ticker)
        self.recent_tickers = self.recent_tickers[-6:]

    def reset_for_new_pair(self, lane: str = "") -> None:
        """Reset pair-local hunter state. Dual-focus passes a lane key."""
        self.same_dir_action = None
        self.same_dir_count = 0
        self.same_dir_ts = 0.0
        now = self.now()
        # Avoid hop-70 thrash labels; keep a little patience, not a runaway.
        if self.rescan_streak > 6:
            self.rescan_streak = 2
        if lane:
            self.lane_sideways_since[lane] = None
            self.lane_idle_ts[lane] = now
            self.lane_best_quality.pop(lane, None)
            self.lane_progress_ts.pop(lane, None)
        else:
            self.sideways_since = None
            self.warmup_done_ts = None
            self.last_qualify_ts = now
            self.last_place_ts = 0.0
            self.lane_best_quality.clear()
            self.lane_progress_ts.clear()
            self.lane_idle_ts.clear()
            self.lane_sideways_since.clear()
        # keep loss_streak / hardened / pause / place_times across pairs


POLICY = SessionPolicy()


class PairRescan(Exception):
    """Raised from tick callback to leave WS sync and rotate pair."""

    request_halt = True

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
