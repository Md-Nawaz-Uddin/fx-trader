# Forex (isolated from 1m Fixed Time)

Education / DEMO paper only. Not financial advice.

This folder has **its own** token, cache, journals, and runner. Do not point
it at the 1m FT `.ot_access_token`.

```
forex/.ot_access_token     # paste OT token here (chmod 600)
forex/.ot_fx_cache/        # spot Forex 1m bars (EURUSD, not EURUSD_OTC)
forex/data/                # lab reports, taps, score history
```

Copy the token once:

```bash
cp ~/ps-docs/.ot_access_token ~/ps-docs/forex/.ot_access_token
chmod 600 ~/ps-docs/forex/.ot_access_token
```

## Why not 1m Fixed Time

No stop, 60s expiry, ~50% WR loses at 85% payout. Forex holds until **SL or TP**.
A 40% win rate at 2R is still positive.

## Not a fixed 15m clock

The hunter scores **5m, 15m, and 1h**. Whichever TF actually prints a setup
is the entry TF. SL/TP are built from **that TF's ATR + swing**, then
managed on the 1m tape: a breakeven floor at 1R, then a **2.5×ATR trail**
(`EXIT_MODE = be_then_atr`). Breakeven alone scratches winners on normal
pullbacks; the trail is what pays for the losers.

## Costs are the whole game

OT charges a per-pair commission (published on `e:1051`) that ranges from
**1.1 bps on major FX to 170 bps on some stocks**. On a 5m ATR stop that can
be *more than 1R per trade*, so a backtest that ignores it is fiction.

```bash
python -m forex.costs    # pull real per-pair commission → forex/data/fx_costs.json
python -m forex.sweep    # compare exit modes / TFs / cost gates in minutes
```

Every simulated trade is charged its real cost, and any setup whose stop is
too tight to absorb that cost is **skipped** (`MAX_COST_R`). On the cached
book this gate is the difference between **−0.51R and +0.28R** expectancy.

## Setups (professional book)

| id | Idea |
|---|---|
| `ema_pullback` | EMA20/50 trend, pullback to EMA20, ADX band |
| `donchian_break` | 20-bar break only in a trend (ADX) |
| `macd_trend` | MACD hist flip with EMA stack |
| `engulfing` | Engulfing with the stack |
| `rsi_reclaim` | RSI 30↑/70↓ (lab-only; −EV on this tape) |

### OT Market ports (lab-gated)

Recreations of Olymp Trade Forex Market strategies from public docs /
third-party recipes. Exact paid periods are not published; defaults live in
`config.py` (`OT_*`). Live hunt only takes rows that clear `HUNT_MIN_EV_R`
after a lab walk — same gate as the classic book.

| id | OT match | Idea |
|---|---|---|
| `duet` | Duet +1 / Trio | RSI + CCI + Williams %R extreme reclaim (≥2 of 3) |
| `two_d` | 2D | Close through SMA50/100/200 stack |
| `ichimoku_lines` | Japanese Pearl/Classic | Tenkan/Kijun cross + cloud side |
| `macd_power` | Safari-like | MACD vs zero + Williams %R |
| `trend_hunter` | OT-inspired | EMA stack + MACD flip + strict ADX |
| `u_turn` | OT-inspired | RSI 30/70 reclaim in weak ADX |

After `python -m forex.test` (or `--paper` lab), check `ot_ports_ranked` in
`forex/data/fx_lab_report.json`. Promote survivors into `HUNT_SETUP_IDS`.

**Live after 2026-09-19 lab (65 OT assets):** only `engulfing@5min`
(EV +0.054, n=242) clears `HUNT_MIN_EV_R` / `HUNT_MIN_COMBO_N`.
`macd_power` / `donchian_break` stay in `HUNT_SETUP_IDS` for auto-recover but
are gated out while near-flat/−EV. `trend_hunter`, `duet`, `two_d`,
`ichimoku_lines`, and `u_turn` stay lab-only.

## Search / hunt

The live book is the full OT CFD catalog in [`forex/universe.py`](forex/universe.py)
(FX, metals, crypto incl. Bitcoin wire id, indices, composites like `ASIA_X`,
stocks, ETFs). SCAN wakes **4 pairs per cycle** (seats + `PRIORITY_WAKE`) and
SELECT + e:1 ticks only for Live OT (5s/1m candles stay on the hunt tape).

After adding assets, refresh history once:

```bash
python -m forex.test --force-fetch
```

Same job as the 1m FT scanner:

1. **Rank** the CFD book by proximity (miss tags → quality → ADX)
2. **WATCH** the #1 pair — live feed + dashboard, **no trade yet**
3. Re-score every ~2s; if it fully qualifies → place (FOCUS)
4. If the watch budget expires or the regime goes wrong → **rotate**,
   re-rank, and park on the next best seat

Full book every ~30s. Live only takes lab +EV combos @5m when the stop
is wide enough to absorb commission.

Professional framing (Turtle / pullback literature): at ~2R, **30–40% WR is
normal**; expectancy matters more than hit rate.

### How a trade is decided (2026-10-20 rebuild)

Why nothing placed before this date, in order of impact:

1. **Live scored the *forming* 5m bar; the lab scored *closed* bars.** An
   engulfing body big enough at 10:03 can shrink back by 10:05, so WATCH
   showed `miss=engulf_body` flickering, the rare intrabar "qualify" was not
   the thing the lab had measured, and the `seen` key then blocked a retry
   on the real close.
2. **One setup survived the gate** (`engulfing@5min`, lab of 2026-09-18) and
   the gate aggregated all asset classes, hiding that the same setups are
   +EV on stocks/metals and bleeding on FX.
3. **Place required an e:1 tick** while OT streams ticks for only ~2 SELECTed
   pairs; candidates deferred (`place_defer … age=never`) until stale.

What runs now (`setups.score_setup` → `scan.hunt_snapshot` → `live._maybe_open`):

| stage | rule | where |
|---|---|---|
| signal | read from the **last closed** 5m bar; valid for `SIGNAL_ENTRY_WINDOW_S` (150s) after the close — the lab's "enter on the next 1m bar" | `setups._bar_timing` |
| arming | forming bar that already qualifies reports `missing=("bar_close",)` → WATCH shows **ARMED … closes in Ns** and holds the seat | `setups.score_setup`, `rank.TRIGGER_CHECKS` |
| lab gate | `setup@tf × asset_class` must be EV ≥ 0.05R with n ≥ 20 (class row) or n ≥ 15 (all-class row). **An empty +EV list closes the book** — it no longer falls back to "trade everything" | `memory.preferred_combos`, `combo_is_live_allowed` |
| price | e:1 tick ≤3s, else wake the pair, else a 5s-candle close ≤10s (tracks tick within ~0.2 bps) | `live._maybe_open` |
| geometry | ATR stop widened to swing, clamped per confidence profile (LOW 1.0×/1.5R … HIGH 1.5×/2.5R); skip if commission > 0.25R of the stop | `risk.plan_trade`, `stop_profile` |
| sizing | leverage stepped **down** until the $ stop ≤ 15% of stake, and **up** until it clears OT's $0.25 minimum — otherwise OT widens the real stop (first live fill: $5×10 made a 2.5×ATR stop worth $0.12 → OT used $0.25 = 2× the plan, RR 2.5→1.2) | `costs.multiplicator_for_risk` |
| lifecycle | BE at +1R, then 2.5×ATR chandelier trail (modify ≥0.25R steps, ≥20s apart); stagnation exit at 90m if MFE < 0.25R; lab time stop (4h × profile scale); ticker 45m / setup-streak 2h cooldowns; 8/day, −3R/day halt | `live._maybe_trail_ot`, `_maybe_stagnation_exit`, `_maybe_time_stop` |
| tape | closed 1m bars built from live ticks/candles are written back to the cache every 10 min so the lab sample grows while the bot runs (OT only serves ~10h per history request) | `cache.persist_closed_bars` |

Exit sweep on the fresh tape (5m, stock+metal where we trade, n=389):
no-manage +0.185R · BE@1R +0.223 · chandelier +0.225 · **BE@1R→2.5×ATR
+0.227** · BE@0.75R→2.5×ATR +0.233 (within noise; default kept). The exit
rule moves EV by ~0.04R; *which class you trade* moves it by ~0.4R — that is
why the gate is per class.

Expected numbers, net of commission, from `python -m forex.test` (see the
**LIVE GATE** table it prints): stock combos ~50–58% WR at RR 1.5–2.5
(Wilson90 lower ≈42–45%), EV ≈ +0.2–0.3R; metal breakouts ~50% WR,
EV ≈ +0.3R; FX **−0.19R over 1769 taps** → FX is intentionally not traded
until a lab run shows a +EV class row. The tape is still thin (~40h per
pair); treat these as direction, not promises, and re-run the lab daily.

`python` in this repo uses `~/ps-docs/.venv`. From **either** `~/ps-docs` or
`~/ps-docs/forex` (venv activated or not):

```bash
python -m forex.test_fx          # unit checks
python -m forex.test             # lab on cached *spot Forex* bars → WR / EV
python -m forex.test --force-fetch   # fetch OT Forex (not OTC), then lab
python -m forex.runner           # token + DEMO opt-in + hunt
python -m forex.runner --no-prompt   # hunt only, skip questions
```

If `python` is still missing: `~/ps-docs/.venv/bin/python -m forex.test`

### Why the book sat in SCAN all morning (2026-10-20 fix)

Two causes, both visible in the journal (`watch_seat` → `watch_end "book
empty"` 30 s later, then only `tape_persist` for hours):

1. **Closed markets took the seats.** At 11:00 UTC the six WATCH seats were
   MSFT/AAPL/V/TSLA/IBM — US stocks whose last bar was 15 h old. They
   out-ranked XAUUSD/XAGUSD, then failed the fresh-price check, so the
   book read "empty". `rank_universe` now drops any pair whose 1m tape is
   older than `HUNT_TAPE_MAX_AGE_S` (15 min) on a live tape; the Book scan
   line shows `closed=N`.
2. **FX was gated out all day.** Per-class, every FX setup is −EV
   (−0.19R, n=1367). But by UTC session the picture splits: London 07–12
   is −0.46R (n=440) while the 12–16 overlap has engulfing +0.11R (n=141)
   and ema_pullback +0.07R (n=99), and NY 16–21 has donchian +0.22R
   (n=21). The gate is now `setup@tf × class × session`: a session row
   with n ≥ `HUNT_MIN_SESSION_N` (20) and EV ≥ 0.05R admits that combo
   **for that session only**; a passing class row stays open all day.
   `python -m forex.test` prints the gate with a `session` column; the
   Book scan line shows the current session.

So in London hours the live book is metals (+ European stocks) only — that
is the data, not a bug. FX opens at 12:00 UTC, US stocks at 13:30.

The startup number is the **bankroll**, not the stake. Each trade risks
5–10% of it (position = dollars at risk ÷ stop distance). A stronger lab
result uses 10%, a pattern sitting on the +0.05R gate uses 5%. The margin Olymp Trade posts
is whatever that stop needs, and it never exceeds the bankroll. A 5m
stop under 15 basis points is not taken: published work puts a stop at
1.5–2× ATR, outside noise, and on our own admitted trades stops under
8bp lost −0.10R. The hunt does not pause after a loss. A later closed bar
that qualifies the same setup the other way flattens the open trade, and
that exit is not a stop-out. After a target, that ticker and direction
wait until the next 5-minute bar closes. A restart keeps a disk-locked
trade until Olymp Trade echoes it, and a target already sent is recorded
as that exit. A new entry is skipped for 15 minutes either side of a
high-impact release in one of the pair's currencies, and an open trade
that has not reached breakeven is flattened into that release. A session
with its own full sample that does not clear +0.05R is not carried by the
all-day row, a 90-minute scratch stays a scratch rather than a stop-out,
and a day that reaches −3R stops opening until UTC midnight.

### Stops are verified, retried and enforced locally (2026-10-20 fix)

XAUUSD #367489300 ran 27 min with **no SL on OT** although FOCUS printed
"+SL/TP": the place payload carries `stop_loss: null`, the SL/TP is attached
afterwards with e:1034, and on the hunting socket the e:1038 *open echo*
(`stop_loss: null`) was being counted as "stops set". Now:

- **Verified** — a stop counts only when OT echoes a position row with a
  `stop_loss` **object**. The hunting-socket modify gets 4 s; if nothing comes
  back the same modify is re-sent on the trader's dedicated socket (the path
  `smoke_e2e` uses) and verified again. The fill message says
  `+SL/TP verified` or `SL/TP NOT confirmed on OT`.
- **Retried** — while unconfirmed, FOCUS re-sends e:1034 every 15 s (max 12)
  and the card shows a red `OT stops: NOT ON OT — retry n/12`.
- **Enforced locally** — on every tick (and every e:1030 mark), price through
  the plan's SL or TP closes the trade with e:1033 (`local_sl` / `local_tp`
  journal rows), whether or not OT has the stop. OT's stop is the backstop for
  a dropped socket; the plan's levels are what actually exit the trade.
- **6% of margin, or OT refuses it.** Amount-type SL and TP each have to be
  at least 6% of the stake (probed: 5% refused, 6% accepted, at ×5 and ×25).
  A $50 ×5 silver stop of $1.64 is only 3.3%, so every modify came back
  `incorrect_stop_condition` and the card stayed on "NOT ON OT". The sizer
  now raises leverage and lowers the margin together ($50 ×5 → about $25 ×10)
  so the same dollar risk and the same price stop clear 6%. Anything still
  under the floor (a breakeven trail is a few cents) is raised to 6% before
  it is sent, instead of being retried 12 times.

### What the lab uses (and what it stores)

`python -m forex.test` walks **Olymp Trade Forex/CFD** 1m candles
(`forex/.ot_fx_cache`): currencies, stocks (AAPL, TSLA, …), gold/silver,
ETH/LTC, WTI, Hang Seng, SPY. It does **not** use Fixed Time OTC.

Scores are kept so the next hunt can prefer +EV combos:

| file | what |
|---|---|
| `forex/data/fx_lab_report.json` | latest WR / EV by setup, TF, combo |
| `forex/data/fx_lab_taps.json` | every simulated trade (pair, side, result, R) |
| `forex/data/fx_lab_history.jsonl` | one summary line per lab run (improvement log) |

`.venv/bin/python -m forex` is the same as the runner.

### DEMO opt-in (same as 1m FT)

The runner asks, default **No**:

1. Enable DEMO auto-trade? `[y/N]`
2. Type `DEMO` (exact — `demo` does not count)
3. Demo stake (default 1, cap $5)
4. Max auto trades this session (default 30, cap 200)

It then opens a WebSocket with **the Forex token**, reads `e:55` balances, keeps
the `group=demo` `account_id`, and **blocks every `group=real` id**. Real is
never used. `forex.test` does **not** ask — lab stays non-blocking.

Live OT Forex place is wired from a 2026-09-14 capture:

| event | job |
|---|---|
| `e:1032` | place (amount, multiplicator, dir, pair, SL/TP) |
| `e:1034` | modify SL/TP on an open id (trail→BE after 1R) |
| `e:1033` | close by id |
| `e:1030` | floating PnL ticks |

**Live modes**
- **SCAN** — full OT Forex CFD book (FX, metals, crypto, stocks, …); places only on fresh WS prices; `pair_unavailable` → 6h blacklist and rotate
- **FOCUS** — exactly one open trade; `placing` lock blocks a second order; hunt paused; live px / PnL / R; OT closes (SL/TP/manual)
- **FOCUS trailing** — the stop is recomputed from the monitored high/low every tick but only pushed to OT (`e:1034`) when it improves by ≥`MODIFY_MIN_R_STEP` (0.25R) and the last modify is ≥`MODIFY_MIN_INTERVAL_S` (20s) old, so levels move on real structure instead of every wiggle

SL/TP on the wire are **dollar amounts** (`type=amount`). `group` is always `demo`.

```bash
python -m forex.runner          # y → DEMO → live hunt + OT place
python -m forex.capture_place   # re-capture if OT changes the protocol
```

## Scan prices & data freshness (2026-10-20 fix)

OT streams `e:1` ticks for only ~2 SELECTed pairs per socket, so the book
can never be tick-live — the old scan showed `live=2/76` with every other
seat frozen on warm cache, and the hunt scored that stale tape. Now:

- **SCAN** polls the newest **5s candle** for every pair (rotating batches,
  seats first). OT answers for all 76 assets and the 5s close matches the
  tick (EURUSD probe: candle 1.12301 vs tick 1.12302). Every `[SCAN]` /
  `Book scan` line prints each seat as `PAIR price(source age)` — e.g.
  `XAUUSD 4123.53(5s 0s)`, `EURUSD 1.12291(tick 0s)`, `(cache)` = warm tape
  only. Compare the 5s price with the OT mobile app; it should track it
  within a few seconds.
- **WATCH / place / FOCUS** still demand a real `e:1` tick: parking a watch
  SELECTs that pair, and the entry gate wakes + verifies the tick before
  any order. Candle prices never place trades. While a trade is open, the
  focused pair is also polled as a 5s candle, and that close drives the
  card and the local stop if the tick stream dies. No websocket frame for
  25s, or no tick and no candle for the open trade for 45s, drops the
  socket and reconnects — a half-open connection otherwise sits for hours
  (`no close frame received or sent`, AUDCHF #367533778).
- The runner **force-fetches history** when the newest cached bar is older
  than `CACHE_MAX_AGE_S` (2h) — bar count alone once passed a 758h-old tape.

End-to-end proof (token → DEMO account → fresh data → place → modify
SL/TP → close, every step verified against OT's own position pushes):

```bash
python -m forex.smoke_e2e --yes   # DEMO only; $5 EURUSD cycle by default
```

Report: `forex/data/fx_lab_report.json` · session journal: `forex/data/fx_auto_trade.jsonl`
