# Handoff for the other Cursor account

This file is the project memory. The chats from the first account do not travel with the login. Read this before changing the trader.

The folder is `/home/nawaz/ps-docs`. The files are on disk. A window that shows only `forex/` is the subfolder, not this project. Open `/home/nawaz/ps-docs` and use the Explorer (`Ctrl+Shift+E`).

## What is running

As of 5 Dec, 22:10 IST the USD runner is off. systemd logged a stop request at 20:26:48 IST and a clean exit at 20:27:03 (14:57 UTC). The rule list was replaced while it was off (see "The 12 live rules"). Nobody has started it since. Starting it is the owner's step: `systemctl --user start ft-rule-runner`. Check `systemctl --user status ft-rule-runner` before assuming either state. Do not point it at DEMO or change the stake unless asked.

- Service: `systemctl --user status ft-rule-runner`
- Log: `ft_rule_runner_crypto.log`
- Journal: `ft_rule_runner_crypto.jsonl`
- Account: USD real. About $23.52 cash and $145.39 bonus after the 5 Dec crash. Total was $191.85 ($27.42 cash, $164.43 bonus) at the start of that session.
- Stake is $1. New trades stop if real cash falls under $20.
- No ticket is sent when payout is under 80%.
- A guard skips UP when that coin is already down 1.5% in 30 minutes, and skips DOWN when it is already up 1.5%. This is in `ft_rule_runner.py` (`move_block`). It is not a change to the 12 rules.
- Two book limits come from the rule file's `"book"` entry: a signal is taken only when 3 rules of the list fire on that coin in that direction on the same bar, and at most 2 tickets are open on one coin in one direction. `--min-agree` and `--max-stack` on the command line override the file (`--max-stack 0` is no limit).
- Token: inside 6 hours of expiry the log says so every 30 minutes. Pasting a new token into `.ot_access_token` is picked up on the next minute, without a restart. Both runners were restarted onto this on 9 Dec 07:49 UTC; the token then on disk is good until 11 Dec 07:45 UTC.

The $164 bonus is not withdrawable. Each $1 stake is mostly bonus and a small share of cash. A withdrawal request cancels the bonus.

## The 12 live rules

They live in `ft_forward_rules_crypto_60s.json`. Do not edit that file from sandbox work. Assets are Bitcoin, ETHUSD, and LTCUSD only.

The list was replaced on 5 Dec at 16:04 UTC, at the owner's request, with the runner off. The file now holds the sandbox list (11 rules on ETHUSD, 1 on Bitcoin) and `"book": {"min_agree": 3, "max_stack": 2}`. The list the lab picked on 2 Dec is kept as `ft_forward_rules_crypto_60s.v2.json`. To go back: stop the runner, copy the v2 file over the live file, start the runner. The frozen models did not change.

Breakeven at an 80% payout is 55.56%. The new book wins about 60% on days it was not picked on, on roughly 17 to 20 tickets a day. It is not a 65–70% system. More indicators, exchange volume, retraining, and a stronger model did not raise it.

## What was tested and did not earn a rule change

Keep a cut only when the trades it removes contain more losses than wins, on 21 Aug 2025–16 May 2026 and again from 16 May 2026 on. Under that rule, none of the 12 rules earned a private edit. Closest tries still dropped more wins than losses on the later window.

These also failed as book-wide changes. They cut more wins than losses and reduce profit:

- At most 3 open tickets in one direction
- Stop for the day after −$8
- One bet per coin per direction each minute
- Skip a bet once the coin is 2% or 3% from the day's open
- Skip a bet after a 2% move over the last 2 hours

Details are in `ft_sandbox_rule1.json`, `ft_sandbox_rule2.json`, `ft_sandbox_rules_rest.json`, `ft_sandbox_risk.json`, and `ft_sandbox_whathelps.json`.

## Sandbox list, 5 Dec evening

The tests above had two faults, so "no edit earned a place" does not mean the live list is the best one.

- They kept a cut only when it removed more losses than wins. That is a 50% bar. At an 80% payout a ticket loses money below 55.56%.
- They confirmed every cut on 16 May 2026 onward. The 12 rules were picked on those days, so the live list wins 59.5% there and 56.3% on the 698 days before, which it never saw.

`ft_sandbox_rescan.py` picks the list again on those 698 earlier days, from every lab signal, filter and expiry. The frozen models are not refitted. The result is `ft_sandbox_rules_crypto_60s.json`: 12 rules, frozen at 13:24 UTC on 5 Dec, 11 on ETHUSD and 1 on Bitcoin, mostly 10-minute expiry. The runner does not load this file. `ft_sandbox_rescan.py check` shows the runner's own signal code fires these rules on the same bars, so the list needs no code change to go live.

Fair test, 2 Jan to 16 May 2026 (134 days, neither list picked on them, list picked on the days before 2 Jan only):

| | win rate | tickets | dollars | per ticket | deepest drawdown |
|---|---|---|---|---|---|
| live | 57.0% | 21,997 | +$571 | +2.6c | $133 |
| sandbox | 58.7% | 9,448 | +$535 | +5.7c | $72 |

The win-rate gap is +1.7 points (95% range +0.2 to +3.2). The dollar gap is not different from zero. On the lab window the frozen sandbox list wins 59.6% against the live list's 59.5%, with 45% of the tickets and $1,102 against $2,388. On 2 to 5 Dec both lost: sandbox −$8 on 107 tickets, live −$33 on 278.

Not shown: that the sandbox list makes more money than the live list. It makes about the same from fewer, better tickets. It is still a 58 to 60% system, not 65 to 70%.

A second idea, a win-probability gate on the live list's own tickets (`ft_sandbox_book.py`), is a smaller lever. Letting the best 80% through added $296 over the 458 unseen days it was scored on (range +$11 to +$581) and nothing on the lab window.

## Book limits and the promotion, 5 Dec night

`ft_sandbox_rescan.py tune` tested two limits on the whole book. They were chosen on the days the fair list was picked on and read on the fair-test days and the lab window.

- No cut removes tickets that lose more often than they win. The weakest tickets found are those where one rule fires alone. They win about 56.5%, against about 60% when 3 or more rules agree.
- Needing 3 rules to agree lifts the fair-test win rate from 58.7% to 60.3% for the same money ($527 against $535). More than 3 adds little. No setting reaches 62%.
- Eleven rules sit on ETHUSD, so one move could cost up to 10 tickets. Real cash was about $3.50 above the $20 floor, and cash carries about a sixth of each ticket, so the runner stops after about $20 of net losses. With no limits the book is $20 down at some point in 40% of 30-day stretches. With at most 2 tickets open per coin and direction that is 10% (7% on the lab window).

| Fair test, 134 days | win rate | tickets a day | dollars | deepest drawdown | $20 down within 30 days |
|---|---|---|---|---|---|
| 2 Dec list, no limits | 57.0% | 164 | +$571 | $133 | 62% |
| sandbox list, no limits | 58.7% | 71 | +$535 | $72 | 40% |
| 3 agree | 60.3% | 46 | +$527 | $76 | 40% |
| 3 agree, 2 stacked (live now) | 59.8% | 17 | +$170 | $32 | 10% |

The live setting gives up two thirds of the money for the lower risk. Raising `max_stack` in the rule file's `"book"` (or `--max-stack` in the service line) brings money and risk back together. The one Bitcoin rule cannot reach 3 agreeing rules, so it does not trade under this setting.

The runner change was checked three ways. `--selfcheck` and `ft_sandbox_rescan.py check` show the same signals as the long history. `ft_sandbox_rescan.py replay` feeds stored bars to the runner's own `cycle()` in paper mode and gets exactly the simulator's tickets, with the limits (10 of 10) and without (37 of 37). A 5-minute paper run on the live feed started, cycled and stopped cleanly.

To see how the new book does against the 2 Dec list on new bars: refresh the bar store (the runner does it each time it starts), then `ft_sandbox_book.py prep`, then `ft_sandbox_rescan.py forward`. Do not run `register --force`: it picks the list again and throws away the forward record. `ft_rule_runner.py --market crypto --report` shows the account's own results per rule.

## 5 Dec USD session

08:30–13:00 UTC. The market fell about 6% (ETH entries about 1403 to 1320, Bitcoin about 44685 to 42065). 43 of 44 placed tickets were UP, because these rules buy dips. Settled while the bot was up: 12 wins, 27 losses, −$17.40. The account then showed about $23.52 cash and $145.39 bonus. The $20 cash floor did not trip, because most of the drop was bonus. The platform also refused 47 orders because 10 trades were already open.

## Still open, not built

- Flip Direction is a paid one-time reverse of an open fixed-time trade. On the long history, flipping a trade that is losing at halfway is the right side of the remaining move if the fee is under about 60 cents per $1 of stake. The fee is on the button. DEMO cannot pay it.
- Extra time is documented for Flex trades, not fixed-time. Worth it only if the fee is under about 40 cents per $1.
- Payout above 80% has not appeared on Bitcoin, ETH, or LTC on this account. The 89% status applies to two rotating assets, not to every crypto ticket.

## Update 8 Dec 2026: two runners, five assets

The sections above describe 5 Dec. Where they disagree with this section or with the "amended" notes in a rule file, the rule file is current. The crypto list was replaced on 5 Dec.

- The trader runs as two services on the USD account. `ft-rule-runner` is crypto (Bitcoin, ETHUSD, LTCUSD; rule file `ft_forward_rules_crypto_60s.json`). `ft-rule-runner-fx` is currencies (EURGBP and EURUSD only; rule file `ft_forward_rules_spot_60s.json`, log `ft_rule_runner_spot.log`, journal `ft_rule_runner_spot.jsonl`).
- Starting, stopping or restarting `ft-rule-runner` does the same to `ft-rule-runner-fx`. `systemctl --user stop ft-rule-runner-fx` stops currencies alone.
- Currency book: nine fade rules per pair, taken only when 5 of them agree, at most 2 open per pair and direction, at most 4 open in that runner. The old 2 Dec currency list is kept as `ft_forward_rules_spot_60s.v1.json`.
- Evidence: `ft_sandbox_fx_pairs3.json` and `ft_sandbox_rules_spot_60s.json`. 59.3% on 518 days, 60.3% on the 121 days after them. It went live on the owner's decision without a DEMO settlement check, so compare the `model` and `result` rows of the first currency tickets in the journal.
- The other 26 pairs lose on the same rules. EURNZD and EURCHF were top 3 in the first year and fell to about 50% afterwards. Do not add a pair because it looks good on one period.
- Currency pairs are open 06:00–18:00 UTC in winter (05:00–17:00 in summer). The rules need 250 minutes of bars first, so currency signals start about 10:10 UTC. While the platform has the pairs locked, the runner waits and asks for nothing.
- A rule file may carry `"assets": [...]` to run on those assets only. The runner refuses that for model, triangle and currency-strength rules, which need every asset of the market.
- Both runners read the token at start only. After a new token is pasted, restart `ft-rule-runner`.

## Update 10 Dec 2026: Bitcoin rules added to the live crypto list

Done at the owner's request, 22:48 UTC on 9 Dec, with both runners stopped and no ticket open. The "amended" note in `ft_forward_rules_crypto_60s.json` has the details.

- The live crypto file now holds 23 rules: the same 11 on ETHUSD, and 12 on Bitcoin (the one that was there plus 11 new). Book limits are unchanged (3 agreeing, 2 open per coin and direction). The file before this change is `ft_forward_rules_crypto_60s.v3.json`. To go back: stop `ft-rule-runner`, copy the v3 file over the live file, start it.
- The Bitcoin list was picked on 18 Jun 2024 – early Jan 2026 at a looser bar than the ETH list (no z of 3), in `ft_sandbox_coins.py`. As a book it won 58.5% on 4,645 tickets over 235 later days and 58.9% [58.1–59.6] on 27,360 tickets over 1 Jan 2020 – 16 Jun 2024 (`ft_sandbox_coins_long.py`), every year above breakeven. A 7-day paper run on 3–9 Dec was 31–36 on 67 tickets (`ft_sandbox_coins_paper.py`).
- Litecoin failed the same test (56.5% [53.9–59.1]) and has no rules. Do not add it on one good period.
- On those older years the live ETH list wins 57.3% [56.5–58.1], not the 59.8% of its picking period, and its deepest losing run is $161 at a $1 stake.
- Older crypto bars (2020 on) are in `.ot_lab_data/60s_crypto_long/`, fetched by `ft_sandbox_fx_history.py --market crypto_long`. The live store `.ot_lab_data/60s_crypto/` was only read.
- Older currency bars (2019 on, EURUSD and EURGBP) are in `.ot_lab_data/60s_spot_long/`. On them the live currency book wins 58.0% [56.3–59.7] over 2019 – mid 2024, with a losing 2022 (51.0%). Starting the currency book earlier in the session, and a re-picked currency list, were both tested there and did not beat it (`ft_sandbox_fx_long.py`, `ft_sandbox_fx_repick.py`).
- OTC was measured directly and is a coin flip (`ft_sandbox_otc_feed.py`). It stays blocked.

## Update 13 Dec 2026: first week reviewed, refused orders are retried

- First week on this setup (5–13 Dec): 151 real tickets, 96–53, +$23.80. ETH 65–32, Bitcoin 22–17 since 10 Dec, currencies 9–4. That is above the 58–59% the long history supports.
- `ft_rule_runner.py` now retries an order the platform refuses with "Low market liquidity" (code `off_quotes`): up to 2 more tries, 2 seconds apart, after the minute's other orders, only while the signal is under 30s old and the book limits allow it. No other failure is retried. Applied at 08:55 UTC on 13 Dec at the owner's request, runners stopped, no ticket open. The file before it is `ft_rule_runner.before_retry_20261213.py`; to go back, stop `ft-rule-runner`, copy that file over `ft_rule_runner.py`, start. The edits and their replay test are in `ft_sandbox_retry_patch.py` (`test` must say ALL CHECKS PASSED before `apply` is used on a changed runner).
- Why: 91 of 229 crypto orders were refused that week, 58 on one weekend. Journal rows of retried signals carry `retries`.
- Fourteen loss filters suggested by that week (Bitcoin small-move fades, a tighter Bitcoin crash guard, dropping a time-of-day block, Bitcoin weekdays only) were run on 2020–2026 with the live book. None beat it on both windows (`ft_sandbox_crypto_guards.py`). Do not add one on a single week's pattern.
- Downtime that week: network out 03:37–11:00 IST on 11 Dec, and both runners ended on 13 Dec 05:45 UTC when the token ran out. The runner reads a new token from `.ot_access_token` while running; once it has ended, it has to be started again.

## Safety

DEMO is the default. Real orders exist only because the service is started with `--account real --stake 1 --cash-floor 20`. Do not raise the stake. Do not print or copy `.ot_access_token` or `forex/.ot_access_token`.
