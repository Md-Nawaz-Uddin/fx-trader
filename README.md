# FX trader

Fixed-time USD runner for Olymp. Crypto trades Bitcoin, ETHUSD, and LTCUSD. The currency runner trades EURGBP and EURUSD. Stake is $1. A ticket is sent only when the payout is at least 80%. New tickets stop when real cash is under $20.

The commands below assume the clone is at `/home/nawaz/ps-docs`. On another machine, clone there, or edit the paths in both files under `systemd/` before installing them.

The GitHub repo uses SHA-256. The new laptop needs Git 2.42 or newer (`git --version`). Clone with the same SSH key, or add a new key on that machine:

```bash
git clone git@github.com:Md-Nawaz-Uddin/fx-trader.git
```

## 1. Python

Python 3.12. From the clone folder:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The runner needs `numpy`, `pandas`, and `websockets`. The rest of `requirements.txt` is for the lab scripts.

## 2. Access token

Create `.ot_access_token` in the clone folder. One line, the Olymp access token, nothing else.

```bash
install -m 600 /dev/null .ot_access_token
```

Paste the token into that file. It is listed in `.gitignore` and must not be committed. There is a second copy the backfill will also accept, at `forex/.ot_access_token`. One file is enough.

The running process re-reads `.ot_access_token` every minute. Inside 6 hours of expiry the log says so every 30 minutes. Replacing the line in the file is enough; a restart is only needed when the process was started before that reload code, or after the token has already been rejected.

## 3. What is already in the clone

These are required and are in the repo:

- `ft_rule_runner.py` and the modules it imports (`ft_data_backfill.py`, `ft_forward_test.py`, `ft_strategy_lab.py`, `ot_demo_trader.py`, `ot_ws_feed.py`, `ft_auto_log.py`)
- `ft_forward_rules_crypto_60s.json` and `ft_forward_rules_spot_60s.json`
- `.ot_lab_data/frozen_crypto_60s.pkl`, `frozen_spot_60s.pkl`, `frozen_macro_60s.pkl`
- `.ot_lab_data/assets.json`

Candle history is not in the repo. The first start downloads a short window into `.ot_lab_data/`, which stays on the machine.

## 4. Install the services

```bash
mkdir -p ~/.config/systemd/user
cp systemd/ft-rule-runner.service systemd/ft-rule-runner-fx.service ~/.config/systemd/user/
systemctl --user daemon-reload
loginctl enable-linger "$USER"
```

`ft-rule-runner` is the crypto runner. Starting, stopping, or restarting it does the same to `ft-rule-runner-fx` (EURGBP and EURUSD, at most 4 open tickets so crypto keeps room under the platform limit of 10).

## 5. Start

```bash
systemctl --user start ft-rule-runner
systemctl --user status ft-rule-runner ft-rule-runner-fx
```

To start both on boot as well:

```bash
systemctl --user enable ft-rule-runner ft-rule-runner-fx
```

A paper run that places nothing:

```bash
.venv/bin/python -u ft_rule_runner.py --market crypto --dry-run --verbose
```

## 6. Logs

The services append to files in the clone folder.

```bash
tail -f ft_rule_runner_crypto.log
tail -f ft_rule_runner_spot.log
```

Settled results:

```bash
.venv/bin/python ft_rule_runner.py --market crypto --report
.venv/bin/python ft_rule_runner.py --market spot --report
```

## 7. Stop

```bash
systemctl --user stop ft-rule-runner
```

That stops both. To stop only the currency runner:

```bash
systemctl --user stop ft-rule-runner-fx
```

Open tickets still settle on the platform. This process just stops recording them.

## Left on the machine

`.venv/`, `.ot_access_token`, the candle store under `.ot_lab_data/` (except the frozen models and `assets.json`), and the log and journal files. None of those are in the git history.
