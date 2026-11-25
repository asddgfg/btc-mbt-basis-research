# BTC spot–futures basis research

A Python study of whether the spread between Coinbase BTC/USD and CME Micro Bitcoin futures (MBT) pays for two spot fills, two futures fills and slippage. It tests two uses of the same pair: buying spot and shorting futures for convergence, and temporarily replacing spot with long futures to retain BTC exposure.

## Run a trade on synthetic prices

With Python 3.12 and a virtual environment active:

```sh
python -m pip install -e ".[test]"
btc-mbt demo
python -m unittest discover -s tests/unit -v
```

The demo calls the research fee model and funded ledger with fixed, synthetic prices. One quote fails the entry gate. The wider quote clears it, and the example buys 0.1 BTC and sells one MBT contract. Both legs close when the prices meet. The four fills produce **$200.00 gross, $104.28 fees, $3.01 slippage and $92.71 net**, with both positions flat. The example demonstrates accounting; its prices and returns are illustrative.

## Historical study

The study used individual expiring contracts, a minute clock, warm-up beginning in late 2024, model selection during 2025 and a frozen policy for forward evaluation through **November 20, 2026**. A preceding-session volume rule selected the active contract. Carried prices could inform a signal; execution required an eligible price on each leg.

| Strategy and fee schedule | 2025 development | 2026 forward through Nov 20 |
| --- | ---: | ---: |
| Spot long / MBT short, registered fees | $0.00 · 0 entries | $0.00 · 0 entries |
| Spot-to-long-MBT replacement, registered fees | $0.00 incremental · 0 substitutions | $0.00 incremental · 0 substitutions |
| Spot long / MBT short, reduced-fee sensitivity | +$1,766.64 · 9 completed trades | Outside the registered test |

Starting capital was $1 million. Replacement P&L measures the increment over the matched 95% BTC holding. The reduced-fee sensitivity used 0.10% per spot side and $0.50 per MBT contract-side. The archived forward arbitrage policy signalled on 4,919 minutes. Even its strongest signal fell 33.91 basis points short of estimated round-trip cost. These figures are historical simulations.

## Research workflow

```sh
python run.py plan
```

| Stage | What it does |
| --- | --- |
| Market | Align UTC minutes, CME sessions, contract rolls, signal marks and eligible fills. |
| Fit | Use 40 prior clearing sessions for fitting and 20 for calibration. Compare nine liquidity estimators across OLS, classical Kalman and KalmanNet. |
| Select | Score the two strategies independently on 2025 fee-net P&L and apply the registered tie rules. |
| Freeze | Record candidate decisions and policy hashes before opening the forward sample. |
| Replay | Apply frozen rules to the 2026 tape and book fills, margin, fees and rolls. |
| Reconcile | Compare incremental dollar P&L with the original account ledgers for 23 clearing months. |

The public demo and unit tests run offline once dependencies are installed. A full historical replay also needs the licensed tape, private reference engines, original comparison ledgers and matching legacy source snapshot. Setup and CLI commands are in [Historical replay](docs/historical-replay.md).

## Code map

- [Market](src/btc_mbt/market) builds the trading clock and contract chain. [Signals](src/btc_mbt/signals) implements the causal Sym4 transform.
- [Research models](research/models) and [selection workers](research/workers) implement monthly fitting, candidate evaluation and the independent arbitrage and replacement branches.
- [Execution](src/btc_mbt/execution) simulates fills minute by minute. [Accounting](src/btc_mbt/accounting) owns fee tiers, futures variation, cash and position journals.
- [Workflow steps](src/btc_mbt/workflows/steps) separate selection from forward evaluation. [Reporting](src/btc_mbt/reporting) compares monthly USD P&L at ledger precision.
- [Tests](tests) cover session boundaries, fee tiers, tick rounding, contract multipliers, incremental P&L and frozen-run integrity. The [CI workflow](.github/workflows/tests.yml) runs the public tests and demo on Python 3.12.
