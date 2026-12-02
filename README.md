# BTC spot–futures basis research

Python research on the spread between Coinbase BTC/USD and CME Micro Bitcoin futures (MBT). The accounts test cash-and-carry arbitrage, temporary replacement of spot with long futures, and an additional futures position alongside an existing BTC holding.

## Fixed 2 BTC holding with a futures overlay

This experiment starts with two already-owned BTC. In the active overlay, the spot stays in the account and external dollars fund long MBT orders as needed. One contract represents 0.1 BTC. The largest order target is 20 contracts, so a fully filled position adds 2 BTC of long exposure. The comparison uses the same two spot coins throughout.

| Fee-net dollar P&L | 2025 development | 2026 forward through Nov 20 |
| --- | ---: | ---: |
| Hold 2 BTC | −13,921.02 | −60,486.86 |
| Best active overlay, futures leg only | −5,358.96 | −84,169.76 |
| Hold 2 BTC and execute that active overlay | −19,279.98 | −144,656.62 |
| Increment under the frozen deployment decision | 0.00 | 0.00 |

The 2025 selection evaluated 57 candidates and six controls. The final active configuration used the Corwin–Schultz liquidity estimator, a classical Kalman filter, a one-basis-point hurdle above estimated round-trip costs, ten-bar time slicing, a one-level Haar transform and the VEA2 hidden Markov model. Its development-period loss selected passive holding for deployment. The active diagnostic used the frozen configuration in 2026 and paid commission and slippage on the final liquidation. In the two equal-size spot-replacement accounts, the entry cost hurdle prevented every trade.

Open the [period summary](reports/two_btc_overlay/strategy_summary.csv), [monthly P&L against holding BTC](reports/two_btc_overlay/monthly_comparison.csv) and [historical funding requirement](reports/two_btc_overlay/funding_summary.csv). The additive return columns use the opening value of the two BTC as their denominator. External funding is open-ended and earns zero interest in the simulation.

From the extracted repository, verify the published results with the Python standard library:

```sh
python tools/verify_two_btc_report.py
```

The editable [Chinese presentation](docs/btc-mbt-performance-zh-CN.pptx) summarizes the two samples. The [risk metrics](reports/two_btc_overlay/risk_metrics.csv) use clearing-day closing marks, a zero risk-free rate for Sharpe, and the observed number of clearing days per elapsed year. Drawdowns include each period's opening mark. To rerun component selection and forward trading on your own named-contract minutes and calibrated signal panels, follow the [fixed-holding replay guide](docs/fixed-spot-overlay.md).

## Run a trade on synthetic prices

With Python 3.12 and a virtual environment active:

```sh
python -m pip install -e ".[test]"
btc-mbt demo
python -m unittest discover -s tests/unit -v
```

The demo calls the research fee model and funded ledger with fixed, synthetic prices. One quote fails the entry gate. The wider quote clears it, and the example buys 0.1 BTC and sells one MBT contract. Both legs close when the prices meet. The four fills produce **$200.00 gross, $104.28 fees, $3.01 slippage and $92.71 net**, with both positions flat. The example demonstrates accounting; its prices and returns are illustrative.

## Original arbitrage and replacement study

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
python run.py plan --compact
python run.py plan --workflow clean-data
```

| Parent workflow | What it does |
| --- | --- |
| Market | Align UTC minutes, CME sessions, contract rolls, signal marks and eligible fills. |
| Fit | Each of nine factor workflows trains ten independently checkpointed deployment months. Each month uses 40 prior clearing sessions for fitting and 20 for calibration, with OLS, classical Kalman and KalmanNet candidates. |
| Select | Score the two strategies independently on 2025 fee-net P&L and apply the registered tie rules. |
| Freeze | Record candidate decisions and policy hashes before opening the forward sample. |
| Replay | Apply frozen rules to the 2026 tape and book fills, margin, fees and rolls. |
| Reconcile | Compare incremental dollar P&L with the original account ledgers for 23 clearing months. |

The planner prints the child workflows and activities beneath each parent. Use the printed slash-delimited path with `run --through` to stop after a particular child or activity. Use `status --tasks` to inspect the run at that granularity. The public demo and unit tests run offline once dependencies are installed. A full historical replay also needs the licensed tape, private reference engines, original comparison ledgers and matching legacy source snapshot. [Historical replay setup and commands](docs/historical-replay.md)

## Code map

- [Market](src/btc_mbt/market) builds the trading clock and contract chain. [Signals](src/btc_mbt/signals) implements the causal Sym4 transform.
- [Research models](research/models) and [selection workers](research/workers) implement monthly fitting, candidate evaluation and the independent arbitrage and replacement branches.
- [Execution](src/btc_mbt/execution) simulates fills minute by minute. [Accounting](src/btc_mbt/accounting) owns fee tiers, futures variation, cash and position journals.
- [Research workflow](src/btc_mbt/workflows/research/research_workflow.py) composes the market, model, strategy and reporting workflows. [Workflow definitions](src/btc_mbt/workflows/definition.py) describe scheduling order and dependencies. [Task runner](src/btc_mbt/workflows/task_runner.py) records completed activities and checks artifact hashes on resume. [Reporting](src/btc_mbt/reporting) compares monthly USD P&L at ledger precision.
- [Account audit](src/btc_mbt/workflows/reporting/account_audit) and [report publication](src/btc_mbt/workflows/reporting/report_publication) illustrate the directory contract. Each workflow owns its child workflows and an `activities/` package containing one Python module per executable activity.
- [Tests](tests) cover session boundaries, fee tiers, tick rounding, contract multipliers, incremental P&L and frozen-run integrity. The [CI workflow](.github/workflows/tests.yml) runs the public tests and demo on Python 3.12.
