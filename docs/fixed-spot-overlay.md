# Fixed two-BTC spot holding with a CME futures overlay

The holder owns two spot BTC throughout the sample. The strategy can buy up to 20 MBT contracts (0.1 BTC each) on an upper-side spread alarm, add contracts under the selected entry rule, roll, and close. The incremental gain is the futures account's net USD P&L relative to holding the same two BTC. External funds supply margin as needed. The account does not charge interest on these funds. It settles open futures and charges exit costs at each sample end. This strategy adds directional BTC exposure while a futures long is open.

## Run from your input files

Install the package in a Python 3.12+ environment. The example commands use PowerShell variables. Each CLI subcommand prints its supported options with `--help`.

```powershell
python -m pip install -e ".[research]"
$inputs = "./inputs"
$out = "./results/fixed-spot"
$common = @("--physical-minutes", "$inputs/physical.parquet", "--contracts", "$inputs/contracts.json", "--bars-dir", "$inputs/bars")
python -m btc_mbt.fixed_spot_study select @common --execution-tape "$inputs/2025_execution.parquet" --panels "$inputs/panels/2025" --out "$out/development"
python -m btc_mbt.fixed_spot_study forward @common --execution-tape "$inputs/2026_execution.parquet" --selection "$out/development/frozen_additive.json" --alarm "$inputs/2026_alarm.parquet" --alarm-receipt "$inputs/2026_alarm_receipt.json" --out "$out/forward"
```

The stand-alone commands accept calibrated alarms and named-contract minute bars. The original price-to-alarm pipeline uses the native liquidity measures, 40 prior CME clearing dates for training, the following 20 dates for calibration, and then the current deployment month. Original fitting and feature code is under `research/models/` and `research/market/`. Running that upstream historical workflow needs its native research dependencies and licensed data, documented in [the historical replay guide](historical-replay.md). These portable commands start from the calibrated upper-tail signals. File hashes identify their provenance. The supplier of the signals must establish that estimates and cutoffs used only prior observations.

### Shared market inputs

| Argument | Contents |
| --- | --- |
| `--execution-tape` | Year-specific Parquet with `available_at`, CME clearing `date`, named `contract`, `can_enter`, `spot`, `future`, `upper_event`, `upper_beta`, `upper_center`, `upper_room_bp`. Use the original physical upper event and frozen log-spread regression center; room is in basis points of the pair. No active excursion has event ID −1. |
| `--physical-minutes` | Parquet indexed by the same UTC right-end minute, with columns `available_at`, `trade_session`, `decision_open`, `etf_open`, `etf_close`. The historical field prefix `etf_` refers to Coinbase BTC/USD spot in this study. |
| `--contracts` | JSON object with a `contracts` list. Each entry holds a CME outright `contract` and its `last_trade_date` in YYYY-MM-DD format. |
| `--bars-dir` | One `<contract>.csv.gz` per registered named outright, containing `time,open,close,volume`. Times are UTC minute starts. Include the next listed month when positions may roll into it. |

### 2025 selection

Supply one or more `--panels` directories containing the following Parquet tables. Each has a unique, sorted, UTC `available_at` plus Boolean candidate columns. An existing index named `available_at` also works. If present, `date` is the CME clearing date and every `role` must be `deploy`. Registered development signals start in March 2025 following warm-up and cover through December.

1. `core_upper.parquet` has 27 columns named `<factor>_<model>`. Factors in tie order are Roll_original, Roll_log, CS, AR, OHL, CHL, CHLO, OHLC and EDGE. Models are ols, classical and learned. The first decision chooses the factor under OLS, the second chooses the estimator for that factor. The other cross-product rows remain available as diagnostics.
2. Nine entry candidates combine 0, 1 or 2 bp above estimated round-trip costs with full, spread10 or twap10. They use the same selected core alarm, with costs and execution determined by the actual account.
3. Read `wavelet_upper_<factor>_<model>_none_none.parquet`, then `scale_upper_<factor>_<model>_<wave-or-none>_none.parquet`, and then `hmm_upper_<factor>_<model>_<wave-or-none>_<scale-or-none>.parquet`. Each contains the retained parent `unrestricted`, diagnostic controls `clock` and `shared`, and each child listed below. Generate optional panels on the parent selected by this run. The controls are included in the output but cannot win.

| Stage | Children in tie order, following unrestricted |
| --- | --- |
| Wavelet | haar4, haar1, db2_1, sym4_1, coif1_1, bior22_1, db2_2 |
| Standardization | rolling, ddivf, rolling_centered, ddivf_centered |
| HMM | A, B, C, V3, VE3, VEA3, VEA2 |

Every branch uses its own calibrated masks. The unrestricted column must equal the preceding survivor on every deployment minute. The rank is fee- and slippage-adjusted USD relative to holding two BTC. The preset order resolves differences within one microdollar. The final survivor has to earn positive developmental net dollars to deploy actively.

### 2026 forward inputs and outputs

The forward mask is a single Boolean `alarm` column indexed by `available_at`, covering January through November 20, 2026 at 21:00 UTC. Produce it from the frozen factor, estimator, wavelet, scale and HMM. Each forward month uses 40 preceding fitted dates and 20 further calibration dates before deployment. The receipt has four keys: `frozen_config_sha256` (SHA-256 of the exact frozen JSON used for this mask), `mask_sha256` (SHA-256 of the Parquet bytes), integer `minutes`, and integer `alarm_minutes`. Provide `--alarm-policy` if replaying an existing mask whose receipt identifies a byte-different copy of the original producing policy. The traded recipe and deployment decision must match the selection from this run.

The development directory contains the 57 scored candidates, six matched-clock controls, the frozen policy and its input hashes. Each phase writes active monthly P&L, trades, fills and an active summary. `additive_<year>_deployed_monthly.csv` separately gives the formal strategy's `net_usd` and counterfactual `active_diagnostic_net_usd`. A passive policy earns zero incremental P&L even if the frozen active candidate would trade in the holdout. BTC price movement is excluded from both columns.
