# Historical replay

The registered replay uses two separate funded accounts. The first enters a long spot / short MBT position when expected convergence pays for the full round trip plus the registered hurdle. The second may sell part of its 95% spot base and buy long MBT, then restore the spot position. Its comparison account carries the same BTC base and costs.

## Inputs

Full replay uses Windows and the original local research dependencies. The public demo, the stage list and the synthetic unit tests can run independently of this setup.

| Input | Location |
| --- | --- |
| Named CME MBT minute bars, Coinbase spot bars, session schedules, calibration references and historical ledgers | Point `--workspace` at the existing study root. The [input inventory](../src/btc_mbt/workflows/inputs.py) lists the expected relative paths. |
| Source snapshot that supplies the original path-sensitive kernels and comparison code | Set `BTC_MBT_LEGACY_ARCHIVE` to the snapshot ZIP. The [runtime map](../research/runtime_map.json) records its SHA-256 and the public worker overrides. |
| Original reference source, liquidity registry and configured deployment tree | Set `BTC_MBT_REFERENCE_ROOT` to the directory containing `config.active.json`. |
| Registered model implementations and the original KalmanNet CPU environment | Set `BTC_MBT_MODEL_ROOT` to the model work directory containing `paper06_kalmannet/`. |
| Optional additional numerical libraries | `BTC_MBT_DEPS` overrides the default reference dependency directory. |

The licensed bars, local archives, trained weights and original reference implementations are supplied separately by authorized users. Distributable model interfaces and research workers live in this repository. The recorded release used Python 3.12, NumPy 2.4.4 and pandas 2.3.3.

## Commands

In PowerShell, after configuring the environment variables above, set `$workspace` and `$run` to the input workspace and a new output directory:

```powershell
btc-mbt run --workspace $workspace --run-dir $run --through market
btc-mbt status --workspace $workspace --run-dir $run
btc-mbt run --workspace $workspace --run-dir $run
```

A stage receipt identifies the generated artifacts and allows an interrupted run to resume. The two frozen policies are checked before replay. Final monthly comparisons are written under `$run/results`.

With previously sealed native ledgers, the report can also be rebuilt independently:

```powershell
btc-mbt reconcile --run-dir $nativeLedgers --reference $originalOutputs --out $comparisonDirectory
```

The optional registered-ledger integration test uses `BTC_MBT_WORKSPACE` to find the local study and its original 23-month comparison:

```powershell
python -m unittest discover -s tests/integration -v
```
