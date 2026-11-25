"""Re-estimate 2025 vintages on the past 40 training and 20 calibration sessions."""

FACTORS = ("Roll_original", "Roll_log", "CS", "AR", "OHL", "CHL", "CHLO", "OHLC", "EDGE")
VINTAGES = tuple(f"2025-{m:02d}" for m in range(3, 13))


def required_forecasts(ctx, receipt):
    """Check the actual named fold files, model proofs and learned weights against the protocol."""
    if (
        receipt["suites"] != len(FACTORS) * len(VINTAGES)
        or tuple(receipt["months"]) != VINTAGES
        or set(receipt["factors"]) != set(FACTORS)
        or set(receipt["models"]) != {"ols", "classical", "learned"}
    ):
        raise ValueError("Incomplete 2025 model grid")
    files = []
    for factor in FACTORS:
        anchor = f"upstream/dynamic_data/anchors/1m/{factor}.parquet"
        files.append(anchor)
        for month in VINTAGES:
            base = f"upstream/dynamic_data/fits/1m/{factor}"
            files.extend(
                (
                    f"{base}/{month}.parquet",
                    f"{base}/{month}.json",
                    f"{base}/weights/network_fits/{month}.npz",
                )
            )
    for name in files:
        if not ctx.artifact(name).is_file():
            raise FileNotFoundError(f"Missing registered estimator output: {name}")
    return files


def fit_models(ctx):
    """Train all nine factors and reconcile the resulting 90 folds to archived estimates."""
    ctx.worker("upstream/supervise.py")
    receipt = ctx.read("upstream/fits_ready.json")
    files = required_forecasts(ctx, receipt)
    ctx.worker("upstream/compare_inputs.py", "inputs")
    ctx.worker("upstream/compare_inputs.py", "fits")
    return [
        "upstream/fits_ready.json",
        "upstream/anchors_ready.json",
        "upstream/model_comparison_summary.json",
        "upstream/dynamic_data/raw/1m.parquet",
        *files,
    ]
