"""Compare already-written fresh model outputs to their archived equivalents without training on archives."""

import argparse
import json
import sys
from pathlib import Path
from fresh import DATA, HERE, STUDY, ENGINE, fc, np, pd, digest


def compare(left, right, key):
    """Compare data on their physical keys; two missing values at the same key agree."""
    a = left.set_index(key, verify_integrity=True).sort_index()
    b = right.set_index(key, verify_integrity=True).sort_index()
    overlaps = a.index.intersection(b.index)
    result = {
        "fresh_rows": len(a),
        "old_rows": len(b),
        "fresh_only": len(a.index.difference(b.index)),
        "old_only": len(b.index.difference(a.index)),
        "overlap": len(overlaps),
        "fields": {},
        "fresh_only_columns": a.columns.difference(b.columns).tolist(),
        "old_only_columns": b.columns.difference(a.columns).tolist(),
    }
    for field in a.columns.intersection(b.columns):
        x = a.loc[overlaps, field]
        y = b.loc[overlaps, field]
        if isinstance(x.dtype, pd.CategoricalDtype) or isinstance(y.dtype, pd.CategoricalDtype):
            x = x.astype("string")
            y = y.astype("string")
        ok = (x.eq(y) | (x.isna() & y.isna())).fillna(False)
        if not ok.all():
            item = {"mismatch": int((~ok).sum()), "first": str(ok.index[~ok][0])}
            if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
                d = (x.astype(float) - y.astype(float)).abs()
                item["max_abs"] = float(d.max()) if d.notna().any() else None
            result["fields"][field] = item
    return result


def input_diffs():
    """Identify the first difference in feature or anchor outputs, independently of accounts."""
    ref = STUDY / "dynamic_data"
    shared = [
        "interval_start",
        "date",
        "contract",
        "joint_observed",
        "signal_segment_id",
        "grid_valid",
        "beta_prior",
        "spot_log",
        "future_log",
        "log_futures",
        *[c + "_" + l for c in fc.METHODS for l in ("etf", "futures")],
    ]
    a = pd.read_parquet(DATA / "raw/1m.parquet", columns=shared)
    b = pd.read_parquet(ref / "raw/1m.parquet", columns=shared)
    report = {"raw": compare(a, b, "interval_start"), "anchors": {}}
    for m in fc.METHODS:
        x = pd.read_parquet(DATA / "anchors/1m" / f"{m}.parquet")
        y = pd.read_parquet(ref / "anchors/1m" / f"{m}.parquet")
        x["interval_start"] = a.interval_start
        y["interval_start"] = b.interval_start
        report["anchors"][m] = compare(x, y, "interval_start")
    fc.save_json(report, HERE / "input_diffs.json")


def model_diffs():
    """Check separately each refitted vintage's calendar, innovations, model weights and sample."""
    ref = STUDY / "dynamic_data/fits/1m"
    report = {}
    for path in sorted((DATA / "fits/1m").glob("*/*.parquet")):
        old = ref / path.parent.name / path.name
        result = compare(pd.read_parquet(path), pd.read_parquet(old), "available_at")
        new_w = path.parent / "weights/network_fits" / (path.stem + ".npz")
        old_w = old.parent / "weights/network_fits" / (old.stem + ".npz")
        with np.load(new_w) as a, np.load(old_w) as b:
            result["weights_arrays_exact"] = set(a.files) == set(b.files) and all(
                np.array_equal(a[x], b[x], equal_nan=True) for x in a
            )
        report[path.parent.name + "/" + path.stem] = result
    fc.save_json(report, HERE / "fit_diffs.json")
    if len(report) == 90:
        import classical
        import gain_net
        import model
        import robust_equilibrium

        model_files = [
            Path(m.__file__) for m in (fc, classical, gain_net, model, robust_equilibrium)
        ]
        fields = {
            col: sum(item["fields"].get(col, {}).get("mismatch", 0) for item in report.values())
            for col in [
                "innovation_ols",
                "innovation_classical",
                "innovation_learned",
                "joint_observed",
                "role",
                "date",
                "contract",
                "signal_segment_id",
            ]
        }
        summary = {
            "2025_factor_months": 90,
            "first_deployment": "2025-03",
            "last_deployment": "2025-12",
            "training_CME_sessions": 40,
            "calibration_CME_sessions": 20,
            "kalmannet_seed": 42,
            "gaussian_models_refit": 90,
            "gaussian_optimizer_starts": 180,
            "kalmannet_models_refit": 90,
            "ols_monthly_projections": 90,
            "snapshot_only_for_comparison": True,
            "model_source_sha256": {p.name: digest(p) for p in model_files},
            "fresh_fit_sha256": {
                f"{p.parent.name}/{p.stem}": digest(p)
                for p in sorted((DATA / "fits/1m").glob("*/*.parquet"))
            },
            "completed_model_rows_across_all_windows": sum(
                x["fresh_rows"] for x in report.values()
            ),
            "difference_counts_by_column": fields,
            "zero_missing_keys": all(
                x["fresh_only"] == x["old_only"] == 0 for x in report.values()
            ),
            "exact_network_weight_arrays_in": sum(
                bool(x.get("weights_arrays_exact")) for x in report.values()
            ),
            "folds_with_schema_difference": [
                k for k, v in report.items() if v["fresh_only_columns"] or v["old_only_columns"]
            ],
            "folds_with_any_numeric_or_index_difference": [
                k for k, v in report.items() if v["fresh_only"] or v["old_only"] or v["fields"]
            ],
        }
        fc.save_json(summary, HERE / "model_comparison_summary.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["inputs", "fits"])
    args = cli.parse_args()
    if args.mode == "inputs":
        input_diffs()
    else:
        model_diffs()
