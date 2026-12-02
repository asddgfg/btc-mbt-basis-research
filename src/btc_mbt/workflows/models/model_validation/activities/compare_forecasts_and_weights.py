"""Compare each training fold, weight array and deployment clock."""


def compare_forecasts(ctx):
    """Compare each training fold, weight array and deployment clock."""
    ctx.worker("upstream/compare_inputs.py", "fits")
    return ["upstream/fit_diffs.json", "upstream/model_comparison_summary.json"]
