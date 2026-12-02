"""Generate the common observed-minute tape and each factor's OLS anchor."""

from btc_mbt.workflows.models.universe import FACTORS


def estimate_anchors(ctx):
    """Generate the common observed-minute tape and each factor's OLS anchor."""
    ctx.worker("upstream/fresh.py", "anchors")
    return [
        "upstream/anchors_ready.json",
        "upstream/dynamic_data/raw/1m.parquet",
        "upstream/dynamic_data/final_oos_feed_1m.json",
        *(f"upstream/dynamic_data/anchors/1m/{factor}.parquet" for factor in FACTORS),
    ]
