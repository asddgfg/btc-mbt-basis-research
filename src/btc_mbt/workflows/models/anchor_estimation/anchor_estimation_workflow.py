"""Estimate the causal price anchors and model features from reconstructed liquidity."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.estimate_factor_anchors import estimate_anchors


ANCHOR_ESTIMATION_WORKFLOW = Workflow(
    "anchor_estimation", (Activity("estimate_factor_anchors", estimate_anchors),)
)
