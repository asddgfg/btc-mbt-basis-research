"""Reconcile model inputs, monthly innovations and learned weights to archived results."""

from btc_mbt.workflows.definition import Activity, Workflow
from .activities.compare_features_and_anchors import compare_inputs
from .activities.compare_forecasts_and_weights import compare_forecasts


MODEL_VALIDATION_WORKFLOW = Workflow(
    "model_validation",
    (
        Activity("compare_features_and_anchors", compare_inputs),
        Activity("compare_forecasts_and_weights", compare_forecasts),
    ),
)
