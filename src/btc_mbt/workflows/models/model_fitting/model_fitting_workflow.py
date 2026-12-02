"""Coordinate development-period feature estimation, training and verification."""

from btc_mbt.workflows.definition import Workflow
from btc_mbt.workflows.models.anchor_estimation.anchor_estimation_workflow import (
    ANCHOR_ESTIMATION_WORKFLOW,
)
from btc_mbt.workflows.models.factor_training.factor_training_workflow import (
    FACTOR_TRAINING_WORKFLOW,
)
from btc_mbt.workflows.models.model_validation.model_validation_workflow import (
    MODEL_VALIDATION_WORKFLOW,
)


FIT_WORKFLOW = Workflow(
    "fit", (ANCHOR_ESTIMATION_WORKFLOW, FACTOR_TRAINING_WORKFLOW, MODEL_VALIDATION_WORKFLOW)
)
