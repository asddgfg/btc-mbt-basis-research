"""Estimate OLS, classical Kalman and KalmanNet for each independent 2025 vintage."""

from btc_mbt.workflows.definition import Activity, Workflow
from btc_mbt.workflows.models.fit_factors.fit_factors_workflow import FIT_FACTORS_WORKFLOW
from .activities.register_model_grid import register_model_grid


FACTOR_TRAINING_WORKFLOW = Workflow(
    "factor_training", (FIT_FACTORS_WORKFLOW, Activity("register_model_grid", register_model_grid))
)
