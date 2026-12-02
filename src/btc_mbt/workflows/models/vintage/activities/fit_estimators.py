"""Train one factor for exactly one deployment vintage."""

from btc_mbt.workflows.models.fit_artifacts import complete_fit, fold_outputs


def train_vintage(ctx, factor: str, vintage: str) -> list[str]:
    """Reuse a complete native fold, or estimate this factor for exactly one deployment month."""
    if not complete_fit(ctx.study, factor, vintage):
        worker = ctx.workflow_worker("models/vintage/workers/ordered_training_worker.py")
        ctx.native(worker, ctx.study / "upstream", "--method", factor, "--months", vintage)
        if not complete_fit(ctx.study, factor, vintage):
            raise ValueError(f"Native model training did not commit {factor}/{vintage}")
    return fold_outputs(factor, vintage)
