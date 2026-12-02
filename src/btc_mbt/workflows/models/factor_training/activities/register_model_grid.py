"""Issue the completion manifest for all fitted development models."""

from btc_mbt.utils.artifacts import write_json
from btc_mbt.workflows.models.universe import FACTORS, VINTAGES
from btc_mbt.workflows.models.fit_artifacts import complete_fit, fold_outputs


def register_model_grid(ctx) -> list[str]:
    """Join 90 development folds and issue the native 270-model completion manifest."""
    for factor in FACTORS:
        for vintage in VINTAGES:
            for name in fold_outputs(factor, vintage):
                if not ctx.artifact(name).is_file():
                    raise FileNotFoundError(f"Missing fitted {factor}/{vintage} artifact: {name}")
            if not complete_fit(ctx.study, factor, vintage):
                raise ValueError(f"Incomplete fitted model proof: {factor}/{vintage}")
    path = "upstream/fits_ready.json"
    write_json(
        ctx.artifact(path),
        {
            "months": list(VINTAGES),
            "factors": list(FACTORS),
            "suites": len(FACTORS) * len(VINTAGES),
            "models": ["ols", "classical", "learned"],
        },
    )
    return [path]
