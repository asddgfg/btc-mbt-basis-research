"""Compare named minute keys and their complete feature and anchor values."""


def compare_inputs(ctx):
    """Compare named minute keys and their complete feature and anchor values."""
    ctx.worker("upstream/compare_inputs.py", "inputs")
    return ["upstream/input_diffs.json"]
