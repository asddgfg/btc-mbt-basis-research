"""Public API for the isolated, chronological BTC/MBT research workflow."""


def __getattr__(name: str):
    """Load the research registry only for callers that need its public facade."""
    if name in {"STAGES", "ReplayWorkflow"}:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)


__all__ = ["STAGES", "ReplayWorkflow"]
