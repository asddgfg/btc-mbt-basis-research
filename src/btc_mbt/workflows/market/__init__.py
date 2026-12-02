"""Stable public entry points for market plans, raw acquisition and isolated cleaning."""

from importlib import import_module

_EXPORTS = {
    "MARKET_WORKFLOW": ".market_workflow",
    "CLEANING_GRAPH": ".standalone_cleaning.standalone_cleaning_workflow",
    "clean_raw_data": ".standalone_cleaning.execution",
    "acquire_raw_data": ".raw_data_download.execution",
    "archive_download_plan": ".raw_data_download.execution",
    "verify_raw_bundle": ".utils.raw_inventory",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load only the requested workflow so market commands can run without the research stack."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
