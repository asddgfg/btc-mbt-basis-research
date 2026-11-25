"""Stages of the Coinbase spot / CME MBT development and held-out replay."""

from .market import build_market
from .models import fit_models
from .selection import select_candidates
from .freeze import freeze_policies
from .forward import replay_frozen
from .reconciliation import reconcile

STEPS = {
    "market": build_market,
    "fit": fit_models,
    "select": select_candidates,
    "freeze": freeze_policies,
    "replay": replay_frozen,
    "reconcile": reconcile,
}
