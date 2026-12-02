"""Mutable state for one isolated, upper-tail, externally funded selection run."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from btc_mbt.signals.fixed_spot_panels import DevelopmentPanels
@dataclass
class Selection:
    market: object
    panels: DevelopmentPanels
    output: Path
    replay: object
    config: dict = field(default_factory=lambda: dict(factor=None, model=None, wave=None, scale=None, hmm=None))
    rows: list = field(default_factory=list)
    controls: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    alarm: object = None
    bp: int = 0
    method: str = "full"

    def account(self, alarm, bp, method, detailed):
        """A funded long futures overlay conserves the two spot BTC throughout."""
        return self.replay(self.market, alarm, cash_usd=0., hurdle_bp=bp, sizing=method,
                           detailed=detailed, lot_cap=20, unlimited_funding=True)

    def score(self, stage, name, alarm, bp, method, control=False):
        """Use net dollars after actual outright commissions, slippage, and terminal close."""
        s = self.account(alarm, bp, method, False)["summary"]
        pnl = float(s["net_usd"])
        if not np.isfinite(pnl):
            raise ValueError(f"Nonfinite net dollars for {name}")
        row = dict(stage=stage, candidate=name, hurdle_bp=bp, sizing=method, **s)
        (self.controls if control else self.rows).append(row)
        return pnl

    def choose(self, stage, scores, order):
        """Break microdollar ties by the original, announced priority order."""
        best = max(scores.values())
        ties = [candidate for candidate in order if abs(scores[candidate]-best)<=1e-6]
        self.decisions.append(dict(stage=stage, selected=ties[0], incremental_usd=best, ties=ties))
        return ties[0]
