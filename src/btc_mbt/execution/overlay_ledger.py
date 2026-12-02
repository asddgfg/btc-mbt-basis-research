"""Cash, inventory and risk accounting for extra long MBT over two fixed BTC."""

from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd

from btc_mbt.accounting.ledger import BUDGET, BUFFER, MARGIN
from btc_mbt.execution.overlay_market import MBT_TICK_USD, Market
from btc_mbt.execution.pricing import MULT


@dataclass
class FuturesLedger:
    """Own the trading dollars, named futures inventory, dated costs and mark-to-market state."""

    market: Market
    cash_usd: float
    lot_cap: int
    unlimited_funding: bool
    detailed: bool
    contracts: int = 0
    cost_basis: float = 0.0
    held_contract: int = -1
    fees_usd: float = 0.0
    slippage_usd: float = 0.0
    realized_gross_usd: float = 0.0
    direction_usd: float = 0.0
    basis_usd: float = 0.0
    fill_count: int = 0
    lot_sides: int = 0
    peak_lots: int = 0
    peak_initial_margin: float = 0.0
    peak_cash_call: float = 0.0
    transactions: list[dict] = field(default_factory=list)

    def variation(self, price):
        """Return unsettled futures P&L relative to the last clearing or acquisition basis."""
        return self.contracts * MULT * (price - self.cost_basis) if self.contracts else 0.0

    def collateral_at(self, price):
        """Track the observed margin and outside cash needed after fees and adverse variation."""
        margin = self.contracts * price * MULT * MARGIN
        self.peak_initial_margin = max(self.peak_initial_margin, margin)
        required_cash = margin - self.cash_usd - min(0.0, self.variation(price))
        self.peak_cash_call = max(self.peak_cash_call, required_cash)

    def spot_at_open(self, i):
        """Use only a simultaneous spot opening trade or a spot mark known before this bar."""
        observed = self.market.spot_open[i]
        if np.isfinite(observed):
            return observed
        return self.market.spot_mark[i - 1] if i else np.nan

    def fill(self, i, symbol, delta, price, kind, at_open=False):
        """Book one signed trade on its own contract and one adverse tick and commission per lot."""
        if (
            not np.isfinite(price)
            or price <= 0
            or (self.contracts and self.held_contract != symbol)
        ):
            raise ValueError("Invalid named-contract fill")
        if delta < -self.contracts:
            raise ValueError("A short position is outside this account")
        charged_fee = abs(delta) * self.market.fee[i]
        charged_slip = abs(delta) * MULT * MBT_TICK_USD
        spot = self.spot_at_open(i) if at_open else self.market.spot_mark[i]
        if not np.isfinite(spot):
            raise ValueError("No contemporaneous spot reference for futures attribution")
        # Summed over a flat cycle, these signed flows partition gross futures P&L.
        # The physical BTC benchmark remains at two coins and pays no spot commission.
        self.direction_usd -= delta * MULT * spot
        self.basis_usd -= delta * MULT * (price - spot)
        if delta < 0:
            variation = -delta * MULT * (price - self.cost_basis)
            self.cash_usd += variation
            self.realized_gross_usd += variation
        else:
            self.cost_basis = (self.contracts * self.cost_basis + delta * price) / (
                self.contracts + delta
            )
        self.cash_usd -= charged_fee + charged_slip
        self.fees_usd += charged_fee
        self.slippage_usd += charged_slip
        self.contracts += delta
        self.held_contract = symbol if self.contracts else -1
        if not self.contracts:
            self.cost_basis = 0.0
        self.fill_count += 1
        self.lot_sides += abs(delta)
        self.peak_lots = max(self.peak_lots, self.contracts)
        if self.unlimited_funding:
            self.collateral_at(price)
        if self.detailed:
            timestamp = self.market.tape.index[i] - (
                pd.Timedelta(minutes=1) if at_open else pd.Timedelta(0)
            )
            self.transactions.append(
                dict(
                    time_utc=timestamp,
                    contract=self.market.symbols[symbol],
                    lots=delta,
                    reference_usd=price,
                    spot_ref_usd=spot,
                    phase="open" if at_open else "close",
                    fee_usd=charged_fee,
                    slippage_usd=charged_slip,
                    kind=kind,
                )
            )

    def affordable(self, i, price):
        """Return the whole-lot funding ceiling; an unlimited sleeve uses its registered lot cap."""
        if self.unlimited_funding:
            return self.lot_cap
        variation = self.variation(price)
        nav = self.cash_usd + variation + 2 * self.market.spot_mark[i]
        if not np.isfinite(nav) or nav <= 0:
            return 0
        margin_per_lot = MULT * price * MARGIN
        execution_cost = self.market.fee[i] + MULT * MBT_TICK_USD
        cash_ceiling = (
            self.cash_usd + min(variation, 0.0) - BUFFER * nav + self.contracts * execution_cost
        ) / (margin_per_lot + execution_cost)
        budget_ceiling = BUDGET * nav / margin_per_lot
        return max(0, min(self.lot_cap, math.floor(min(cash_ceiling, budget_ceiling) + 1e-10)))

    def can_roll(self, i, old_open, new_open):
        """Test funding after closing the old contract and incurring both commissions at the open."""
        if self.unlimited_funding:
            return True
        next_commission = self.contracts * (self.market.fee[i] + MULT * MBT_TICK_USD)
        balance = self.cash_usd + self.variation(old_open) - next_commission
        nav = balance + 2 * self.spot_at_open(i)
        required_margin = self.contracts * new_open * MULT * MARGIN
        return (
            nav > 0
            and required_margin <= BUDGET * nav
            and balance - next_commission - required_margin >= BUFFER * nav
        )

    def settle(self, mark):
        """Post the daily CME variation once and rebase the contracts to the clearing mark."""
        variation = self.variation(mark)
        self.cash_usd += variation
        self.realized_gross_usd += variation
        self.cost_basis = mark
