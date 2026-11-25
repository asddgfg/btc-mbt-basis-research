"""State and journals for a single funded spot–futures strategy account."""

import numpy as np

from btc_mbt.execution.pricing import MULT, adverse

CAPITAL = 1_000_000.0
LOT = 1e-8
MARGIN = 0.50
BUDGET = 0.10
BUFFER = 0.005


class FundedLedger:
    """Track funded spot holdings, signed MBT lots, cash, costs and marked strategy cycles."""

    def __init__(self, fees, mode, *, target_planner, entry_planner):
        """Initialize a cash-funded account and empty execution journals for one scenario."""
        self.mode = mode
        self.fees = fees
        self._plan_target = target_planner
        self._plan_entry = entry_planner
        self.cash = CAPITAL
        self.spot = 0.0
        self.q = 0
        self.basis = 0.0
        self.symbol = ""
        self.fills = []
        self.variation = []
        self.cycles = []
        self.rolls = []
        self.live = None
        self.fees_paid = 0.0
        self.slip_paid = 0.0

    def nav(self, s, f):
        """Mark cash, spot inventory and unsettled MBT gains or losses in dollars."""
        return self.cash + self.spot * s + (self.q * (f - self.basis) * MULT if self.q else 0.0)

    def free(self, f):
        """Return cash available after futures margin and any adverse unsettled variation."""
        return (
            self.cash + min(self.q * (f - self.basis) * MULT, 0.0) - abs(self.q) * f * MULT * MARGIN
            if self.q
            else self.cash
        )

    def fill(self, time, i, symbol, qty, ref, kind, at_close):
        """Book a signed spot or MBT fill and attribute its fees and slippage to the active cycle."""
        if qty == 0:
            return
        spot = symbol == "BTC-USD"
        self._validate_order(symbol, qty, ref, spot)
        opposite = adverse(ref, qty > 0, spot)
        px = ref if at_close else opposite
        slip = abs(qty) * abs(opposite - ref) * (1.0 if spot else MULT)
        # Close fills retain the signal price, so charge slippage in cash. At an open,
        # the adverse fill already embeds the same cost.
        explicit = slip if at_close else 0.0
        if spot:
            fee = self.fees.spot_fee(time, abs(qty) * px, record=True)
            self.cash -= qty * px + fee + explicit
            self.spot += qty
        else:
            fee = abs(qty) * self.fees.mbt_fee(time)
            self.cash -= fee + explicit
            self._apply_futures_position(symbol, qty, px)
        self.fees_paid += fee
        self.slip_paid += slip
        entry = self.live
        if entry is not None:
            entry["fees_usd"] += fee
            entry["slippage_usd"] += slip
        self.fills.append(
            dict(
                time=time,
                market_index=i,
                event_id=entry["event_id"] if entry else -1,
                side=entry["side"] if entry else "base",
                leg="spot" if spot else "future",
                symbol=symbol,
                quantity=qty,
                reference=ref,
                fill_price=px,
                phase="close" if at_close else "open",
                kind=kind,
                fee_usd=fee,
                slippage_usd=slip,
                explicit_slippage_usd=explicit,
            )
        )

    def restore(self, ts, i, s, f, kind, at_close):
        """Flatten futures, then restore the mode's cash-only or BTC target allocation."""
        if self.q:
            self.fill(ts, i, self.symbol, -self.q, f, kind, at_close)
        if self.mode == "pure":
            self.fill(ts, i, "BTC-USD", -self.spot, s, kind, at_close)
            return
        rate = self.fees.spot_rate(ts)
        result = self._plan_target(
            1,
            self.cash,
            self.spot,
            0.0,
            0.0,
            0.0,
            s,
            1.0,
            np.nan,
            1.0,
            0.0,
            LOT,
            MULT,
            0.01,
            5.0,
            0.0001,
            1.0,
            rate * 1e6,
            self.fees.mbt_fee(ts),
            1.0,
            MARGIN,
            True,
            np.inf,
            np.inf,
            BUDGET,
            BUFFER,
        )
        assert result[4]
        self.fill(ts, i, "BTC-USD", result[0] - self.spot, s, kind, at_close)

    def parent(self, ts, s, f, b, action):
        """Ask the original planner for the fully funded target before staging child fills."""
        return self._plan_target(
            action,
            self.cash,
            self.spot,
            0.0,
            0.0,
            0.0,
            s,
            f,
            np.nan,
            b,
            0.0,
            LOT,
            MULT,
            0.01,
            5.0,
            0.0001,
            1.0,
            self.fees.spot_rate(ts) * 1e6,
            self.fees.mbt_fee(ts),
            1.0,
            MARGIN,
            True,
            np.inf,
            np.inf,
            BUDGET,
            BUFFER,
        )

    def pure_child_delta(self, ts, s, f, beta, qty_due):
        """Historical cash-only staged policy hedges only the newly added contracts."""
        previous = abs(self.q)
        nav = self.nav(s, f)
        unrealized = self.q * (f - self.basis) * MULT
        rate = self.fees.spot_rate(ts)
        mbt_fee = self.fees.mbt_fee(ts)
        # Search down from the scheduled tranche to the largest whole lot that preserves both buffers.
        for n in range(qty_due - previous, 0, -1):
            shares = np.floor(n * MULT * f / beta / s / LOT) * LOT
            fee = shares * s * rate + n * mbt_fee
            slip = shares * abs(adverse(s, True, True) - s) + n * MULT * abs(
                adverse(f, False, False) - f
            )
            margin = (previous + n) * f * MULT * MARGIN
            available = self.cash - shares * s - fee - slip + min(unrealized, 0.0) - margin
            if margin <= BUDGET * nav + 1e-7 and available >= BUFFER * nav - 1e-7:
                return shares, -n
        return 0.0, 0

    def child(self, ts, i, s, f, level, kind):
        """Fill the affordable increase to a spread level and verify the change in marked NAV."""
        e = self.live
        goal = e["goal"]
        qty_due = level * goal // 10
        if qty_due <= abs(self.q):
            return False
        action = 3 if e["direction"] == 1 else 2
        if self.mode == "pure":
            de, df = self.pure_child_delta(ts, s, f, e["hedge"], qty_due)
            if not df:
                return False
        else:
            plan = self._plan_entry(
                action,
                self.cash,
                self.spot,
                self.q,
                self.basis,
                0.0,
                s,
                f,
                e["hedge"],
                float(goal),
                e["base_shares"],
                e["entry_nav"],
                float(qty_due),
                LOT,
                MULT,
                0.01,
                5.0,
                0.0001,
                1.0,
                self.fees.spot_rate(ts) * 1e6,
                self.fees.mbt_fee(ts),
                1.0,
                MARGIN,
                True,
                np.inf,
                np.inf,
                BUDGET,
                BUFFER,
            )
            if not plan[4]:
                return False
            de, df = plan[0] - self.spot, int(plan[1]) - self.q
        pre = self.nav(s, f)
        fees, slip = self.fees_paid, self.slip_paid
        self.fill(ts, i, "BTC-USD", de, s, kind, True)
        self.fill(ts, i, e["held"], df, f, kind, True)
        assert abs(self.nav(s, f) - pre + (self.fees_paid - fees) + (self.slip_paid - slip)) < 1e-6
        assert self.free(f) >= BUFFER * pre - 1e-5
        if action == 2:
            assert abs(self.q) * f * MULT * MARGIN <= BUDGET * pre + 1e-5
        e["peak_contracts"] = max(e["peak_contracts"], abs(self.q))
        e["adds"] += int(kind == "add")
        return True

    def finish(self, ts, i, s, f, kind, at_close):
        """Close a cycle and remove the entry BTC inventory's price move from its active P&L."""
        e = self.live
        self.restore(ts, i, s, f, kind, at_close)
        e.update(
            exit_at=ts,
            exit_index=i,
            exit_reason=kind,
            closed=True,
            exit_nav=self.nav(s, 0.0),
            exit_spot=s,
            end_shares=self.spot,
        )
        e["active_net_usd"] = (
            e["exit_nav"] - e["entry_nav"] - e["base_shares"] * (s - e["entry_spot"])
        )
        self.live = None

    def roll(self, ts, i, old_ref, new_ref, new, reason):
        """Replace the held contract if funded and rebase the frozen center to the successor."""
        q = self.q
        close_px = adverse(old_ref, q < 0, False)
        new_px = adverse(new_ref, q > 0, False)
        commission = abs(q) * self.fees.mbt_fee(ts)
        after = self.cash + q * (close_px - self.basis) * MULT - 2 * commission
        if (
            after + min(0.0, q * (new_ref - new_px) * MULT) - abs(q) * new_ref * MULT * MARGIN
            < -1e-7
        ):
            return False
        old = self.symbol
        e = self.live
        self.fill(ts, i, old, -q, old_ref, "roll_close", False)
        self.fill(ts, i, new, q, new_ref, "roll_open", False)
        before = e["center"]
        # Preserve the pre-roll log-spread distance when the delivery-month price changes.
        e["center"] -= e["hedge"] * np.log(new_ref / old_ref)
        e["held"] = new
        e["rolls"] += 1
        self.rolls.append(
            dict(
                time=ts,
                event_id=e["event_id"],
                side=e["side"],
                old=old,
                new=new,
                qty=q,
                old_ref=old_ref,
                new_ref=new_ref,
                center_before=before,
                center_after=e["center"],
                reason=reason,
            )
        )
        return True

    def _validate_order(self, symbol, qty, ref, spot):
        """Reject invalid deliveries, non-lot fills or overselling before booking any cost."""
        # Reject inadmissible orders before recording turnover or debiting the cash ledger.
        if not np.isfinite(ref) or ref <= 0 or not np.isfinite(qty):
            raise ValueError("A fill requires a finite quantity and a positive finite reference")
        if spot:
            if self.spot + qty < -LOT / 10:
                raise ValueError("Spot sale exceeds the funded BTC inventory")
        else:
            if int(qty) != qty:
                raise ValueError("MBT fills require whole contract lots")
            if self.q and symbol != self.symbol:
                raise ValueError("Close the held contract before opening a different delivery")
            if qty * self.q < 0 and abs(qty) > abs(self.q):
                raise ValueError("Close the current futures position before reversing direction")

    def _apply_futures_position(self, symbol, qty, px):
        """Realize reductions at the prior basis; weight new lots into the remaining position."""
        if qty * self.q < 0:
            self.cash += (-qty) * (px - self.basis) * MULT
        else:
            self.basis = (self.q * self.basis + qty * px) / (self.q + qty)
        self.q += int(qty)
        self.symbol = symbol if self.q else ""
        if not self.q:
            self.basis = 0.0
