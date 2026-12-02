"""Incremental, long-only MBT account for two fixed BTC. No spot trade is booked."""

import math
import numpy as np
import pandas as pd

from btc_mbt.accounting.ledger import MARGIN
from btc_mbt.execution.overlay_ledger import FuturesLedger
from btc_mbt.execution.overlay_market import MBT_TICK_USD, Market, load_market
from btc_mbt.execution.pricing import MULT

__all__ = ["Market", "load_market", "run_additive"]

FILL_FIELDS = [
    "time_utc",
    "contract",
    "lots",
    "reference_usd",
    "spot_ref_usd",
    "phase",
    "fee_usd",
    "slippage_usd",
    "kind",
]
TRADE_FIELDS = [
    "signal_time",
    "entry_time",
    "exit_time",
    "exit_reason",
    "event",
    "fees_usd",
    "slippage_usd",
    "net_usd",
]


def align_alarm(alarm, clock):
    """Join actual model availability times to CME minutes. Unpredicted minutes stay quiet."""
    if isinstance(alarm, pd.Series):
        if (
            not isinstance(alarm.index, pd.DatetimeIndex)
            or not alarm.index.is_unique
            or alarm.index.hasnans
        ):
            raise ValueError("Expected distinct UTC timestamps for the alarm")
        if not pd.api.types.is_bool_dtype(alarm.dtype) or alarm.isna().any():
            raise ValueError("Supply a boolean model alarm without missing values")
        if alarm.index.tz is not None:
            alarm = alarm.copy(deep=False)
            alarm.index = alarm.index.tz_convert("UTC").tz_localize(None)
        return alarm.reindex(clock, fill_value=False).to_numpy(dtype=bool)
    aligned = np.asarray(alarm)
    if aligned.dtype != np.bool_ or aligned.shape != (len(clock),):
        raise ValueError("Supply a boolean vector matching the physical clock")
    return aligned


def run_additive(
    market,
    alarm,
    cash_usd=0.0,
    *,
    hurdle_bp=0.0,
    sizing="full",
    detailed=True,
    lot_cap=20,
    unlimited_funding=True,
):
    """Replay extra long MBT against two fixed BTC and return incremental futures dollars.

    Each alarm is a right-end UTC timestamp. An admitted excursion freezes its hedge
    ratio and center. ``full`` enters the entire parent target, ``twap10`` advances on
    ten joint executable quotes, and ``spread10`` sizes by displacement from the
    frozen center. Integer contract slices can leave an unfilled resting parent.
    Unlimited funding starts the trading cashflow at zero, allows negative balances,
    and records margin and outside cash needed without changing order size. Results
    contain ``summary``, ``monthly``, ``trades`` and ``fills``. The detailed switch
    controls inclusion of the last two ledgers; monthly marks and totals are always kept.
    """
    if (
        cash_usd < 0
        or not np.isfinite(cash_usd)
        or sizing not in {"full", "spread10", "twap10"}
        or not 1 <= lot_cap <= 20
    ):
        raise ValueError("Invalid sleeve funding, cap or sizing")
    if not math.isfinite(hurdle_bp) or hurdle_bp < 0:
        raise ValueError("The entry hurdle must be a finite nonnegative value in basis points")
    if not isinstance(lot_cap, (int, np.integer)) or isinstance(lot_cap, bool):
        raise ValueError("The MBT lot cap must be an integer")
    if unlimited_funding and cash_usd != 0:
        raise ValueError("Start unlimited funding at zero as a signed trading cashflow account")
    tape = market.tape
    mask = align_alarm(alarm, tape.index)
    qualify = mask & market.eligible & (market.room - market.cost >= hurdle_bp)
    eligible_index = np.flatnonzero(qualify | market.month_ends)
    event = tape.upper_event.to_numpy()
    betas, centers = tape.upper_beta.to_numpy(), tape.upper_center.to_numpy()
    ledger = FuturesLedger(market, float(cash_usd), lot_cap, unlimited_funding, detailed)
    trade_count = rolls = wins = liquidations = exposure = 0
    parent_order, seen = None, set()
    monthly, episodes = [], []
    prev_net = prev_fee = prev_slip = prev_gross = 0.0
    prev_entries = 0
    margin_exit = False
    end = len(tape) - 1

    def close(bar, price, why, at_open=False):
        """Liquidate one named holding and reconcile the cycle at its actual execution time."""
        nonlocal parent_order, wins, margin_exit, liquidations
        ledger.fill(bar, ledger.held_contract, -ledger.contracts, price, why, at_open)
        net = ledger.cash_usd - parent_order["cash"]
        wins += int(net > 0)
        liquidations += int(why == "margin")
        if detailed:
            episodes.append(
                dict(
                    signal_time=tape.index[parent_order["start"]],
                    entry_time=tape.index[parent_order["filled_at"]],
                    exit_time=tape.index[bar]
                    - (pd.Timedelta(minutes=1) if at_open else pd.Timedelta(0)),
                    exit_reason=why,
                    event=int(parent_order["event"]),
                    fees_usd=ledger.fees_usd - parent_order["cost"],
                    slippage_usd=ledger.slippage_usd - parent_order["slip"],
                    net_usd=net,
                )
            )
        parent_order = None
        margin_exit = False

    bar = 0
    while bar <= end:
        # Skip idle minutes only while no holding or resting parent needs observation.
        if parent_order is None and not (qualify[bar] or market.month_ends[bar]):
            cursor = eligible_index.searchsorted(bar)
            if cursor == len(eligible_index):
                break
            bar = int(eligible_index[cursor])
        active_contract = int(market.active[bar])
        minute = market.minutes[bar]
        open_ns = minute - 60_000_000_000
        # Until the first executable child there is no contract to roll and no
        # variation margin. Expired unfilled parent orders cannot cross delivery.
        if (
            parent_order is not None
            and not ledger.contracts
            and (
                active_contract > parent_order["symbol"]
                or minute >= market.cut[parent_order["symbol"]]
                or bar == end
            )
        ):
            parent_order = None
        if parent_order is not None and ledger.contracts:
            old_contract = ledger.held_contract
            old_open = market.opens[old_contract][bar]
            expired = open_ns >= market.cut[old_contract]
            forward = active_contract > old_contract
            if (expired or forward) and not margin_exit:
                next_contract = active_contract if forward else old_contract + 1
                if next_contract < len(market.symbols) and open_ns < market.cut[next_contract]:
                    new_open = market.opens[next_contract][bar]
                    if np.isfinite(old_open) and np.isfinite(new_open):
                        if ledger.can_roll(bar, old_open, new_open):
                            lots_to_roll = ledger.contracts
                            ledger.fill(
                                bar, old_contract, -lots_to_roll, old_open, "roll_close", True
                            )
                            ledger.fill(
                                bar, next_contract, lots_to_roll, new_open, "roll_open", True
                            )
                            parent_order["center"] -= parent_order["beta"] * math.log(
                                new_open / old_open
                            )
                            rolls += 1
                            expired = False
                        else:
                            close(bar, old_open, "unfunded_roll", True)
            if (
                parent_order is not None
                and (expired or margin_exit)
                and np.isfinite(market.opens[ledger.held_contract][bar])
                and np.isfinite(market.spot_open[bar])
            ):
                close(
                    bar,
                    market.opens[ledger.held_contract][bar],
                    "margin" if margin_exit else "delivery",
                    True,
                )
            if parent_order is not None and open_ns >= market.expiry[ledger.held_contract]:
                raise ValueError("Position survived expiry without a named executable exit")
        if parent_order is not None:
            symbol = ledger.held_contract if ledger.contracts else parent_order["symbol"]
            future = market.closes[symbol][bar]
            spot = market.spot[bar]
            if market.decision[bar] and np.isfinite(spot) and np.isfinite(future):
                gap = (
                    math.log(spot)
                    - parent_order["beta"] * math.log(future)
                    - parent_order["center"]
                )
                if gap <= 1e-13 and not margin_exit:
                    if ledger.contracts:
                        close(bar, future, "center")
                    else:
                        parent_order = None
                elif (
                    not margin_exit
                    and sizing != "full"
                    and ledger.contracts < parent_order["goal"]
                    and minute < market.cut[symbol]
                ):
                    # Integer slices advance only on a joint fresh trading observation.
                    parent_order["obs"] += 1
                    if sizing == "spread10":
                        level = min(
                            10, max(0, int(math.floor(5 * gap / parent_order["gap"] + 1e-9)))
                        )
                        scheduled_lots = parent_order["goal"] * level // 10
                    else:
                        scheduled_lots = (
                            parent_order["goal"] * parent_order["obs"] // 10
                            if parent_order["obs"] <= 10
                            else 0
                        )
                    beta = parent_order["beta"]
                    room = 10_000 * gap / (1 + beta)
                    cost = (
                        10_000
                        * beta
                        / ((1 + beta) * future * MULT)
                        * (2 * market.fee[bar] + (2 * MBT_TICK_USD) * MULT)
                    )
                    target_lots = min(scheduled_lots, ledger.affordable(bar, future))
                    if target_lots > ledger.contracts and room - cost >= hurdle_bp:
                        if not ledger.contracts:
                            parent_order["filled_at"] = bar
                            trade_count += 1
                        ledger.fill(
                            bar,
                            symbol,
                            target_lots - ledger.contracts,
                            future,
                            "add" if ledger.contracts else "entry",
                        )
                    if not ledger.contracts and sizing == "twap10" and parent_order["obs"] >= 10:
                        parent_order = None
        if qualify[bar] and bar < end and int(event[bar]) not in seen:
            event_id = int(event[bar])
            # A cost-qualified alarm consumes its excursion even when another order is live.
            seen.add(event_id)
            if parent_order is None:
                future = market.closes[active_contract][bar]
                goal = ledger.affordable(bar, future)
                initial_lots = (
                    goal
                    if sizing == "full"
                    else (goal // 2 if sizing == "spread10" else goal // 10)
                )
                if goal > 0:
                    parent_order = dict(
                        start=bar,
                        event=event_id,
                        symbol=active_contract,
                        obs=1,
                        filled_at=bar if initial_lots else None,
                        beta=betas[bar],
                        center=centers[bar],
                        gap=market.room[bar] * (1 + betas[bar]) / 10000.0,
                        goal=goal,
                        cash=ledger.cash_usd,
                        cost=ledger.fees_usd,
                        slip=ledger.slippage_usd,
                    )
                if initial_lots > 0:
                    trade_count += 1
                    ledger.fill(bar, active_contract, initial_lots, future, "entry")
        if parent_order is not None and ledger.contracts:
            mark = market.marks[ledger.held_contract][bar]
            if not np.isfinite(mark):
                raise ValueError("Missing held-contract MTM")
            vm = ledger.variation(mark)
            # Daily variation is posted to cash once; it cannot also count as an unrealized gain.
            if market.day_ends[bar]:
                ledger.settle(mark)
                vm = 0.0
            if unlimited_funding:
                ledger.collateral_at(mark)
            elif ledger.cash_usd + min(0.0, vm) - ledger.contracts * mark * MULT * MARGIN < 0:
                margin_exit = True
            if bar == end:
                if not np.isfinite(market.closes[ledger.held_contract][bar]):
                    raise ValueError("No named futures trade for final liquidation")
                close(bar, market.closes[ledger.held_contract][bar], "terminal")
        exposure += ledger.contracts
        # Attribute open futures P&L to its clearing month; terminal liquidation is charged above.
        if market.month_ends[bar]:
            vm = (
                ledger.variation(market.marks[ledger.held_contract][bar])
                if ledger.contracts
                else 0.0
            )
            net = ledger.cash_usd + vm - cash_usd
            current_gross = ledger.realized_gross_usd + vm
            monthly.append(
                dict(
                    month=str(market.dates[bar].to_period("M")),
                    gross_usd=current_gross - prev_gross,
                    fees_usd=ledger.fees_usd - prev_fee,
                    slippage_usd=ledger.slippage_usd - prev_slip,
                    net_usd=net - prev_net,
                    entries=trade_count - prev_entries,
                    end_contracts=ledger.contracts,
                    spot_btc=2.0,
                )
            )
            prev_net, prev_fee, prev_slip, prev_gross, prev_entries = (
                net,
                ledger.fees_usd,
                ledger.slippage_usd,
                current_gross,
                trade_count,
            )
        bar += 1
    net = ledger.cash_usd - cash_usd
    if (
        ledger.contracts
        or not math.isclose(
            ledger.realized_gross_usd - ledger.fees_usd - ledger.slippage_usd, net, abs_tol=1e-6
        )
        or not math.isclose(
            ledger.direction_usd + ledger.basis_usd, ledger.realized_gross_usd, abs_tol=1e-6
        )
        or not math.isclose(sum(m["net_usd"] for m in monthly), net, abs_tol=1e-6)
    ):
        raise ValueError("Terminal USD ledger did not reconcile")
    summary = dict(
        net_usd=net,
        gross_usd=ledger.realized_gross_usd,
        direction_gross_usd=ledger.direction_usd,
        basis_gross_usd=ledger.basis_usd,
        fees_usd=ledger.fees_usd,
        slippage_usd=ledger.slippage_usd,
        entries=trade_count,
        fills=ledger.fill_count,
        lot_sides=ledger.lot_sides,
        profitable_cycles=wins,
        rolls=rolls,
        margin_exits=liquidations,
        end_contracts=ledger.contracts,
        peak_contracts=ledger.peak_lots,
        average_contracts=exposure / len(tape),
        initial_cash_usd=cash_usd,
        terminal_cash_usd=ledger.cash_usd,
        base_btc=2.0,
    )
    if unlimited_funding:
        summary.update(
            unlimited_funding=True,
            lot_cap=lot_cap,
            peak_initial_margin_usd=ledger.peak_initial_margin,
            peak_cash_call_usd=ledger.peak_cash_call,
            cumulative_cash_pnl_usd=net,
        )
    return dict(
        summary=summary,
        monthly=pd.DataFrame(monthly),
        trades=pd.DataFrame(episodes, columns=TRADE_FIELDS),
        fills=pd.DataFrame(ledger.transactions, columns=FILL_FIELDS),
    )
