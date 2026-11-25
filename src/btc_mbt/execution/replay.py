"""Chronological BTC–MBT replay using fundable orders and named-contract quotes."""

from pathlib import Path

import numpy as np
import pandas as pd

from btc_mbt.accounting.ledger import CAPITAL, MARGIN
from btc_mbt.accounting.reports import write_account_reports
from .pricing import MULT, coverage


class MinuteReplay:
    """Own the quote clock, financial account and event admission state for one pass."""

    def __init__(self, tape, book, signals, mode, account):
        """Index immutable quotes and align source clocks before processing the first order."""
        t = tape
        self.account = account
        allowed_sides = {
            "pure": (-1,),
            "replacement": (1,),
            "combined": (-1, 1),
            "benchmark95": (),
        }
        self.sides = allowed_sides[mode]
        self.quotes, _, self.deadlines = book
        assert t.available_at.equals(signals.available_at) and len(t) == len(signals)
        self.start = pd.DatetimeIndex(t.interval_start).to_numpy("datetime64[ns]")
        self.end = pd.DatetimeIndex(t.available_at).to_numpy("datetime64[ns]")
        self.date = pd.DatetimeIndex(t.date).to_numpy("datetime64[D]")
        self.end_day = np.r_[self.date[1:] != self.date[:-1], True]
        self.syms = t.contract.astype(str).to_numpy()
        self.active = t.market_open.to_numpy(bool)
        self.close = t.decision_open.to_numpy(bool)
        self.settle = t.settle.to_numpy(bool)
        self.sp = self.quotes["BTC-USD"]
        self.cutoff = {s: np.datetime64(x, "ns") for s, x in self.deadlines.stop_entry_at.items()}
        self.delivery = {s: np.datetime64(x, "ns") for s, x in self.deadlines.start_exit_at.items()}
        order = list(self.deadlines.sort_values("expiry").index)
        self.ranks = {s: j for j, s in enumerate(order)}
        self.next_month = dict(zip(order, order[1:]))
        self.side_columns = {
            sign: tuple(
                signals[side + "_" + c].to_numpy()
                for c in ("signal", "event", "beta", "center", "room_bp")
            )
            for sign, side in ((-1, "lower"), (1, "upper"))
        }
        self.fresh = {
            s: (v["mark_asof"] == self.end) & np.isfinite(v["mark"]) for s, v in self.quotes.items()
        }
        self.seen = set()
        self.alarms = []
        self.days = []
        self.started = False
        self.margin_exit = False
        self.equity = np.full(len(t), CAPITAL)
        self.last_spot = 0.0
        self.last_f = 0.0

    def process_open(self, i, sym):
        """Restore the initial funding, then roll or close any delivery due at this open."""
        if not self.started and self.active[i] and self.sp["open_eligible"][i]:
            self.account.restore(
                pd.Timestamp(self.start[i]), i, self.sp["open"][i], 0.0, "base", False
            )
            self.started = True
        e = self.account.live
        if e is not None:
            held = self.account.symbol
            v = self.quotes[held]
            expired = self.start[i] >= self.delivery[held]
            forward = self.ranks[sym] > self.ranks[held]
            if not self.margin_exit and (forward or expired):
                successor = sym if forward else self.next_month.get(held)
                if (
                    successor in self.quotes
                    and self.start[i] < self.cutoff[successor]
                    and v["open_eligible"][i]
                    and self.quotes[successor]["open_eligible"][i]
                ):
                    if self.account.roll(
                        pd.Timestamp(self.start[i]),
                        i,
                        v["open"][i],
                        self.quotes[successor]["open"][i],
                        successor,
                        "main_switch" if forward else "delivery_roll",
                    ):
                        expired = False
                        v = self.quotes[successor]
            if (
                (expired or self.margin_exit)
                and self.sp["open_eligible"][i]
                and v["open_eligible"][i]
            ):
                self.account.finish(
                    pd.Timestamp(self.start[i]),
                    i,
                    self.sp["open"][i],
                    v["open"][i],
                    "margin" if self.margin_exit else "scheduled_delivery",
                    False,
                )
                self.margin_exit = False
            elif expired and self.start[i] >= np.datetime64(
                self.deadlines.at[held, "expiry"], "ns"
            ):
                raise ValueError(
                    "Open position survived delivery without an executable exit: " + held
                )

    def process_close(self, i):
        """Mark and settle both legs, then check a fresh center exit before an add."""
        if np.isfinite(self.sp["mark"][i]):
            self.last_spot = self.sp["mark"][i]
        e = self.account.live
        if e is not None:
            v = self.quotes[self.account.symbol]
            self.last_f = v["mark"][i]
            assert np.isfinite(self.last_f)
            if self.settle[i] and np.isfinite(v["settlement"][i]):
                # Settlement converts variation to cash and resets the basis so NAV is continuous.
                amt = self.account.q * (self.last_f - self.account.basis) * MULT
                self.account.cash += amt
                self.account.basis = self.last_f
                self.account.variation.append(
                    dict(
                        time=pd.Timestamp(self.end[i]),
                        event_id=e["event_id"],
                        side=e["side"],
                        symbol=self.account.symbol,
                        variation_usd=amt,
                    )
                )
            if self.close[i] and self.fresh["BTC-USD"][i] and self.fresh[self.account.symbol][i]:
                gap = e["direction"] * (
                    np.log(self.last_spot) - e["hedge"] * np.log(self.last_f) - e["center"]
                )
                if (
                    gap <= 1e-13
                    and self.account.free(self.last_f) >= -1e-7
                    and not self.margin_exit
                ):
                    self.account.finish(
                        pd.Timestamp(self.end[i]),
                        i,
                        self.last_spot,
                        self.last_f,
                        "center",
                        True,
                    )
                elif (
                    not self.margin_exit
                    and self.end[i] < self.cutoff[self.account.symbol]
                    and abs(self.account.q) < e["goal"]
                ):
                    level = min(10, max(0, int(np.floor(5 * gap / e["entry_gap"] + 1e-9))))
                    if level * e["goal"] // 10 > abs(self.account.q):
                        ts = pd.Timestamp(self.end[i])
                        room, cost = coverage(
                            self.last_spot,
                            self.last_f,
                            e["hedge"],
                            gap,
                            self.account.fees.spot_rate(ts),
                            self.account.fees.mbt_fee(ts),
                        )
                        if room - cost >= 1.0:
                            self.account.child(ts, i, self.last_spot, self.last_f, level, "add")

    def admit_entries(self, i, sym):
        """Price the first acceptable alarm in each excursion against its funded two-leg order."""
        for sign in self.sides:
            mask, ids, betas, centers, rooms = self.side_columns[sign]
            if not mask[i]:
                continue
            eid = int(ids[i])
            key = (sign, eid)
            # Only a cost-qualified alarm consumes the excursion, including one while occupied.
            if key in self.seen:
                continue
            assert (
                self.started
                and self.close[i]
                and self.fresh["BTC-USD"][i]
                and self.fresh[sym][i]
                and self.end[i] < self.cutoff[sym]
            )
            ts = pd.Timestamp(self.end[i])
            future = self.quotes[sym]["mark"][i]
            beta = betas[i]
            gap = sign * (np.log(self.last_spot) - beta * np.log(future) - centers[i])
            rate = self.account.fees.spot_rate(ts)
            room, cost = coverage(
                self.last_spot, future, beta, gap, rate, self.account.fees.mbt_fee(ts)
            )
            assert abs(room - rooms[i]) < 1e-6
            if room - cost < 1.0:
                continue
            self.seen.add(key)
            side = "upper" if sign > 0 else "lower"
            alarm = dict(
                time=ts,
                side=side,
                event_id=eid,
                market_index=i,
                contract=sym,
                room_bp=room,
                estimated_cost_bp=cost,
                net_edge_bp=room - cost,
                coinbase_rate=rate,
                status="occupied",
            )
            self.alarms.append(alarm)
            if self.account.live is not None:
                continue
            target = self.account.parent(ts, self.last_spot, future, beta, 3 if sign > 0 else 2)
            if not target[4] or abs(target[1]) < 2:
                alarm["status"] = "funding"
                continue
            e = dict(
                event_id=eid,
                side=side,
                direction=sign,
                market_index=i,
                entry_at=ts,
                entry_nav=self.account.nav(self.last_spot, future),
                entry_spot=self.last_spot,
                entry_future=future,
                base_shares=self.account.spot,
                held=sym,
                initial_contract=sym,
                hedge=beta,
                center=centers[i],
                initial_center=centers[i],
                entry_gap=gap,
                goal=int(abs(target[1])),
                adds=0,
                rolls=0,
                peak_contracts=0,
                closed=False,
                fees_usd=0.0,
                slippage_usd=0.0,
                entry_room_bp=room,
                entry_cost_bp=cost,
            )
            self.account.live = e
            if self.account.child(ts, i, self.last_spot, future, 5, "entry"):
                alarm["status"] = "filled"
                self.account.cycles.append(e)
                self.last_f = future
            else:
                self.account.live = None
                alarm["status"] = "funding"

    def mark_account(self, i):
        """Update margin and append a day-end valuation on the clearing date boundary."""
        nav = self.account.nav(self.last_spot, self.last_f)
        self.equity[i] = nav
        if self.account.q and self.account.free(self.last_f) < -1e-7:
            self.margin_exit = True
        if self.end_day[i]:
            self.days.append(
                dict(
                    date=str(self.date[i]),
                    nav=nav,
                    cash=self.account.cash,
                    spot_qty=self.account.spot,
                    mbt_lots=self.account.q,
                    contract=self.account.symbol,
                    spot_mark=self.last_spot,
                    future_mark=self.last_f if self.account.q else np.nan,
                    future_basis=self.account.basis,
                    required_margin=abs(self.account.q) * MULT * self.last_f * MARGIN,
                    available_cash=self.account.free(self.last_f),
                    cumulative_fee_usd=self.account.fees_paid,
                    cumulative_slippage_usd=self.account.slip_paid,
                )
            )

    def run(self, dest, expected_sessions):
        """Execute each clearing minute in order and pass its journals to accounting."""
        for i, sym in enumerate(self.syms):
            self.process_open(i, sym)
            self.process_close(i)
            self.admit_entries(i, sym)
            self.mark_account(i)
        if not self.started:
            raise ValueError("No executable BTC opening quote during the evaluation period")
        if self.account.live is not None:
            e = self.account.live
            e.update(
                exit_reason="open_end",
                mark_nav=self.equity[-1],
                mark_spot=self.last_spot,
            )
            e["active_mtm_usd"] = (
                self.equity[-1]
                - e["entry_nav"]
                - e["base_shares"] * (self.last_spot - e["entry_spot"])
            )

        return write_account_reports(
            self.account,
            self.days,
            self.alarms,
            self.equity,
            dest,
            expected_sessions,
        )


def replay_account(tape, book, signals, mode, account, dest, *, expected_sessions=None):
    """Replay a funded account with the supplied planners, fee history and date convention."""
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    sessions = tape.date.nunique() if expected_sessions is None else expected_sessions
    replay = MinuteReplay(tape, book, signals, mode, account)
    return replay.run(dest, sessions)
