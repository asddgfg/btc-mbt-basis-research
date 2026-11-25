"""Check whether any upper BTC displacement can pay for the first replacement."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "btc_extension_2025"))
from long_account import coverage, pd
from fees import Fees


def study():
    """Screen executable replacement excursions against the prospective round-trip hurdle."""
    tape = pd.read_parquet(HERE.parent / "btc_extension_2025/signals.parquet")
    mask = tape.date.ge("2025-03-01") & tape.can_enter & tape.upper_event.ge(0)
    t = tape.loc[mask].copy()
    b = t.upper_beta
    fees = Fees("primary")
    base = pd.read_csv(
        HERE.parents[1] / "outputs/btc_extension_2025/long/primary/fills.csv"
    ).iloc[0]
    fees.record_spot(base.time, abs(base.quantity * base.fill_price))
    rates = t.available_at.map(fees.spot_rate)
    assert (rates == 0.006).all()
    _, cost = coverage(
        t.spot, t.future, b, t.upper_room_bp * (1 + b) / 10000, rates, 2.02
    )
    t["projected_cost_bp"] = cost
    t["net_edge_bp"] = t.upper_room_bp - cost
    fields = [
        "available_at",
        "contract",
        "spot",
        "future",
        "upper_beta",
        "upper_event",
        "upper_room_bp",
        "projected_cost_bp",
        "net_edge_bp",
    ]
    out = HERE.parents[1] / "outputs/btc_reselect_2025"
    out.mkdir(parents=True, exist_ok=True)
    t.loc[t.groupby(t.date.dt.month).net_edge_bp.idxmax(), fields].to_csv(
        out / "best_possible_entry_by_month.csv", index=False
    )
    print(t.nlargest(5, "net_edge_bp")[fields].to_string(index=False))
    print(
        "upper minutes",
        len(t),
        "events",
        t.upper_event.nunique(),
        "nonnegative",
        sum(t.net_edge_bp >= 0),
        "at least 1bp",
        sum(t.net_edge_bp >= 1),
    )


if __name__ == "__main__":
    study()
