"""After the freeze, price both first-entry directions independently on the regenerated tape."""

import csv
from pathlib import Path
import sys

RUN = Path(__file__).resolve().parent
WORK = RUN.parent
sys.path.insert(0, str(WORK / "btc_extension_2025"))
from signal_inputs import centers, np, pd


def cost_per_10000(s, f, beta, fee):
    """Return USD round-trip drag on 10,000 gross USD, equal numerically to basis points.

    Replicate both quote grids independently. One MBT contract is 0.1 BTC.
    Before a first active trade the spot taker rate is 60 bp per side under the
    registered turnover schedule (any initial 2025 base purchase has aged out).
    """
    spot_budget = 10000 / (1 + beta)
    contracts = (10000 - spot_budget) / (f * 0.1)
    spot_buy = np.ceil(s * 1.0001 * 100 - 1e-8) / 100
    spot_sell = np.floor(s * 0.9999 * 100 + 1e-8) / 100
    fut_buy = (np.ceil(f / 5 - 1e-8) + 1) * 5
    fut_sell = (np.floor(f / 5 + 1e-8) - 1) * 5
    return spot_budget / s * ((spot_buy + spot_sell) * 0.006 + spot_buy - spot_sell) + contracts * (
        2 * fee + (fut_buy - fut_sell) * 0.1
    )


def main():
    """Require exact monthly populations and close numerical agreement with the former OOS tests."""
    if not (RUN / "arb/frozen_2025.json").exists() or not (RUN / "long/freeze.sha256").exists():
        raise RuntimeError("Both development decisions must exist before the held-out audit")
    cols = [
        "available_at",
        "date",
        "trade_session",
        "can_enter",
        "contract",
        "etf_close",
        "futures_close",
        "beta_prior",
        "block",
    ]
    tape = pd.read_parquet(RUN / "market/physical.parquet", columns=cols)
    evidence = []
    for side, sign in (("arbitrage", -1), ("replacement", 1)):
        e, b, _, room = centers(tape, tape.beta_prior.to_numpy(), sign)
        ix = tape.trade_session & tape.can_enter & (e >= 0) & tape.date.ge("2025-03-01")
        df = tape.loc[ix, ["date", "available_at", "etf_close", "futures_close", "contract"]].copy()
        commission = np.where(df.available_at.lt("2026-07-01"), 2.02, 2.01)
        cost = cost_per_10000(df.etf_close, df.futures_close, b[ix], commission)
        df = df.assign(
            event=e[ix], gross_bp=room[ix], roundtrip_cost_bp=cost, edge_bp=room[ix] - cost
        )
        for m, group in df.groupby(df.date.dt.strftime("%Y-%m")):
            top = group.loc[group.edge_bp.idxmax()]
            evidence.append(
                dict(
                    month=m,
                    side=side,
                    valid_minutes=len(group),
                    excursions=group.event.nunique(),
                    closest_utc=str(top.available_at),
                    contract=top.contract,
                    max_edge_bp=top.edge_bp,
                    gross_at_max_bp=top.gross_bp,
                    roundtrip_at_max_bp=top.roundtrip_cost_bp,
                    above_registered_gate=int(group.edge_bp.ge(1 if sign == -1 else 0).sum()),
                )
            )
    z = pd.DataFrame(evidence)
    out = WORK.parent / "outputs"
    for side, file, col, count in [
        (
            "arbitrage",
            "btc_cv_metrics/stat_lower_gate_by_month.csv",
            "best_net_bp",
            "feasible_minutes",
        ),
        (
            "replacement",
            "btc_forward_2026/upper/entry_checks_by_month.csv",
            "best_unfiltered_net_edge_bp",
            "all_upper_executable_minutes",
        ),
    ]:
        older = pd.read_csv(out / file).set_index("month").sort_index()
        new = z[(z.month >= "2026-01") & (z.side == side)].set_index("month").sort_index()
        assert new.index.equals(older.index)
        np.testing.assert_array_equal(new.valid_minutes, older[count])
        np.testing.assert_allclose(new.max_edge_bp, older[col], atol=1e-8, rtol=0)
    z.to_csv(RUN / "independent_first_entry_costs.csv", index=False)
    print(z.loc[z.groupby([z.month.str[:4], z.side]).max_edge_bp.idxmax()].to_string(index=False))


if __name__ == "__main__":
    main()
