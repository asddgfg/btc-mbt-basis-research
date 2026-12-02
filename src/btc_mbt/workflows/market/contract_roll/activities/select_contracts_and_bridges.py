"""Use preceding-session volume and simultaneous roll bridge prints to select contracts."""

from ...utils import native_io
from ...utils.native_io import _books, _parquet


def select_contracts_and_bridges(ctx):
    """Use preceding-session volume and simultaneous roll bridge prints to select contracts."""
    native_io.run_market_activity(ctx, "roll-chain")
    return ["market/roll_chain/chain.parquet", "market/roll_chain/bridges.parquet"]


def roll_chain(study, bitcoin):
    """Build the causal contract map and bridges from the published clock and raw volumes."""
    import pandas as pd
    from btc_mbt.market.contracts import contract_chain
    from btc_mbt.utils.artifacts import read_json

    path = study / "market"
    records = read_json(bitcoin / "combined/contracts.json")["contracts"]
    meta = pd.DataFrame(records).set_index("contract", verify_integrity=True)
    clock = pd.read_parquet(path / "calendar/clock.parquet")
    ends = {
        pd.Timestamp(k): pd.Timestamp(v) for k, v in read_json(path / "calendar/ends.json").items()
    }
    mapping, bridges = contract_chain(meta, _books(study, with_sessions=True), clock, ends)
    _parquet(mapping, path / "roll_chain/chain.parquet")
    _parquet(bridges, path / "roll_chain/bridges.parquet", index=False)
