"""Prove whether an original or improved MBT recipe could be fitted on the requested 2025 IS."""

from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = PROJECT / "outputs/btc_mbt_2025_2026"
SOURCE = PROJECT / "outputs/combo_research"


def daily_volumes():
    """Read contract-level daily volume as independent evidence that an MBT session was active."""
    paths = list((SOURCE / "history/source/contracts").glob("BA*.json"))
    paths += list((SOURCE / "asof_btc/contracts").glob("BA*.json"))
    pieces = []
    for path in sorted(paths):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        daily = pd.DataFrame(data["bars"])[["tradingDay", "volume"]]
        daily["contract"] = "MBT" + data["symbol"][2:]
        pieces.append(daily)
    frame = pd.concat(pieces).drop_duplicates(["tradingDay", "contract"], keep="last")
    volume = frame.pivot(index="tradingDay", columns="contract", values="volume")
    return volume.sort_index()


def in_sample_audit(massive, target):
    """Compare 2025 contract-minute coverage with daily evidence for the eligible
    near-month contracts.
    """
    target.mkdir(exist_ok=True, parents=True)
    summary = json.loads((massive / "contracts.json").read_text(encoding="utf-8-sig"))
    catalog = (
        pd.DataFrame(summary["contracts"])
        .set_index("contract")
        .sort_values("last_trade_date")
    )
    dates = daily_volumes()
    dates = dates.loc["2025-01-01":"2025-12-31"]
    observations, sessions = {}, []
    for day, volume in dates.iterrows():
        pool = catalog[
            (catalog.first_trade_date <= day) & (catalog.last_trade_date > day)
        ].index[:2]
        active = volume.reindex(pool).fillna(0)
        if not active.gt(0).any():
            continue
        for c in pool:
            if c in observations:
                continue
            path = massive / "bars" / (c + ".csv.gz")
            if not path.exists():
                raise FileNotFoundError("Catalog collection pending for " + str(c))
            observed = pd.read_csv(path, usecols=["time", "volume"])
            stamps = pd.to_datetime(
                observed.loc[observed.volume.gt(0), "time"], utc=True
            )
            # 2025 predates CME's 24/7 transition. Positive daily reference volume
            # establishes market activity independently of the Massive bar response.
            local = stamps.dt.tz_convert("America/Chicago")
            ordinary = local.dt.tz_localize(None).dt.normalize() + pd.to_timedelta(
                local.dt.hour.ge(17).astype(int), unit="D"
            )
            observations[c] = ordinary.dt.strftime("%Y-%m-%d").value_counts()
        sessions.append(
            dict(
                clearing_date=day,
                eligible_contracts=",".join(pool),
                daily_volume_contracts=int(active.sum()),
                massive_contract_minutes=sum(
                    int(observations[c].get(day, 0)) for c in pool
                ),
            )
        )
    sessions = pd.DataFrame(sessions)
    sessions.to_csv(
        target / "is_active_session_check.csv", index=False, encoding="utf-8-sig"
    )
    rows = []
    for m, f in sessions.groupby(sessions.clearing_date.str[:7]):
        rows.append(
            dict(
                month=m,
                sessions_with_positive_eligible_daily_volume=len(f),
                sessions_with_mbt_minute=int(f.massive_contract_minutes.gt(0).sum()),
                missing_all_eligible_minutes=int(
                    f.massive_contract_minutes.eq(0).sum()
                ),
                eligible_reference_volume=int(f.daily_volume_contracts.sum()),
                massive_contract_minutes=int(f.massive_contract_minutes.sum()),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(
        target / "is_active_session_months.csv", index=False, encoding="utf-8-sig"
    )
    return out


def warmup_audit(folder, target):
    """Summarize whether the pre-development sessions supply sufficient observed warm-up data."""
    target.mkdir(exist_ok=True, parents=True)
    rows = []
    for minutes in (1, 5, 15):
        for path in sorted(
            (folder / (str(minutes) + "m") / "BTC").glob("*/complete.json")
        ):
            root = path.parent
            receipt = json.loads(path.read_text(encoding="utf-8-sig"))
            common = pd.read_parquet(root / "common.parquet")
            market = pd.read_parquet(root / "market.parquet")
            assert len(receipt["cases"]) == 9 and common.interval_start.equals(
                market.interval_start
            )
            valid = common.common_valid
            for c in receipt["cases"]:
                model = pd.read_parquet(
                    root / (c + ".parquet"), columns=["native_common_valid"]
                )
                assert not (valid & ~model.native_common_valid).any()
            rows.append(
                dict(
                    frequency_minutes=minutes,
                    utc_month=root.name,
                    registered_liquidity_candidates=len(receipt["cases"]),
                    clock_rows=len(common),
                    joint_signal_rows=int(market.joint_observed.sum()),
                    common_feature_valid_rows=int(valid.sum()),
                    observed_trading_sessions=int(
                        market.loc[market.joint_observed, "session_end_date"].nunique()
                    ),
                    common_feature_valid_sessions=int(
                        market.loc[valid, "session_end_date"].nunique()
                    ),
                )
            )
    if rows:
        pd.DataFrame(rows).to_csv(
            target / "warmup_feature_check.csv", index=False, encoding="utf-8-sig"
        )
    return rows


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--massive", type=Path, default=HERE / "massive")
    arg.add_argument("--features", type=Path, default=HERE / "engine_preview/features")
    arg.add_argument("--out", type=Path, default=OUT)
    a = arg.parse_args()
    monthly = in_sample_audit(a.massive, a.out)
    print(monthly.to_string(index=False))
    print(warmup_audit(a.features, a.out))
