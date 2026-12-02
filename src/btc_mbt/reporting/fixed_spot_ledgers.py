"""Atomic publication of a research candidate and the passive-or-active deployment."""
import pandas as pd

from btc_mbt.utils.artifacts import atomic_text, write_json


def csv(path, rows):
    """Write the complete table without exposing a partially written ledger."""
    with atomic_text(path) as out:
        pd.DataFrame(rows).to_csv(out,index=False)


def save_account(directory, year, result, deployment):
    """Preserve executed active diagnostics and make formal passive P&L explicit per month."""
    prefix = f"additive_{year}_"
    for name in ("monthly","trades","fills"):
        csv(directory/f"{prefix}{name}.csv",result[name])
    write_json(directory/f"{prefix}active_summary.json",result["summary"])
    months = pd.DataFrame(result["monthly"])[["month","net_usd","entries","end_contracts"]].copy()
    months["active_diagnostic_net_usd"] = months.net_usd
    months["deployment"] = deployment
    if deployment=="passive":
        months[["net_usd","entries","end_contracts"]] = 0
    csv(directory/f"{prefix}deployed_monthly.csv",months)
