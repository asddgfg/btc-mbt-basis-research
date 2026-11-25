"""Reconcile the newly generated orders and monthly returns against the original ledger."""

import shutil


def reconcile(ctx):
    """Publish monthly dollar differences, run provenance and order comparisons into this run."""
    for script in ("long/check_comparison.py", "cost_audit.py", "fill_audit.py", "compare.py"):
        ctx.worker(script)
    results = ctx.directory / "results"
    results.mkdir(exist_ok=True)
    published = []
    for src in (
        ctx.runtime / "outputs/btc_mbt_full_rerun_20261125/monthly_comparison.csv",
        ctx.study / "comparison.json",
        ctx.study / "fill_reconciliation.json",
        ctx.study / "independent_first_entry_costs.csv",
        ctx.study / "frozen_policies.json",
    ):
        target = results / src.name
        pending = target.with_suffix(".partial")
        shutil.copyfile(src, pending)
        pending.replace(target)
        published.append(f"results/{target.name}")
    return ["comparison.json", "fill_reconciliation.json", "long/completed.json", *published]
