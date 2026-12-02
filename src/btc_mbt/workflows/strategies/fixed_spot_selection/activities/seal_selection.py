"""Seal the complete development traversal and independently rerun the surviving candidate."""
from btc_mbt.utils.artifacts import sha256_file, write_json
from btc_mbt.reporting.fixed_spot_ledgers import csv, save_account


def seal_selection(ctx):
    """Commit the frozen policy only after its detailed ledger matches the prior scoring pass."""
    if len(ctx.rows)!=57 or len(ctx.controls)!=6 or len(ctx.decisions)!=6:
        raise ValueError("Incomplete six-stage candidate traversal")
    result = ctx.account(ctx.alarm,ctx.bp,ctx.method,True)
    best = ctx.decisions[-1]["incremental_usd"]
    if abs(float(result["summary"]["net_usd"])-best)>1e-6:
        raise ValueError("Detailed execution does not reproduce the development choice")
    scores = ctx.output / "additive_development_candidates.csv"
    csv(scores, ctx.rows)
    csv(ctx.output/"additive_matched_clock_controls.csv",ctx.controls)
    deployment = "active" if best>0 else "passive"
    save_account(ctx.output,2025,result,deployment)
    write_json(ctx.output/"frozen_additive.json",dict(
        **ctx.config, type="externally funded additional long MBT, no BTC sale", unlimited_funding=True,
        initial_btc=2, external_usd=None, extra_bp=ctx.bp, sizing=ctx.method, decisions=ctx.decisions,
        deployment=deployment, candidates_sha256=sha256_file(scores),
        development_panel_sha256=ctx.panels.receipts))
    return ["frozen_additive.json"]
