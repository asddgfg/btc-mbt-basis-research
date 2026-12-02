"""Regress the ordering, dormant controls, provenance checks and passive holdout decision."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from btc_mbt.signals.fixed_spot_panels import DevelopmentPanels, FACTORS, MODELS, OPTIONAL
from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from btc_mbt.workflows.strategies.fixed_spot_selection.state import Selection
from btc_mbt.workflows.strategies.fixed_spot_selection.fixed_spot_selection_workflow import SELECTION_GRAPH
from btc_mbt.workflows.strategies.fixed_spot_forward.state import Forward
from btc_mbt.workflows.strategies.fixed_spot_forward.fixed_spot_forward_workflow import FORWARD_GRAPH


def replay(market, alarm, *, cash_usd, hurdle_bp, sizing, detailed, lot_cap, unlimited_funding):
    """A tiny deterministic account makes every stage winner independently checkable."""
    assert cash_usd==0 and lot_cap==20 and unlimited_funding
    gain = float(alarm.sum() + (hurdle_bp==1) + (sizing=="twap10") - 40)
    return dict(summary=dict(net_usd=gain),
                monthly=[dict(month="test", net_usd=gain, entries=1, end_contracts=0)],
                trades=[], fills=[])


def prepared(root):
    """Create the data for one real path through 57 candidate names and six losing controls."""
    idx = pd.date_range("2025-03-01","2025-12-01",freq="MS")
    def arm(n):
        return [i<n for i in range(len(idx))]
    def save(name,cols):
        pd.DataFrame(cols,index=idx.rename("available_at")).to_parquet(root/(name+".parquet"))
    core = {f+"_"+m:arm(0) for f in FACTORS for m in MODELS}
    core.update(CS_ols=arm(2),CS_classical=arm(3),CHL_learned=arm(10))
    save("core_upper",core)
    for stage,prefix,before,after,winner in (
        ("wavelet","none_none",3,4,"haar1"),("scale","haar1_none",4,4,None),
        ("hmm","haar1_none",4,7,"VEA2")):
        cols={c:arm(0) for c in OPTIONAL[stage]}
        cols.update(unrestricted=arm(before),clock=arm(10),shared=arm(10))
        if winner:
            cols[winner]=arm(after)
        save(stage+"_upper_CS_classical_"+prefix,cols)


class FixedSpotWorkflowTests(unittest.TestCase):
    def test_rerank_freeze_holdout_and_tamper(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            prepared(path)
            selection=Selection(None,DevelopmentPanels([path]),path,replay)
            for task in SELECTION_GRAPH.tasks.values():
                task.action(selection)
            frozen=read_json(path/"frozen_additive.json")
            self.assertEqual([d["selected"] for d in frozen["decisions"]],
                             ["CS","classical","1bp_twap10","haar1","unrestricted","VEA2"])
            self.assertEqual((len(selection.rows),len(selection.controls),frozen["deployment"]),(57,6,"passive"))
            dates=list(pd.date_range("2026-01-01","2026-10-01",freq="MS"))
            dates.append(pd.Timestamp("2026-11-20 21:00"))
            mask=path/"forward.parquet"
            pd.DataFrame({"available_at":dates,"alarm":[True]*11}).to_parquet(mask,index=False)
            policy=path/"frozen_additive.json"
            seal=path/"receipt.json"
            write_json(seal,dict(frozen_config_sha256=sha256_file(policy),mask_sha256=sha256_file(mask),minutes=11,alarm_minutes=11))
            forward=Forward(None,policy,mask,seal,policy,path,replay)
            for task in FORWARD_GRAPH.tasks.values():
                task.action(forward)
            month=pd.read_csv(path/"additive_2026_deployed_monthly.csv")
            self.assertEqual(month.net_usd.item(),0)
            self.assertLess(month.active_diagnostic_net_usd.item(),0)
            change=read_json(seal); change["mask_sha256"]="tampered"; write_json(seal,change)
            with self.assertRaisesRegex(ValueError,"changed"):
                FORWARD_GRAPH.tasks["verify_frozen_policy"].action(forward)

    def test_reject_parent_from_another_model(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp); prepared(path)
            file=path/"wavelet_upper_CS_classical_none_none.parquet"
            x=pd.read_parquet(file); x["unrestricted"]=False; x.to_parquet(file)
            ctx=Selection(None,DevelopmentPanels([path]),path,replay)
            with self.assertRaisesRegex(ValueError,"unrestricted parent"):
                for task in SELECTION_GRAPH.tasks.values():
                    task.action(ctx)
