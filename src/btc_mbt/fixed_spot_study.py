"""Run the fixed two-BTC selection and its isolated frozen forward replay from local inputs."""
import argparse
from pathlib import Path

from btc_mbt.signals.fixed_spot_panels import DevelopmentPanels
from btc_mbt.workflows.strategies.fixed_spot_selection.state import Selection
from btc_mbt.workflows.strategies.fixed_spot_forward.state import Forward
from btc_mbt.workflows.strategies.fixed_spot_selection.fixed_spot_selection_workflow import SELECTION_GRAPH
from btc_mbt.workflows.strategies.fixed_spot_forward.fixed_spot_forward_workflow import FORWARD_GRAPH


def parser():
    """Expose yearly paths as user arguments instead of assuming a private workspace."""
    p = argparse.ArgumentParser(description=__doc__)
    child = p.add_subparsers(dest="stage",required=True)
    select = child.add_parser("select",help="Reselect all 57 development candidates on 2025")
    select.add_argument("--panels",type=Path,action="append",required=True,help="Calibrated development panels; repeat for additional folders")
    forward = child.add_parser("forward",help="Apply the frozen policy to January–November 2026")
    forward.add_argument("--selection",type=Path,required=True,help="The selection's frozen_additive.json")
    forward.add_argument("--alarm",type=Path,required=True,help="Boolean frozen upper alarm parquet")
    forward.add_argument("--alarm-receipt",type=Path,required=True,help="Hash, row count and frozen-policy receipt bound to the alarm")
    forward.add_argument("--alarm-policy",type=Path,help="Original policy file bound in the alarm receipt; defaults to --selection")
    for cmd in (select,forward):
        cmd.add_argument("--execution-tape",required=True,type=Path)
        cmd.add_argument("--physical-minutes",required=True,type=Path)
        cmd.add_argument("--contracts",required=True,type=Path)
        cmd.add_argument("--bars-dir",required=True,type=Path)
        cmd.add_argument("--out",required=True,type=Path)
    return p


def main(argv=None):
    """Execute the named workflow's activities in dependency order with no provider calls."""
    args = parser().parse_args(argv)
    from btc_mbt.execution.fixed_spot_overlay import load_market, run_additive
    market = load_market(year=2025 if args.stage=="select" else 2026,
                         execution_tape=args.execution_tape,physical_minutes=args.physical_minutes,
                         contracts_file=args.contracts,bars_dir=args.bars_dir)
    if args.stage=="select":
        graph = SELECTION_GRAPH
        context = Selection(market,DevelopmentPanels(args.panels),args.out,run_additive)
    else:
        graph = FORWARD_GRAPH
        context = Forward(market,args.selection,args.alarm,args.alarm_receipt,
                          args.alarm_policy or args.selection,args.out,run_additive)
    for name, activity in graph.tasks.items():
        activity.action(context)
        print(f"{graph.root.name}/{name} complete",flush=True)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
