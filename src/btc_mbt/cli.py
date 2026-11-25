"""Command line interface for registered research steps and monthly P&L reconciliation."""

import argparse
import json
from pathlib import Path

from btc_mbt.compat import materialize_sources, project_directory
from btc_mbt.reporting.monthly import reconcile
from btc_mbt.workflows import ReplayWorkflow, STAGES


def parser() -> argparse.ArgumentParser:
    """Give each operation its own required paths so reporting does not need a model runtime."""
    result = argparse.ArgumentParser(prog="btc-mbt", description=__doc__)
    result.add_argument(
        "--project-root",
        type=Path,
        default=project_directory(),
        help="Checkout containing research/runtime_map.json (defaults to the installed data or editable checkout).",
    )
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "demo", help="Screen synthetic spread quotes and reconcile one fixed-lot trade."
    )
    commands.add_parser("plan", help="Print the study stages in execution order.")
    for name in ("run", "status"):
        cmd = commands.add_parser(name, help="Execute or inspect an isolated registered study.")
        cmd.add_argument(
            "--workspace",
            type=Path,
            required=True,
            help="Root of the existing licensed research inputs.",
        )
        cmd.add_argument(
            "--run-dir",
            type=Path,
            required=True,
            help="New or previously initialized private run directory.",
        )
        if name == "run":
            cmd.add_argument(
                "--through",
                choices=STAGES,
                help="Stop after this stage; default: end of the study.",
            )
    compare = commands.add_parser(
        "reconcile", help="Compare existing sealed monthly ledgers without fitting models."
    )
    compare.add_argument(
        "--run-dir", type=Path, required=True, help="Native result directory with arb/ and long/."
    )
    compare.add_argument(
        "--reference", type=Path, required=True, help="Archived outputs directory."
    )
    compare.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for comparison.json and monthly_comparison.csv.",
    )
    compat = commands.add_parser(
        "prepare-runtime", help="Restore the old import layout plus the current editable workers."
    )
    compat.add_argument("--out", type=Path, required=True, help="A new or empty source directory.")
    return result


def main(argv=None) -> int:
    """Dispatch a single explicit command and report actionable filesystem or input failures."""
    arg = parser().parse_args(argv)
    try:
        if arg.command == "plan":
            print("\n".join(f"{i}. {step}" for i, step in enumerate(STAGES, start=1)))
        elif arg.command == "demo":
            from btc_mbt.example import cost_gate_demo

            print(json.dumps(cost_gate_demo(), indent=2))
        elif arg.command == "prepare-runtime":
            print(materialize_sources(arg.project_root, arg.out))
        elif arg.command == "reconcile":
            result = reconcile(arg.run_dir, arg.reference, arg.out)
            print(f"{len(result['monthly'])} clearing months reconciled in {arg.out.resolve()}")
        else:
            flow = ReplayWorkflow(arg.workspace, arg.run_dir, project_root=arg.project_root)
            status = flow.run(arg.through) if arg.command == "run" else flow.status()
            print(json.dumps(status, indent=2))
    except (ValueError, OSError) as error:
        parser().exit(1, f"btc-mbt: {error}\n")
    return 0
