"""Command line interface for registered research steps and monthly P&L reconciliation."""

import argparse
import json
from pathlib import Path
from subprocess import CalledProcessError

from btc_mbt.compat import materialize_sources, project_directory
from btc_mbt.reporting.monthly import reconcile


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
    plan = commands.add_parser(
        "plan", help="Show child workflows and independently restartable activities."
    )
    plan.add_argument(
        "--compact", action="store_true", help="List just the six registered study phases."
    )
    plan.add_argument(
        "--workflow", choices=("research", "download-raw", "clean-data"), default="research"
    )
    plan.add_argument(
        "--workspace", type=Path, help="Registered contract catalog for the raw-download plan."
    )
    plan.add_argument("--source", choices=("archive", "network"), default="archive")
    acquisition = commands.add_parser(
        "download-raw", help="Acquire a resumable, verified raw data bundle."
    )
    acquisition.add_argument("--workspace", type=Path, required=True)
    acquisition.add_argument("--out", type=Path, required=True)
    acquisition.add_argument("--source", choices=("archive", "network"), default="archive")
    acquisition.add_argument(
        "--databento-dir", type=Path, help="Licensed gap-bar export for the network workflow."
    )
    cleaning = commands.add_parser(
        "clean-data", help="Clean an acquired bundle independently of the research archive."
    )
    cleaning.add_argument("--raw-data", type=Path, required=True)
    cleaning.add_argument("--out", type=Path, required=True)
    cleaning.add_argument(
        "--through", help="Optional activity path from plan --workflow clean-data."
    )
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
                "--raw-data", type=Path, help="Verified bundle produced by download-raw."
            )
            cmd.add_argument(
                "--through",
                help="Stop after a phase, child workflow or activity path shown by plan.",
            )
        else:
            cmd.add_argument(
                "--tasks", action="store_true", help="Show individual activity states."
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
            if arg.workflow == "download-raw":
                from btc_mbt.workflows.market import (
                    archive_download_plan,
                )

                if arg.workspace is None:
                    raise ValueError(
                        "The acquisition plan requires --workspace for the contract catalog."
                    )
                print(archive_download_plan(arg.workspace, source=arg.source))
            elif arg.workflow == "clean-data":
                from btc_mbt.workflows.market import CLEANING_GRAPH

                print(CLEANING_GRAPH.outline())
            elif arg.compact:
                from btc_mbt.workflows import STAGES

                print("\n".join(f"{i}. {step}" for i, step in enumerate(STAGES, start=1)))
            else:
                from btc_mbt.workflows.research.research_workflow import RESEARCH_GRAPH

                print(RESEARCH_GRAPH.outline())
        elif arg.command == "download-raw":
            from btc_mbt.workflows.market import acquire_raw_data

            acquire_raw_data(
                arg.workspace, arg.out, source=arg.source, databento_dir=arg.databento_dir
            )
            print(f"Raw data bundle: {arg.out.resolve()}")
        elif arg.command == "clean-data":
            from btc_mbt.workflows.market import clean_raw_data

            print(clean_raw_data(arg.raw_data, arg.out, arg.project_root, through=arg.through))
        elif arg.command == "demo":
            from btc_mbt.example import cost_gate_demo

            print(json.dumps(cost_gate_demo(), indent=2))
        elif arg.command == "prepare-runtime":
            print(materialize_sources(arg.project_root, arg.out))
        elif arg.command == "reconcile":
            result = reconcile(arg.run_dir, arg.reference, arg.out)
            print(f"{len(result['monthly'])} clearing months reconciled in {arg.out.resolve()}")
        else:
            from btc_mbt.workflows import ReplayWorkflow

            flow = ReplayWorkflow(
                arg.workspace,
                arg.run_dir,
                project_root=arg.project_root,
                raw_data=getattr(arg, "raw_data", None),
            )
            status = flow.run(arg.through) if arg.command == "run" else flow.status(tasks=arg.tasks)
            print(json.dumps(status, indent=2))
    except (ValueError, OSError, RuntimeError, CalledProcessError) as error:
        parser().exit(1, f"btc-mbt: {error}\n")
    return 0
