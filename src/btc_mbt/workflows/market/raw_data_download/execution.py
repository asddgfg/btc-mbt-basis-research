"""Execute or resume the raw market-data acquisition graph in a local directory."""

from dataclasses import dataclass, field
import os
from pathlib import Path

from btc_mbt.utils.artifacts import read_json, sha256_file, write_json
from btc_mbt.workflows.definition import WorkflowGraph
from ..utils import registered_coverage
from ..utils.raw_inventory import (
    BTC,
    MANIFEST,
    SCHEMA,
    contract_directory,
    expected_partitions,
    months,
    verify_raw_bundle,
)
from .http_client import ProviderClient
from .raw_data_download_workflow import download_definition


@dataclass
class DownloadContext:
    """Bind all activity IO to separate licensed inputs, provider caches and bundle output."""

    registered: Path
    output: Path
    source: str
    supplement: Path
    contracts: dict
    windows: dict
    client: ProviderClient
    completed: dict = field(default_factory=dict)
    observations: dict = field(default_factory=dict)


def archive_download_plan(workspace: Path, *, source="archive") -> str:
    """Describe the exact dated and named partitions available for this research universe."""
    base = Path(workspace).resolve(strict=True) / BTC
    graph = download_definition(expected_partitions(base), source)
    return WorkflowGraph(graph).outline()


def _resume_partition(ctx, task_id):
    """Rehydrate a finished partition only if its output still matches its own checkpoint."""
    checkpoint = ctx.output / ".checkpoints" / (task_id + ".json")
    if not checkpoint.exists():
        return False
    rec = read_json(checkpoint)
    if rec.get("task") != task_id or not rec.get("files"):
        raise ValueError(f"Invalid acquisition checkpoint: {task_id}")
    for name, digest in rec["files"].items():
        path = (ctx.output / name).resolve(strict=True)
        if not path.is_relative_to(ctx.output) or sha256_file(path) != digest:
            raise ValueError(f"Raw acquisition checkpoint changed: {name}")
    ctx.completed.update(rec["files"])
    ctx.observations.update(rec["observations"])
    return True


def acquire_raw_data(workspace: Path, out: Path, *, source="archive", databento_dir=None):
    """Execute or resume provider partitions and return the verified bundle's manifest path."""
    from btc_mbt.workflows.workspace import exclusive_run

    registered = (Path(workspace) / BTC).resolve(strict=True)
    output = Path(out).resolve()
    supplement = (
        (Path(databento_dir) if databento_dir else registered / "combined") / "bars"
    ).resolve()
    if source == "archive" and databento_dir is not None:
        raise ValueError("--databento-dir applies to network acquisition only")
    if (
        output == registered
        or output.is_relative_to(registered)
        or registered.is_relative_to(output)
    ):
        raise ValueError("The bundle output must be separate from the registered market data")
    if (
        output == supplement
        or output.is_relative_to(supplement)
        or supplement.is_relative_to(output)
    ):
        raise ValueError("The bundle output must be separate from the licensed Databento input")
    groups = expected_partitions(registered)
    graph = download_definition(groups, source)
    key = os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")
    reference_names = (
        [p for p in groups["metadata"] if p.name != "coverage.json"]
        if source == "network"
        else [p for group in groups.values() for p in group]
    )
    inputs = {p.as_posix(): sha256_file(registered / p) for p in reference_names}
    config = {"schema": SCHEMA, "source": source, "input_sha256": inputs}
    if source == "network":
        gap_files = [
            p
            for p in groups["mbt"]
            if registered_coverage.MBT_COVERAGE[p.name.removesuffix(".csv.gz")][2]
        ]
        config["supplement_sha256"] = {p.name: sha256_file(supplement / p.name) for p in gap_files}
    context = DownloadContext(
        registered,
        output,
        source,
        supplement,
        {r["contract"]: r for r in contract_directory(registered)},
        {f"{lo:%Y-%m}": (lo, hi) for lo, hi in months()},
        ProviderClient(key),
    )
    output.mkdir(parents=True, exist_ok=True)
    with exclusive_run(output):
        identity = output / ".acquisition.json"
        if identity.is_file():
            if read_json(identity) != config:
                raise ValueError(
                    "The source, licensed inputs or contract universe changed; use another bundle directory"
                )
        else:
            if any(p.name != ".workflow.lock" for p in output.iterdir()):
                raise FileExistsError(
                    "Use an empty or previously initialized acquisition directory"
                )
            write_json(identity, config)
        if (output / MANIFEST).exists():
            verify_raw_bundle(output)
            return output / MANIFEST
        if source == "network" and not key:
            raise ValueError(
                "MASSIVE_API_KEY or POLYGON_API_KEY is required for network acquisition"
            )
        for path, node in WorkflowGraph(graph).tasks.items():
            task_id = "--".join((graph.name, *path.split("/")))
            if node.name != "seal_bundle" and _resume_partition(context, task_id):
                continue
            files = node.action(context)
            if node.name != "seal_bundle":
                hashes = {name: sha256_file(output / name) for name in files}
                for name, digest in hashes.items():
                    if name in inputs and inputs[name] != digest:
                        raise ValueError(f"Registered source changed during acquisition: {name}")
                observations = {name: context.observations[name] for name in files}
                write_json(
                    output / ".checkpoints" / (task_id + ".json"),
                    {"task": task_id, "files": hashes, "observations": observations},
                )
                context.completed.update(hashes)
    return output / MANIFEST
