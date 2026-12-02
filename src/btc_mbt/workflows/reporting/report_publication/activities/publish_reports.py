"""Run the publish reports activity."""

from .._artifacts import MONTHLY_CSV, REPORT_FILES, atomic_copy


def publish_reports(ctx):
    """Materialize the checked comparison, policy seals and financial audits for the user."""
    results = ctx.directory / "results"
    results.mkdir(exist_ok=True)
    published = []
    for name in (MONTHLY_CSV, *REPORT_FILES):
        relative = f"results/{name}"
        atomic_copy(ctx.artifact(name), ctx.artifact(relative))
        published.append(relative)
    return published
