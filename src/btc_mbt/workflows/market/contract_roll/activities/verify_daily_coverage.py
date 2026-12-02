"""Check whether every active development session contains eligible futures trades."""

from ...utils import native_io
import sys


def verify_daily_coverage(ctx):
    """Check whether every active development session contains eligible futures trades."""
    native_io.run_market_activity(ctx, "audit-coverage")
    return ctx.files("market/engine_r216/coverage/*.csv")


def audit_coverage(study, bitcoin):
    """Run the original independent daily-volume coverage test before any model sees prices."""
    sys.path.insert(0, str(bitcoin))
    from engine_coverage_gate import in_sample_audit

    coverage = in_sample_audit(bitcoin / "combined", study / "market/engine_r216/coverage")
    if coverage.missing_all_eligible_minutes.gt(0).any():
        raise ValueError(
            "One or more active in-sample MBT sessions have no eligible named-contract bars"
        )
