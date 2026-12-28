"""CLI entry point for batch ML drift and data quality monitoring."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from config import DriftTrackerConfig
from src.models import DriftReport
from src.pipeline import DriftTracker
from src.utils import generate_demo_datasets, load_csv_pair

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_REFERENCE = DEFAULT_DATA_DIR / "reference.csv"
DEFAULT_CURRENT = DEFAULT_DATA_DIR / "production_drifted.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch ML observability tool tracking feature, prediction, and data-quality drift."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Path to reference CSV file (defaults to bundled data/reference.csv).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        default=None,
        help="Path to current production CSV file (defaults to bundled data/production_drifted.csv).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run using freshly generated synthetic demo datasets (or bundled demo CSVs).",
    )
    parser.add_argument(
        "--prediction-col",
        default="prediction",
        help="Column name for discrete/continuous model predictions (if present).",
    )
    parser.add_argument(
        "--proba-col",
        default="pred_proba",
        help="Column name for predicted probabilities/scores (if present).",
    )
    parser.add_argument(
        "--target-col",
        default="target",
        help="Optional ground-truth label column excluded from feature drift checks.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the full structured DriftReport as JSON.",
    )
    parser.add_argument(
        "--output-markdown",
        type=Path,
        default=None,
        help="Optional path to write the Markdown summary report.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional path to write a one-row-per-check CSV summary.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            'Optional JSON file of threshold overrides (e.g. {"psi_alert": 0.3}). '
            "Omitted keys keep their defaults; unknown keys are rejected."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when generating synthetic demo data.",
    )
    parser.add_argument(
        "--fail-on",
        choices=["none", "alert", "warn"],
        default="none",
        help=(
            "Exit non-zero to gate a pipeline: 'alert' fails on ALERT findings, "
            "'warn' also fails on WARN findings. Default 'none' always exits 0."
        ),
    )
    return parser


def exit_code_for(report: DriftReport, fail_on: str) -> int:
    """Map a drift report to a process exit code under the chosen gate.

    Returns 0 when the gate is satisfied and 1 when the run should fail the
    calling pipeline. ``fail_on`` must be one of ``none``, ``alert``, or
    ``warn``; unknown values raise ``ValueError`` so a typo cannot silently
    disable gating.
    """
    if fail_on not in {"none", "alert", "warn"}:
        raise ValueError(f"fail_on must be one of 'none', 'alert', 'warn'; got {fail_on!r}")
    if fail_on == "none":
        return 0

    status = report.overall_status
    if fail_on == "alert":
        return 1 if status == "ALERT" else 0
    return 1 if status in {"ALERT", "WARN"} else 0


logger = logging.getLogger("drift_tracker")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config is not None:
        try:
            config = DriftTrackerConfig.from_json_file(args.config)
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --config {args.config}: {exc}")
    else:
        config = DriftTrackerConfig()

    if args.demo:
        ref_df, cur_df = generate_demo_datasets(seed=args.seed)
    else:
        try:
            if args.reference is not None or args.current is not None:
                if args.reference is None or args.current is None:
                    parser.error("--reference and --current must both be provided together")
                ref_df, cur_df = load_csv_pair(args.reference, args.current)
            elif DEFAULT_REFERENCE.exists() and DEFAULT_CURRENT.exists():
                ref_df, cur_df = load_csv_pair(DEFAULT_REFERENCE, DEFAULT_CURRENT)
            else:
                ref_df, cur_df = generate_demo_datasets(seed=args.seed)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))

    tracker = DriftTracker(
        config=config,
        prediction_col=args.prediction_col,
        proba_col=args.proba_col,
        target_col=args.target_col,
    )
    report = tracker.compare(ref_df, cur_df)

    markdown = report.to_markdown()
    print(markdown)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(report.to_json() + "\n", encoding="utf-8")
        print(f"\nSaved JSON report to {args.output_json}")

    if args.output_markdown is not None:
        args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.output_markdown.write_text(markdown + "\n", encoding="utf-8")
        print(f"Saved Markdown report to {args.output_markdown}")

    if args.output_csv is not None:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        args.output_csv.write_text(report.to_summary_csv(), encoding="utf-8")
        print(f"Saved CSV summary to {args.output_csv}")

    return exit_code_for(report, args.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())
