"""Structured drift report dataclasses with JSON, Markdown, and CSV serialization."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass, field
from typing import Any

from src.metrics import Severity


@dataclass
class NumericDriftResult:
    """Feature-level statistical drift metrics for a numeric column."""

    column: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    js_divergence: float
    ref_mean: float | None
    cur_mean: float | None
    ref_std: float | None
    cur_std: float | None
    status: Severity


@dataclass
class CategoricalDriftResult:
    """Feature-level distribution shift and unseen category report."""

    column: str
    js_divergence: float
    new_categories: list[str]
    unseen_rate: float
    ref_frequencies: dict[str, float]
    cur_frequencies: dict[str, float]
    status: Severity


@dataclass
class PredictionDriftResult:
    """Drift metrics comparing reference vs. current model predictions/probabilities."""

    column: str
    kind: str  # "probability" | "class" | "continuous"
    psi: float
    ks_statistic: float
    ks_pvalue: float
    js_divergence: float
    new_classes: list[str]
    ref_mean: float | None
    cur_mean: float | None
    status: Severity


@dataclass
class DataQualityColumnResult:
    """Null-rate delta and out-of-range diagnostics for a shared column."""

    column: str
    is_numeric: bool
    ref_null_rate: float
    cur_null_rate: float
    null_rate_delta: float
    ref_min: float | None
    ref_max: float | None
    below_min_count: int
    above_max_count: int
    out_of_range_count: int
    out_of_range_rate: float
    status: Severity


@dataclass
class SchemaCheckResult:
    """Schema validation summary comparing reference and current columns."""

    missing_columns: list[str]
    extra_columns: list[str]
    shared_columns: list[str]
    dtype_mismatches: dict[str, tuple[str, str]]
    status: Severity


@dataclass
class DriftReport:
    """Top-level batch observability report serializable to JSON and Markdown."""

    reference_rows: int
    current_rows: int
    overall_status: Severity
    schema: SchemaCheckResult
    numeric_features: list[NumericDriftResult] = field(default_factory=list)
    categorical_features: list[CategoricalDriftResult] = field(default_factory=list)
    predictions: list[PredictionDriftResult] = field(default_factory=list)
    data_quality: list[DataQualityColumnResult] = field(default_factory=list)
    alerts: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_summary_csv(self) -> str:
        """Flatten every check into one CSV row per result for spreadsheet use."""
        fields = [
            "category",
            "column",
            "status",
            "kind",
            "psi",
            "ks_statistic",
            "ks_pvalue",
            "js_divergence",
            "unseen_rate",
            "ref_null_rate",
            "cur_null_rate",
            "null_rate_delta",
            "out_of_range_rate",
            "notes",
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerow(
            {
                "category": "schema",
                "column": "-",
                "status": self.schema.status,
                "notes": (
                    f"missing={';'.join(self.schema.missing_columns) or '-'};"
                    f"extra={';'.join(self.schema.extra_columns) or '-'};"
                    f"dtype_mismatches={len(self.schema.dtype_mismatches)}"
                ),
            }
        )
        for r in self.numeric_features:
            writer.writerow(
                {
                    "category": "numeric",
                    "column": r.column,
                    "status": r.status,
                    "psi": r.psi,
                    "ks_statistic": r.ks_statistic,
                    "ks_pvalue": r.ks_pvalue,
                    "js_divergence": r.js_divergence,
                }
            )
        for cat_r in self.categorical_features:
            writer.writerow(
                {
                    "category": "categorical",
                    "column": cat_r.column,
                    "status": cat_r.status,
                    "js_divergence": cat_r.js_divergence,
                    "unseen_rate": cat_r.unseen_rate,
                    "notes": f"new_categories={'|'.join(cat_r.new_categories)}"
                    if cat_r.new_categories
                    else "",
                }
            )
        for pred_r in self.predictions:
            writer.writerow(
                {
                    "category": "prediction",
                    "column": pred_r.column,
                    "status": pred_r.status,
                    "kind": pred_r.kind,
                    "psi": pred_r.psi,
                    "ks_statistic": pred_r.ks_statistic,
                    "ks_pvalue": pred_r.ks_pvalue,
                    "js_divergence": pred_r.js_divergence,
                    "notes": f"new_classes={'|'.join(pred_r.new_classes)}"
                    if pred_r.new_classes
                    else "",
                }
            )
        for dq_r in self.data_quality:
            writer.writerow(
                {
                    "category": "data_quality",
                    "column": dq_r.column,
                    "status": dq_r.status,
                    "ref_null_rate": dq_r.ref_null_rate,
                    "cur_null_rate": dq_r.cur_null_rate,
                    "null_rate_delta": dq_r.null_rate_delta,
                    "out_of_range_rate": dq_r.out_of_range_rate,
                }
            )
        return buf.getvalue()

    def to_dict(self) -> dict[str, Any]:
        """Convert the full report into a plain JSON-serializable dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize the drift report to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Render a structured Markdown summary report with tables."""
        lines: list[str] = [
            "# Drift Tracker Observability Report",
            "",
            f"- **Overall Status:** `{self.overall_status}`",
            f"- **Reference Rows:** {self.reference_rows} | **Current Rows:** {self.current_rows}",
            f"- **Schema Status:** `{self.schema.status}` "
            f"(missing: {len(self.schema.missing_columns)}, extra: {len(self.schema.extra_columns)})",
        ]

        if self.schema.missing_columns:
            lines.append(f"- **Missing Columns:** {', '.join(self.schema.missing_columns)}")
        if self.schema.extra_columns:
            lines.append(f"- **Extra Columns:** {', '.join(self.schema.extra_columns)}")

        if self.numeric_features:
            lines.extend(
                [
                    "",
                    "## Numeric Feature Drift",
                    "",
                    "| Feature | PSI | KS Stat | KS p-value | JS Div | Ref Mean | Cur Mean | Status |",
                    "|---|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for item in self.numeric_features:
                ref_m = f"{item.ref_mean:.4f}" if item.ref_mean is not None else "n/a"
                cur_m = f"{item.cur_mean:.4f}" if item.cur_mean is not None else "n/a"
                lines.append(
                    f"| `{item.column}` | {item.psi:.4f} | {item.ks_statistic:.4f} | "
                    f"{item.ks_pvalue:.4g} | {item.js_divergence:.4f} | {ref_m} | {cur_m} | **{item.status}** |"
                )

        if self.categorical_features:
            lines.extend(
                [
                    "",
                    "## Categorical Feature Drift",
                    "",
                    "| Feature | JS Div | Unseen Categories | Unseen Rate | Status |",
                    "|---|---:|---|---:|---|",
                ]
            )
            for cat_item in self.categorical_features:
                unseen = ", ".join(cat_item.new_categories) if cat_item.new_categories else "none"
                lines.append(
                    f"| `{cat_item.column}` | {cat_item.js_divergence:.4f} | {unseen} | "
                    f"{cat_item.unseen_rate:.2%} | **{cat_item.status}** |"
                )

        if self.predictions:
            lines.extend(
                [
                    "",
                    "## Prediction Drift",
                    "",
                    "| Output | Kind | PSI | KS Stat | KS p-value | JS Div | Unseen Classes | Status |",
                    "|---|---|---:|---:|---:|---:|---|---|",
                ]
            )
            for pred_item in self.predictions:
                unseen = ", ".join(pred_item.new_classes) if pred_item.new_classes else "none"
                lines.append(
                    f"| `{pred_item.column}` | {pred_item.kind} | {pred_item.psi:.4f} | {pred_item.ks_statistic:.4f} | "
                    f"{pred_item.ks_pvalue:.4g} | {pred_item.js_divergence:.4f} | {unseen} | **{pred_item.status}** |"
                )

        if self.data_quality:
            lines.extend(
                [
                    "",
                    "## Data Quality",
                    "",
                    "| Column | Ref Null | Cur Null | Null Delta | Out-of-Range | OOR Rate | Status |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for dq_item in self.data_quality:
                lines.append(
                    f"| `{dq_item.column}` | {dq_item.ref_null_rate:.2%} | {dq_item.cur_null_rate:.2%} | "
                    f"{dq_item.null_rate_delta:+.2%} | {dq_item.out_of_range_count} | "
                    f"{dq_item.out_of_range_rate:.2%} | **{dq_item.status}** |"
                )

        if self.alerts or self.warnings:
            lines.extend(["", "## Findings"])
            for msg in self.alerts:
                lines.append(f"- **[ALERT]** {msg}")
            for msg in self.warnings:
                lines.append(f"- **[WARN]** {msg}")

        return "\n".join(lines)
