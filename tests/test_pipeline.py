"""Integration and CLI tests for DriftTracker pipeline and reporting."""

from __future__ import annotations

import csv
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main as cli_main
from config import DriftTrackerConfig
from src.pipeline import DriftTracker
from src.utils import generate_demo_datasets


class TestDriftTrackerPipeline:
    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"psi_warn": 0.3, "psi_alert": 0.2}, "psi_warn must be less than psi_alert"),
            ({"ks_alpha": 1.0}, "ks_alpha must be in (0, 1)"),
            ({"null_delta_alert": 1.1}, "null_delta_alert must be in [0, 1]"),
            ({"n_bins": 1}, "n_bins must be >= 2"),
            ({"psi_eps": 0.0}, "psi_eps must be finite and positive"),
        ],
    )
    def test_invalid_config_thresholds_fail_fast(
        self, overrides: dict[str, object], message: str
    ) -> None:
        with pytest.raises(ValueError, match=re.escape(message)):
            DriftTrackerConfig(**overrides)  # type: ignore[arg-type]

    def test_fully_null_current_column_is_alert_even_if_reference_is_also_null(self) -> None:
        ref = pd.DataFrame({"unusable": [np.nan] * 5})
        cur = pd.DataFrame({"unusable": [np.nan] * 5})

        report = DriftTracker().compare(ref, cur)

        assert report.overall_status == "ALERT"
        quality = report.data_quality[0]
        assert quality.column == "unusable"
        assert quality.cur_null_rate == 1.0
        assert quality.status == "ALERT"

    def test_ks_significance_warns_for_small_numeric_shift(self) -> None:
        rng = np.random.default_rng(1729)
        reference = pd.DataFrame({"x": rng.normal(0.0, 1.0, 5000)})
        current = pd.DataFrame({"x": rng.normal(0.04, 1.0, 5000)})

        report = DriftTracker().compare(reference, current)

        feature = report.numeric_features[0]
        assert feature.psi < DriftTrackerConfig().psi_warn
        assert feature.js_divergence < DriftTrackerConfig().js_warn
        assert feature.ks_pvalue < DriftTrackerConfig().ks_alpha
        assert feature.status == "WARN"

    def test_ks_significance_uses_configured_alpha_and_does_not_override_alert(self) -> None:
        rng = np.random.default_rng(1729)
        reference = pd.DataFrame({"x": rng.normal(0.0, 1.0, 5000)})
        slightly_shifted = pd.DataFrame({"x": rng.normal(0.04, 1.0, 5000)})
        not_significant_at_alpha = DriftTracker(config=DriftTrackerConfig(ks_alpha=0.01)).compare(
            reference, slightly_shifted
        )
        assert not_significant_at_alpha.numeric_features[0].status == "OK"

        strongly_shifted = pd.DataFrame({"x": rng.normal(1.2, 1.0, 5000)})
        alert_report = DriftTracker().compare(reference, strongly_shifted)
        assert alert_report.numeric_features[0].status == "ALERT"

    def test_identical_reference_and_current_all_ok(self) -> None:
        ref_df, _ = generate_demo_datasets(n_ref=500, n_cur=500, seed=42)
        tracker = DriftTracker()
        report = tracker.compare(ref_df, ref_df.copy())

        assert report.overall_status == "OK"
        assert report.schema.status == "OK"
        assert report.schema.missing_columns == []
        assert report.schema.extra_columns == []
        assert report.alerts == []
        assert report.warnings == []

        for num in report.numeric_features:
            assert num.status == "OK"
            assert num.psi == pytest.approx(0.0, abs=1e-12)
            assert num.ks_statistic == pytest.approx(0.0, abs=1e-12)
            assert num.ks_pvalue == pytest.approx(1.0, abs=1e-12)
            assert num.js_divergence == pytest.approx(0.0, abs=1e-12)

        for cat in report.categorical_features:
            assert cat.status == "OK"
            assert cat.js_divergence == pytest.approx(0.0, abs=1e-12)
            assert cat.new_categories == []

        for pred in report.predictions:
            assert pred.status == "OK"
            assert pred.psi == pytest.approx(0.0, abs=1e-12)

        for dq in report.data_quality:
            assert dq.status == "OK"
            assert dq.null_rate_delta == pytest.approx(0.0, abs=1e-12)
            assert dq.out_of_range_count == 0

    def test_shifted_features_unseen_categories_missing_cols_and_nulls_flagged(self) -> None:
        rng = np.random.default_rng(10)
        n = 600
        ref = pd.DataFrame(
            {
                "stable_num": rng.normal(0.0, 1.0, size=n),
                "moderate_num": rng.normal(10.0, 2.0, size=n),
                "severe_num": rng.normal(100.0, 10.0, size=n),
                "segment": rng.choice(["A", "B", "C"], size=n, p=[0.6, 0.3, 0.1]),
                "dropped_col": rng.uniform(0.0, 1.0, size=n),
                "pred_proba": np.clip(rng.beta(2.0, 5.0, size=n), 0.01, 0.99),
                "prediction": rng.choice([0, 1], size=n, p=[0.8, 0.2]),
            }
        )

        cur = pd.DataFrame(
            {
                "stable_num": rng.normal(0.0, 1.0, size=n),
                "moderate_num": rng.normal(10.8, 2.0, size=n),
                "severe_num": rng.normal(125.0, 12.0, size=n),
                "segment": rng.choice(["A", "B", "C", "UNSEEN"], size=n, p=[0.2, 0.2, 0.4, 0.2]),
                "extra_col": np.ones(n),
                "pred_proba": np.clip(rng.beta(5.0, 2.0, size=n), 0.01, 0.99),
                "prediction": rng.choice([0, 1], size=n, p=[0.25, 0.75]),
            }
        )
        # Elevate null rate in stable_num by 15% and add out-of-range spikes to moderate_num
        cur.loc[:89, "stable_num"] = np.nan
        cur.loc[:49, "moderate_num"] = 999.0

        report = DriftTracker().compare(ref, cur)

        assert report.overall_status == "ALERT"
        assert report.schema.status == "ALERT"
        assert report.schema.missing_columns == ["dropped_col"]
        assert report.schema.extra_columns == ["extra_col"]

        num_by_col = {r.column: r for r in report.numeric_features}
        assert num_by_col["stable_num"].status == "OK"
        assert num_by_col["moderate_num"].status in ("WARN", "ALERT")
        assert num_by_col["severe_num"].status == "ALERT"
        assert num_by_col["severe_num"].psi >= 0.25

        cat_by_col = {r.column: r for r in report.categorical_features}
        assert cat_by_col["segment"].status == "ALERT"
        assert cat_by_col["segment"].new_categories == ["UNSEEN"]
        assert cat_by_col["segment"].unseen_rate > 0.1

        pred_by_col = {r.column: r for r in report.predictions}
        assert pred_by_col["pred_proba"].status == "ALERT"
        assert pred_by_col["prediction"].status == "ALERT"

        dq_by_col = {r.column: r for r in report.data_quality}
        assert dq_by_col["stable_num"].null_rate_delta == pytest.approx(0.15, abs=1e-6)
        assert dq_by_col["stable_num"].status == "ALERT"
        assert dq_by_col["moderate_num"].out_of_range_count >= 50
        assert dq_by_col["moderate_num"].status == "ALERT"

    def test_json_and_markdown_serialization(self) -> None:
        ref_df, cur_df = generate_demo_datasets(n_ref=300, n_cur=300, seed=42)
        report = DriftTracker().compare(ref_df, cur_df)

        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert parsed["overall_status"] == report.overall_status
        assert len(parsed["numeric_features"]) == 5
        assert len(parsed["categorical_features"]) == 2
        assert len(parsed["predictions"]) == 2

        md = report.to_markdown()
        assert "# Drift Tracker Observability Report" in md
        assert "## Numeric Feature Drift" in md
        assert "## Categorical Feature Drift" in md
        assert "## Prediction Drift" in md
        assert "## Data Quality" in md

    def test_summary_csv_serialization(self) -> None:
        ref_df, cur_df = generate_demo_datasets(n_ref=300, n_cur=300, seed=42)
        report = DriftTracker().compare(ref_df, cur_df)

        rows = list(csv.DictReader(io.StringIO(report.to_summary_csv())))
        categories = {row["category"] for row in rows}
        assert categories == {"schema", "numeric", "categorical", "prediction", "data_quality"}
        assert sum(1 for row in rows if row["category"] == "numeric") == 5
        assert all(row["status"] in ("OK", "WARN", "ALERT") for row in rows)


def _write_null_drift_csvs(tmp_path: Path) -> tuple[Path, Path]:
    """CSV pair whose only signal is a 3% null-rate delta on column ``x``."""
    ref = pd.DataFrame({"x": [float(v) for v in range(1, 101)]})
    present = [float(v) for v in range(1, 101) if v not in (50, 51, 52)]
    cur = pd.DataFrame({"x": present + [np.nan, np.nan, np.nan]})
    ref_path = tmp_path / "ref.csv"
    cur_path = tmp_path / "cur.csv"
    ref.to_csv(ref_path, index=False)
    cur.to_csv(cur_path, index=False)
    return ref_path, cur_path


class TestCLI:
    def test_cli_default_and_output_json(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_json = tmp_path / "drift_report.json"
        exit_code = cli_main.main(["--output-json", str(out_json)])
        assert exit_code == 0

        stdout = capsys.readouterr().out
        assert "# Drift Tracker Observability Report" in stdout
        assert out_json.exists()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["overall_status"] in ("WARN", "ALERT")
        assert payload["reference_rows"] == 1000
        assert payload["current_rows"] == 1000

    def test_cli_summary_csv(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        out_csv = tmp_path / "drift_summary.csv"
        exit_code = cli_main.main(["--output-csv", str(out_csv)])
        assert exit_code == 0
        rows = list(csv.DictReader(io.StringIO(out_csv.read_text(encoding="utf-8"))))
        assert rows and rows[0]["category"] == "schema"
        assert any(row["category"] == "data_quality" for row in rows)

    def test_cli_config_thresholds_change_gate(self, tmp_path: Path) -> None:
        ref_path, cur_path = _write_null_drift_csvs(tmp_path)
        argv = [
            "--reference",
            str(ref_path),
            "--current",
            str(cur_path),
            "--fail-on",
            "alert",
        ]
        # A 3% null-rate delta is only a WARN under the default 5% alert threshold.
        assert cli_main.main(argv) == 0

        cfg = tmp_path / "strict.json"
        cfg.write_text(
            json.dumps({"null_delta_warn": 0.01, "null_delta_alert": 0.02}),
            encoding="utf-8",
        )
        # Tightening the alert threshold turns the same data into an ALERT.
        assert cli_main.main(argv + ["--config", str(cfg)]) == 1

    def test_cli_config_rejects_unknown_key(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cfg = tmp_path / "bad.json"
        cfg.write_text(json.dumps({"psi_typo": 0.1}), encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["--config", str(cfg)])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "unknown config key" in err and "psi_typo" in err
        assert "Traceback" not in err

    def test_cli_config_missing_file_is_clean(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["--config", str(tmp_path / "nope.json")])
        assert exc.value.code == 2
        assert "invalid --config" in capsys.readouterr().err

    @staticmethod
    def _write_pair(tmp_path: Path, reference: str, current: str) -> tuple[Path, Path]:
        ref = tmp_path / "ref.csv"
        cur = tmp_path / "cur.csv"
        ref.write_text(reference, encoding="utf-8")
        cur.write_text(current, encoding="utf-8")
        return ref, cur

    def test_cli_empty_csv_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ref, cur = self._write_pair(tmp_path, "", "a\n1\n")
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["--reference", str(ref), "--current", str(cur)])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "reference CSV file is empty" in err and str(ref) in err
        assert "Traceback" not in err

    def test_cli_headers_only_csv_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ref, cur = self._write_pair(tmp_path, "a\n1\n", "a\n")
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["--reference", str(ref), "--current", str(cur)])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "current CSV file has no data rows" in err and str(cur) in err
        assert "Traceback" not in err

    def test_cli_missing_csv_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        cur = tmp_path / "cur.csv"
        cur.write_text("a\n1\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["--reference", str(tmp_path / "nope.csv"), "--current", str(cur)])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "reference CSV file not found" in err
        assert "Traceback" not in err

    def test_cli_non_utf8_csv_is_clean_error(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ref = tmp_path / "ref.csv"
        ref.write_bytes(b"a,b\n\xff\xfe,3\n")
        cur = tmp_path / "cur.csv"
        cur.write_text("a,b\n1,2\n", encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            cli_main.main(["--reference", str(ref), "--current", str(cur)])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "reference CSV file is not valid UTF-8" in err and str(ref) in err
        assert "Traceback" not in err

    def test_cli_subprocess_smoke(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "main.py"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "Drift Tracker Observability Report" in proc.stdout
        assert "credit_score" in proc.stdout
        assert "pred_proba" in proc.stdout


class TestFailOnExitCode:
    @staticmethod
    def _report(status: str):
        from src.models import DriftReport, SchemaCheckResult

        return DriftReport(
            reference_rows=10,
            current_rows=10,
            overall_status=status,
            schema=SchemaCheckResult(
                missing_columns=[],
                extra_columns=[],
                shared_columns=[],
                dtype_mismatches={},
                status="OK",
            ),
        )

    def test_fail_on_none_always_succeeds(self):
        from main import exit_code_for

        assert exit_code_for(self._report("ALERT"), "none") == 0

    def test_fail_on_alert_gates_on_alert(self):
        from main import exit_code_for

        assert exit_code_for(self._report("ALERT"), "alert") == 1
        assert exit_code_for(self._report("WARN"), "alert") == 0
        assert exit_code_for(self._report("OK"), "alert") == 0

    def test_fail_on_warn_gates_on_warn_and_alert(self):
        from main import exit_code_for

        assert exit_code_for(self._report("WARN"), "warn") == 1
        assert exit_code_for(self._report("ALERT"), "warn") == 1
        assert exit_code_for(self._report("OK"), "warn") == 0

    def test_fail_on_rejects_unknown_level(self):
        import pytest

        from main import exit_code_for

        with pytest.raises(ValueError, match="fail_on must be one of"):
            exit_code_for(self._report("OK"), "bogus")

    def test_cli_default_still_exits_zero(self, capsys):
        import main as cli_main

        code = cli_main.main(["--demo"])
        assert code == 0

    def test_cli_fail_on_alert_fails_on_drifted_demo(self, capsys):
        import main as cli_main

        code = cli_main.main(["--demo", "--fail-on", "alert"])
        assert code == 1


class TestCsvPairLoading:
    def test_missing_reference_names_the_reference_file(self, tmp_path) -> None:
        from src.utils import load_csv_pair

        cur = tmp_path / "cur.csv"
        cur.write_text("a\n1\n", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="reference CSV file not found"):
            load_csv_pair(tmp_path / "ref.csv", cur)

    def test_missing_current_names_the_current_file(self, tmp_path) -> None:
        from src.utils import load_csv_pair

        ref = tmp_path / "ref.csv"
        ref.write_text("a\n1\n", encoding="utf-8")
        with pytest.raises(FileNotFoundError, match="current CSV file not found"):
            load_csv_pair(ref, tmp_path / "cur.csv")

    def test_empty_csv_raises_value_error_naming_the_file(self, tmp_path) -> None:
        from src.utils import load_csv_pair

        empty = tmp_path / "empty.csv"
        empty.write_text("", encoding="utf-8")
        cur = tmp_path / "cur.csv"
        cur.write_text("a\n1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="reference CSV file is empty"):
            load_csv_pair(empty, cur)

    def test_headers_only_csv_raises_value_error_naming_the_file(self, tmp_path) -> None:
        from src.utils import load_csv_pair

        ref = tmp_path / "ref.csv"
        ref.write_text("a\n1\n", encoding="utf-8")
        headers_only = tmp_path / "cur.csv"
        headers_only.write_text("a\n", encoding="utf-8")
        with pytest.raises(ValueError, match="current CSV file has no data rows"):
            load_csv_pair(ref, headers_only)


class TestConfigLoading:
    def test_from_dict_partial_override_merges_defaults(self) -> None:
        cfg = DriftTrackerConfig.from_dict({"psi_alert": 0.3})
        assert cfg.psi_alert == 0.3
        assert cfg.psi_warn == DriftTrackerConfig().psi_warn
        assert cfg.ks_alpha == DriftTrackerConfig().ks_alpha

    def test_from_dict_rejects_unknown_key(self) -> None:
        with pytest.raises(ValueError, match=r"unknown config key\(s\): psi_typo"):
            DriftTrackerConfig.from_dict({"psi_typo": 0.1})

    @pytest.mark.parametrize("value", ["0.1", True, None, [0.1]])
    def test_from_dict_rejects_non_numeric_value(self, value: object) -> None:
        with pytest.raises(ValueError, match="must be a number"):
            DriftTrackerConfig.from_dict({"psi_warn": value})

    def test_from_dict_rejects_non_object(self) -> None:
        with pytest.raises(ValueError, match="must be a JSON object"):
            DriftTrackerConfig.from_dict([0.1, 0.2])  # type: ignore[arg-type]

    def test_from_dict_reuses_range_validation(self) -> None:
        with pytest.raises(ValueError, match="psi_warn must be less than psi_alert"):
            DriftTrackerConfig.from_dict({"psi_warn": 0.5, "psi_alert": 0.2})

    def test_from_json_file_overrides_and_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "thresholds.json"
        path.write_text(json.dumps({"js_alert": 0.25, "n_bins": 4}), encoding="utf-8")
        cfg = DriftTrackerConfig.from_json_file(path)
        assert cfg.js_alert == 0.25
        assert cfg.n_bins == 4
        assert cfg.js_warn == DriftTrackerConfig().js_warn

    def test_from_json_file_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(OSError):
            DriftTrackerConfig.from_json_file(tmp_path / "nope.json")

    def test_from_json_file_invalid_json_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError):
            DriftTrackerConfig.from_json_file(path)


def test_dtype_mismatch_is_alert_and_recorded() -> None:
    """A column flipping numeric<->categorical is schema drift: ALERT with details."""
    tracker = DriftTracker()
    reference = pd.DataFrame({"a": [1, 2, 3, 4]})
    current = pd.DataFrame({"a": ["x", "y", "z", "w"]})
    report = tracker.compare(reference, current)
    mismatches = report.schema.dtype_mismatches
    assert set(mismatches) == {"a"}
    assert mismatches["a"] == (str(reference["a"].dtype), str(current["a"].dtype))
    assert mismatches["a"][0] != mismatches["a"][1], "a real mismatch must record both dtype names"
    assert report.schema.status == "ALERT"
    assert any("dtype mismatch" in a.lower() for a in report.alerts), (
        "the report must alert on dtype mismatches"
    )


def test_extra_column_only_warns() -> None:
    tracker = DriftTracker()
    reference = pd.DataFrame({"a": [1, 2, 3, 4]})
    current = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    report = tracker.compare(reference, current)
    assert report.schema.extra_columns == ["b"]
    assert report.schema.status == "WARN"


def test_compare_rejects_empty_frames() -> None:
    tracker = DriftTracker()
    frame = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="Reference DataFrame must not be empty"):
        tracker.compare(pd.DataFrame(), frame)
    with pytest.raises(ValueError, match="Current DataFrame must not be empty"):
        tracker.compare(frame, pd.DataFrame())


def test_non_numeric_prediction_keeps_ks_neutral() -> None:
    """Class-label predictions have no numeric KS — the statistic stays neutral (0, 1)."""
    tracker = DriftTracker()
    reference = pd.DataFrame({"prediction": ["ok", "ok", "fail", "ok"]})
    current = pd.DataFrame({"prediction": ["ok", "fail", "fail", "ok"]})
    report = tracker.compare(reference, current)
    pred = next(p for p in report.predictions if p.column == "prediction")
    assert pred.kind == "class"
    assert pred.ks_statistic == 0.0 and pred.ks_pvalue == 1.0
    assert pred.new_classes == []


def test_infinite_reference_value_keeps_report_valid_json() -> None:
    reference = pd.DataFrame({"a": [1.0, 2.0, np.inf, 3.0]})
    current = pd.DataFrame({"a": [1.0, 2.0, 50.0, 3.0]})
    report = DriftTracker().compare(reference, current)
    quality = report.data_quality[0]
    assert quality.ref_max == 3.0
    assert quality.above_max_count == 1
    json.dumps(report.to_dict(), allow_nan=False)
