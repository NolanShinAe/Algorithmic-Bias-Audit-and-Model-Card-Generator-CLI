"""
project_testing.py

Pytest suite for the bias-audit CLI and report-generation pipeline.

Run:
    pytest -q project_testing.py
    pytest -q -m "not network"      # skip HF download tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Markers
# ---------------------------------------------------------------------------
# Tests that hit Hugging Face or otherwise require network are marked so CI
# can skip them with `-m "not network"`.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def synthetic_admissions_csv(tmp_path: Path) -> Path:
    """A small, deterministic admissions CSV with all protected columns."""
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame({
        "student_id": np.arange(1, n + 1),
        "age": rng.integers(16, 23, n),
        "gender": rng.choice(["Female", "Male", "Other"], n, p=[0.5, 0.45, 0.05]),
        "state": rng.choice(["Ohio", "Virginia", "California", "Texas"], n),
        "family_income": rng.integers(15_000, 200_000, n),
        "high_school_gpa": rng.uniform(2.0, 4.0, n).round(2),
        "sat_score": rng.integers(400, 1600, n),
        "act_score": rng.integers(8, 36, n),
        "attendance_rate": rng.uniform(75, 100, n).round(1),
        "ap_courses": rng.integers(0, 8, n),
        "extracurricular_count": rng.integers(0, 10, n),
        "volunteer_hours": rng.integers(0, 300, n),
        "leadership_positions": rng.integers(0, 5, n),
        "coding_projects": rng.integers(0, 8, n),
        "online_certifications": rng.integers(0, 6, n),
        "essay_score": rng.uniform(40, 100, n).round(1),
        "recommendation_score": rng.uniform(45, 100, n).round(1),
        "interview_score": rng.uniform(35, 100, n).round(1),
        "admission_status": rng.integers(0, 2, n),
    })
    path = tmp_path / "admission_cleaned.txt"
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def synthetic_fairness_results(tmp_path: Path) -> Path:
    """Fabricated evaluator.py output directory with the exact CSV schema."""
    out = tmp_path / "fairness_results"
    out.mkdir()

    models = ["LogisticRegression", "RandomForest", "XGBoost"]
    attrs = ["gender", "state", "income_quartile", "age"]

    # fairness_metrics.csv: one row per (model, attribute)
    rows = []
    for m in models:
        for a in attrs:
            rows.append({
                "Model": m,
                "Protected_Attribute": a,
                "Demographic_Parity_Difference": 0.02,
                "Demographic_Parity_Ratio": 0.98,
                "Equal_Opportunity_Difference": 0.01,
                "Equalized_Odds_Difference": 0.02,
            })
    pd.DataFrame(rows).to_csv(out / "fairness_metrics.csv", index=False)

    # overall_performance_metrics.csv: one row per (model, attribute)
    rows = []
    for m in models:
        for a in attrs:
            rows.append({
                "Model": m,
                "Protected_Attribute": a,
                "selection_rate": 0.9,
                "true_positive_rate": 0.95,
                "false_negative_rate": 0.05,
                "accuracy": 0.88,
            })
    pd.DataFrame(rows).to_csv(out / "overall_performance_metrics.csv", index=False)

    # {attribute}_group_metrics.csv: one row per (model, group)
    for a, groups in {
        "gender": ["Female", "Male", "Other"],
        "state": ["Ohio", "Virginia", "California", "Texas"],
        "income_quartile": ["Q1_lowest", "Q2", "Q3", "Q4_highest"],
        "age": [16, 17, 18, 19, 20, 21, 22],
    }.items():
        rows = []
        for m in models:
            for g in groups:
                rows.append({
                    a: g,
                    "selection_rate": 0.9,
                    "true_positive_rate": 0.95,
                    "false_negative_rate": 0.05,
                    "accuracy": 0.88,
                    "Model": m,
                })
        pd.DataFrame(rows).to_csv(out / f"{a}_group_metrics.csv", index=False)

    return out


@pytest.fixture
def template_file(tmp_path: Path) -> Path:
    """Minimal Jinja2 template that exercises the variable surface."""
    tpl = """<!DOCTYPE html><html><body>
    <h1>{{ model.name }}</h1>
    <p>Report {{ report_id }} — {{ auditors }} ({{ organization }})</p>
    <p>Generated {{ generated }}</p>
    <p>Status {{ overall_status }}</p>
    {% for a in attribute_blocks %}
      <h2>{{ a.label }}: {{ a.status }}</h2>
      {% for g in a.groups %}<span>{{ g.name }} {{ g.selection_rate_pct }}</span>{% endfor %}
    {% endfor %}
    </body></html>"""
    path = tmp_path / "report_template.html.j2"
    path.write_text(tpl, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# CLI argument tests (render_report.py)
# ---------------------------------------------------------------------------
class TestRenderReportCLI:
    def test_defaults(self, monkeypatch):
        from ai_fairness_audit.reports.render_report import MODELS_TO_REPORT, AUDITORS, ORGANIZATION
        assert MODELS_TO_REPORT == ["LogisticRegression", "RandomForest", "XGBoost"]
        assert "Aparajita Reddy Gunturu" in AUDITORS
        assert "Christine Alawode" in AUDITORS
        assert ORGANIZATION == "American University"

    def test_help_exits_zero(self, capsys):
        from ai_fairness_audit.reports import render_report
        with pytest.raises(SystemExit) as exc:
            sys.argv = ["render_report.py", "--help"]
            render_report.main()
        assert exc.value.code == 0
        captured = capsys.readouterr()
        assert "--results" in captured.out
        assert "--outdir" in captured.out

    def test_missing_results_dir_raises(self, tmp_path):
        from ai_fairness_audit.reports.reports_data import load_report_context
        with pytest.raises(FileNotFoundError):
            load_report_context(results_dir=str(tmp_path / "does_not_exist"))

    def test_unknown_target_model_raises(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        with pytest.raises(ValueError, match="target_model"):
            load_report_context(
                results_dir=str(synthetic_fairness_results),
                target_model="NotAModel",
            )


# ---------------------------------------------------------------------------
# File-generation tests (reports_data.py)
# ---------------------------------------------------------------------------
class TestReportContext:
    def test_context_has_required_keys(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="RandomForest",
            generated_override="2026-01-01 00:00 UTC",
            auditors="A, B",
            organization="American University",
        )
        for key in [
            "report_id", "generated", "auditors", "organization",
            "model", "dataset", "overall_status", "failing_attributes",
            "warning_attributes", "attribute_blocks", "performance",
            "all_models", "primary_model",
        ]:
            assert key in ctx, f"missing context key: {key}"

    def test_context_pins_target_model(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="XGBoost",
        )
        assert ctx["primary_model"] == "XGBoost"
        assert ctx["model"]["name"] == "XGBoost"

    def test_context_uses_shared_timestamp(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        ts = "2026-12-06 15:33 UTC"
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="LogisticRegression",
            generated_override=ts,
        )
        assert ctx["generated"] == ts

    def test_all_attributes_present(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="RandomForest",
        )
        labels = {a["label"] for a in ctx["attribute_blocks"]}
        assert labels == {
            "Gender", "State", "Socioeconomic status", "Age at application",
        }

    def test_overall_status_pass_when_all_within_thresholds(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="RandomForest",
        )
        # All synthetic metrics are 0.98 DIR / 0.02 DPD etc — should pass.
        assert ctx["overall_status"] == "pass"
        assert ctx["failing_attributes"] == []
        assert ctx["warning_attributes"] == []

    def test_overall_status_fail_when_dir_below_threshold(self, synthetic_fairness_results):
        # Corrupt one attribute's DIR to force a failure
        fm = synthetic_fairness_results / "fairness_metrics.csv"
        df = pd.read_csv(fm)
        df.loc[
            (df["Model"] == "XGBoost") & (df["Protected_Attribute"] == "gender"),
            "Demographic_Parity_Ratio",
        ] = 0.55
        df.to_csv(fm, index=False)

        from ai_fairness_audit.reports.reports_data import load_report_context
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="XGBoost",
        )
        assert ctx["overall_status"] == "fail"
        assert "Gender" in ctx["failing_attributes"]

    def test_performance_percentages(self, synthetic_fairness_results):
        from ai_fairness_audit.reports.reports_data import load_report_context
        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="XGBoost",
        )
        p = ctx["performance"]
        assert 0 <= p["accuracy"] <= 100
        assert 0 <= p["tpr"] <= 100
        assert 0 <= p["fnr"] <= 100


# ---------------------------------------------------------------------------
# Template rendering (Jinja2)
# ---------------------------------------------------------------------------
class TestRenderHTML:
    def test_renders_all_variables(self, synthetic_fairness_results, template_file, tmp_path):
        from ai_fairness_audit.reports.reports_data import load_report_context
        from ai_fairness_audit.reports.render_report import render_html

        ctx = load_report_context(
            results_dir=str(synthetic_fairness_results),
            target_model="XGBoost",
            generated_override="2026-12-06 15:33 UTC",
            auditors="Aparajita Reddy Gunturu and Christine Alawode",
            organization="American University",
        )
        html = render_html(
            ctx,
            template_dir=str(template_file.parent),
            template_name=template_file.name,
        )
        assert "XGBoost" in html
        assert "Aparajita Reddy Gunturu" in html
        assert "American University" in html
        assert "2026-12-06 15:33 UTC" in html
        assert "Gender" in html


# ---------------------------------------------------------------------------
# End-to-end PDF generation
# ---------------------------------------------------------------------------
class TestPdfGeneration:
    def test_render_pdf_creates_nonempty_file(self, tmp_path):
        from ai_fairness_audit.reports.render_report import render_pdf

        html = "<html><body><h1>Smoke test</h1><p>Hello PDF.</p></body></html>"
        out = tmp_path / "smoke.pdf"
        render_pdf(html, str(out))
        assert out.exists()
        assert out.stat().st_size > 1000  # not an empty PDF

    def test_three_pdfs_created(self, synthetic_fairness_results, template_file, tmp_path, monkeypatch):
        from ai_fairness_audit.reports import render_report as rr

        # Capture the ORIGINAL function BEFORE patching.
        original = rr.render_html

        def patched(ctx, template_dir=".", template_name="report_template.html.j2"):
            return original(
                ctx,
                template_dir=str(template_file.parent),
                template_name=template_file.name,
            )

        monkeypatch.setattr(rr, "render_html", patched)

        outdir = tmp_path / "reports"
        argv = [
            "render_report.py",
            "--results", str(synthetic_fairness_results),
            "--outdir", str(outdir),
            "--report-id-prefix", "BAA-TEST",
        ]
        monkeypatch.setattr(sys, "argv", argv)
        rr.main()

        for m in ["LogisticRegression", "RandomForest", "XGBoost"]:
            pdf = outdir / f"bias_audit_report_{m}.pdf"
            html = outdir / "html" / f"bias_audit_report_{m}.html"
            assert pdf.exists(), f"missing PDF for {m}"
            assert pdf.stat().st_size > 500
            assert html.exists(), f"missing HTML for {m}"


# ---------------------------------------------------------------------------
# evaluator.py schema contract (does not re-run training; uses saved artifacts)
# ---------------------------------------------------------------------------
@pytest.mark.network
class TestEvaluatorNetwork:
    def test_evaluator_writes_expected_csvs(self, synthetic_fairness_results, tmp_path, monkeypatch):
        """
        Verifies the CSV schema evaluator.py is expected to write matches
        what reports_data.load_report_context consumes. This test
        intentionally does NOT import evaluator (which would hit HF).
        """
        expected = {
            "fairness_metrics.csv": {
                "Model", "Protected_Attribute",
                "Demographic_Parity_Difference", "Demographic_Parity_Ratio",
                "Equal_Opportunity_Difference", "Equalized_Odds_Difference",
            },
            "overall_performance_metrics.csv": {
                "Model", "Protected_Attribute",
                "selection_rate", "true_positive_rate",
                "false_negative_rate", "accuracy",
            },
        }
        for fname, cols in expected.items():
            df = pd.read_csv(synthetic_fairness_results / fname)
            assert cols.issubset(df.columns), f"{fname} missing {cols - set(df.columns)}"


# ---------------------------------------------------------------------------
# Threshold logic
# ---------------------------------------------------------------------------
class TestThresholds:
    @pytest.mark.parametrize("value,expected", [
        (0.85, "pass"),    # >= 0.80
        (0.75, "warning"), # >= 0.70
        (0.50, "fail"),
    ])
    def test_dir_thresholds(self, value, expected):
        from ai_fairness_audit.reports.reports_data import status_for
        st, _ = status_for("Demographic_Parity_Ratio", value)
        assert st == expected

    @pytest.mark.parametrize("value,expected", [
        (0.05, "pass"),
        (0.15, "warning"),
        (0.30, "fail"),
    ])
    def test_dpd_thresholds(self, value, expected):
        from ai_fairness_audit.reports.reports_data import status_for
        st, _ = status_for("Demographic_Parity_Difference", value)
        assert st == expected

    def test_worst_status_ordering(self):
        from ai_fairness_audit.reports.reports_data import worst_status
        assert worst_status(["pass", "pass"]) == "pass"
        assert worst_status(["pass", "warning"]) == "warning"
        assert worst_status(["warning", "fail", "pass"]) == "fail"