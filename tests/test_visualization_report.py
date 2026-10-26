import pandas as pd

from module4.visualization import generate_summary_report


def test_summary_report_writes_unicode_as_utf8(tmp_path):
    output_path = tmp_path / "evaluation_report.md"
    summary = pd.DataFrame([{
        "architecture": "GRACE-Ω",
        "n": 1,
        "ndcg_at_10": 0.5,
    }])

    report = generate_summary_report(summary, str(output_path))

    assert "GRACE-Ω" in output_path.read_text(encoding="utf-8")
    assert "GRACE-Ω" in report
