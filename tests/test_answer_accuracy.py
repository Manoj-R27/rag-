import pandas as pd
import pytest

from module3.evaluation import (
    EvaluationPipeline,
    RAGASEvaluator,
    correctness_label,
    weighted_cohen_kappa,
)
from scripts.score_answer_accuracy import create_report, create_template


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (0.0, "incorrect"),
        (0.249, "incorrect"),
        (0.25, "partially_correct"),
        (0.749, "partially_correct"),
        (0.75, "correct"),
        (1.0, "correct"),
    ],
)
def test_correctness_scores_map_to_annotation_labels(score, label):
    assert correctness_label(score) == label


def test_correctness_label_rejects_out_of_range_scores():
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        correctness_label(1.1)


def test_weighted_kappa_is_one_for_identical_ratings():
    ratings = ["incorrect", "partially_correct", "correct", "correct"]
    assert weighted_cohen_kappa(ratings, ratings) == pytest.approx(1.0)


def test_weighted_kappa_returns_none_when_expected_disagreement_is_zero():
    assert weighted_cohen_kappa(["correct", "correct"], ["correct", "correct"]) is None


def test_weighted_kappa_rejects_misaligned_or_invalid_ratings():
    with pytest.raises(ValueError, match="equal length"):
        weighted_cohen_kappa(["correct"], [])
    with pytest.raises(ValueError, match="unknown correctness label"):
        weighted_cohen_kappa(["other"], ["correct"])


def test_judge_scores_correctness_only_when_reference_answer_exists(monkeypatch):
    evaluator = object.__new__(RAGASEvaluator)
    prompts = []
    monkeypatch.setattr(evaluator, "_score", lambda prompt: prompts.append(prompt) or 0.5)

    with_reference = evaluator.evaluate(
        question="Who wrote Hamlet?", context="Shakespeare wrote Hamlet.",
        answer="Shakespeare.", ground_truth="William Shakespeare",
    )
    without_reference = evaluator.evaluate(
        question="Who wrote Hamlet?", context="Shakespeare wrote Hamlet.",
        answer="Shakespeare.", ground_truth="",
    )

    assert with_reference["answer_correctness"] == 0.5
    assert any("Reference answer: William Shakespeare" in prompt for prompt in prompts)
    assert without_reference["answer_correctness"] is None


def test_sample_identifier_is_stable_and_includes_answer(tmp_path):
    pipeline = EvaluationPipeline(output_path=str(tmp_path / "summary.csv"))
    first = pipeline.evaluate_sample(
        "question", "reference", [], "answer", use_judge=False,
    )
    same = pipeline.evaluate_sample(
        "question", "reference", [], "answer", use_judge=False,
    )
    changed = pipeline.evaluate_sample(
        "question", "reference", [], "different answer", use_judge=False,
    )
    assert first["sample_id"] == same["sample_id"]
    assert first["sample_id"] != changed["sample_id"]


def test_blinded_template_and_human_accuracy_report(tmp_path):
    raw_path = tmp_path / "raw.csv"
    template_path = tmp_path / "template.csv"
    labels_path = tmp_path / "labels.csv"
    report_path = tmp_path / "summary.csv"
    raw = pd.DataFrame([
        {
            "architecture": "System A", "question": "q1", "ground_truth": "gold1",
            "answer": "right1", "answer_correctness": 0.95, "sample_status": "success",
        },
        {
            "architecture": "System B", "question": "q1", "ground_truth": "gold1",
            "answer": "wrong1", "answer_correctness": 0.1, "sample_status": "success",
        },
        {
            "architecture": "System A", "question": "q2", "ground_truth": "gold2",
            "answer": "partial2", "answer_correctness": 0.5, "sample_status": "success",
        },
        {
            "architecture": "System B", "question": "q2", "ground_truth": "gold2",
            "answer": "right2", "answer_correctness": 0.95, "sample_status": "success",
        },
    ])
    raw.to_csv(raw_path, index=False)

    create_template(str(raw_path), str(template_path))
    template = pd.read_csv(template_path)
    assert "architecture" not in template.columns
    assert template["sample_id"].is_unique
    assert template["human_label_rater_1"].isna().all()

    labels = template[["sample_id"]].copy()
    labels["human_label_rater_1"] = ["correct", "incorrect", "partially_correct", "correct"]
    labels["human_label_rater_2"] = ["correct", "partially_correct", "partially_correct", "correct"]
    labels["adjudicated_label"] = ["correct", "incorrect", "partially_correct", "correct"]
    labels.to_csv(labels_path, index=False)

    summary = create_report(
        str(raw_path), str(labels_path), str(report_path), bootstrap_iters=100, seed=42
    ).set_index("architecture")
    assert summary.loc["System A", "strict_accuracy"] == pytest.approx(0.5)
    assert summary.loc["System B", "strict_accuracy"] == pytest.approx(0.5)
    assert summary.loc["System A", "adjudicated_n"] == 2
    assert summary.loc["System A", "judge_scored_n"] == 2
    assert summary.loc["System A", "human_rater_weighted_kappa"] < 1.0
    assert (tmp_path / "summary.csv").exists()


def test_report_fails_when_no_adjudicated_labels_match(tmp_path):
    raw_path = tmp_path / "raw.csv"
    labels_path = tmp_path / "labels.csv"
    pd.DataFrame([{
        "architecture": "System A", "question": "q", "ground_truth": "gold",
        "answer": "answer",
    }]).to_csv(raw_path, index=False)
    pd.DataFrame([{
        "sample_id": "not-a-match", "human_label_rater_1": "",
        "human_label_rater_2": "", "adjudicated_label": "",
    }]).to_csv(labels_path, index=False)

    with pytest.raises(ValueError, match="no adjudicated labels matched"):
        create_report(str(raw_path), str(labels_path), str(tmp_path / "summary.csv"))


def test_report_runs_paired_human_accuracy_comparisons(tmp_path):
    raw_path = tmp_path / "raw.csv"
    labels_path = tmp_path / "labels.csv"
    summary_path = tmp_path / "summary.csv"
    comparisons_path = tmp_path / "comparisons.csv"
    rows = []
    labels = []
    for index in range(6):
        question = f"question {index}"
        baseline_label = "incorrect" if index < 3 else "correct"
        rerank_label = (
            "incorrect" if index in {2, 4} else "correct"
        )
        for architecture, answer, score, label in (
            (
                "Naive RAG", f"baseline {index}",
                1.0 if baseline_label == "correct" else 0.0, baseline_label,
            ),
            (
                "Rerank RAG", f"reranked {index}",
                1.0 if rerank_label == "correct" else 0.0, rerank_label,
            ),
        ):
            sample_id = f"{architecture}-{index}"
            rows.append({
                "sample_id": sample_id, "architecture": architecture,
                "question": question, "ground_truth": f"reference {index}",
                "answer": answer, "answer_correctness": score,
            })
            labels.append({
                "sample_id": sample_id, "human_label_rater_1": label,
                "human_label_rater_2": label, "adjudicated_label": label,
            })
    pd.DataFrame(rows).to_csv(raw_path, index=False)
    pd.DataFrame(labels).to_csv(labels_path, index=False)

    create_report(
        str(raw_path),
        str(labels_path),
        str(summary_path),
        comparisons_output=str(comparisons_path),
    )
    comparisons = pd.read_csv(comparisons_path)
    assert comparisons.loc[0, "architecture"] == "Rerank RAG"
    assert comparisons.loc[0, "n_pairs"] == 6
    assert comparisons.loc[0, "mean_diff"] == pytest.approx(1 / 6, abs=1e-6)
    assert 0.0 <= comparisons.loc[0, "p_value_bh"] <= 1.0
