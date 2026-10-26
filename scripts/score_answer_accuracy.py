"""Create blinded answer annotations and summarize adjudicated accuracy labels."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from module3.evaluation import (  # noqa: E402
    correctness_label,
    test_metric_significance,
    weighted_cohen_kappa,
)

LABELS = {"incorrect", "partially_correct", "correct"}


def _sample_id(question: str, reference: str, answer: str) -> str:
    return hashlib.sha256(
        f"{question}\0{reference}\0{answer}".encode("utf-8")
    ).hexdigest()[:20]


def _read_results(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"question", "answer", "ground_truth"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"results CSV is missing required columns: {sorted(missing)}")
    if "sample_status" in frame.columns:
        frame = frame.loc[frame["sample_status"] == "success"].copy()
    for column in required:
        frame[column] = frame[column].fillna("").astype(str)
    if "sample_id" not in frame.columns:
        frame["sample_id"] = [
            _sample_id(question, reference, answer)
            for question, reference, answer in zip(
                frame["question"], frame["ground_truth"], frame["answer"]
            )
        ]
    else:
        frame["sample_id"] = frame["sample_id"].fillna("").astype(str)
        missing_ids = frame["sample_id"] == ""
        frame.loc[missing_ids, "sample_id"] = [
            _sample_id(question, reference, answer)
            for question, reference, answer in zip(
                frame.loc[missing_ids, "question"],
                frame.loc[missing_ids, "ground_truth"],
                frame.loc[missing_ids, "answer"],
            )
        ]
        frame["sample_id"] = frame["sample_id"].astype(str)
    if "architecture" not in frame.columns:
        frame["architecture"] = "unknown"
    return frame


def create_template(results_path: str, output_path: str) -> None:
    results = _read_results(results_path)
    annotations = results[
        ["sample_id", "question", "ground_truth", "answer"]
    ].drop_duplicates("sample_id")
    annotations = annotations.rename(columns={"ground_truth": "reference_answer"})
    annotations["human_label_rater_1"] = ""
    annotations["human_label_rater_2"] = ""
    annotations["adjudicated_label"] = ""
    annotations.to_csv(output_path, index=False)


def _read_labels(path: str) -> pd.DataFrame:
    labels = pd.read_csv(path, keep_default_na=False, dtype=str)
    required = {
        "sample_id", "human_label_rater_1", "human_label_rater_2", "adjudicated_label"
    }
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"labels CSV is missing required columns: {sorted(missing)}")
    if labels["sample_id"].duplicated().any():
        raise ValueError("labels CSV contains duplicate sample_id values")
    for column in ("human_label_rater_1", "human_label_rater_2", "adjudicated_label"):
        labels[column] = labels[column].str.strip().str.lower()
        invalid = set(labels[column]) - LABELS - {""}
        if invalid:
            raise ValueError(f"invalid values in {column}: {sorted(invalid)}")
    return labels


def _cluster_bootstrap_ci(
    frame: pd.DataFrame,
    value_column: str,
    iters: int,
    seed: int,
) -> Tuple[Optional[float], Optional[float]]:
    by_question = frame.groupby("question", sort=False)[value_column].mean().to_numpy()
    if by_question.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    means = np.empty(iters, dtype=np.float64)
    for index in range(iters):
        means[index] = rng.choice(by_question, size=by_question.size, replace=True).mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def create_report(
    results_path: str,
    labels_path: str,
    output_path: str,
    comparisons_output: Optional[str] = None,
    baseline_architecture: str = "Naive RAG",
    bootstrap_iters: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    if bootstrap_iters < 1:
        raise ValueError("bootstrap iterations must be at least 1")

    results = _read_results(results_path)
    labels = _read_labels(labels_path)
    merged = results.merge(labels, on="sample_id", how="left", validate="many_to_one")
    merged["adjudicated_label"] = merged["adjudicated_label"].fillna("")

    reviewed = merged.loc[merged["adjudicated_label"] != ""].copy()
    if reviewed.empty:
        raise ValueError("no adjudicated labels matched successful evaluation samples")
    reviewed["strict_correct"] = (reviewed["adjudicated_label"] == "correct").astype(float)

    judge_reviewed = reviewed.loc[reviewed["answer_correctness"].notna()].copy() \
        if "answer_correctness" in reviewed.columns else reviewed.iloc[0:0].copy()
    judge_kappa = weighted_cohen_kappa(
        [correctness_label(float(score)) for score in judge_reviewed["answer_correctness"]],
        judge_reviewed["adjudicated_label"].tolist(),
    )
    evaluated_ids = set(merged["sample_id"].astype(str))
    raters = labels.loc[
        labels["sample_id"].isin(evaluated_ids)
        & (labels["human_label_rater_1"] != "")
        & (labels["human_label_rater_2"] != "")
    ]
    human_kappa = weighted_cohen_kappa(
        raters["human_label_rater_1"].tolist(),
        raters["human_label_rater_2"].tolist(),
    )
    human_exact_agreement = (
        float((raters["human_label_rater_1"] == raters["human_label_rater_2"]).mean())
        if not raters.empty else None
    )

    rows: List[Dict[str, object]] = []
    for offset, (architecture, all_architecture_rows) in enumerate(
        merged.groupby("architecture", sort=True)
    ):
        group = reviewed.loc[reviewed["architecture"] == architecture]
        ci_lo, ci_hi = _cluster_bootstrap_ci(
            group, "strict_correct", bootstrap_iters, seed + offset
        )
        judged = group.loc[group["answer_correctness"].notna()] \
            if "answer_correctness" in group.columns else group.iloc[0:0]
        rows.append({
            "architecture": architecture,
            "adjudicated_n": int(len(group)),
            "correct_n": int((group["adjudicated_label"] == "correct").sum()),
            "partially_correct_n": int(
                (group["adjudicated_label"] == "partially_correct").sum()
            ),
            "incorrect_n": int((group["adjudicated_label"] == "incorrect").sum()),
            "adjudication_coverage": round(
                len(group) / max(1, len(all_architecture_rows)), 4
            ),
            "strict_accuracy": (
                round(float(group["strict_correct"].mean()), 4) if not group.empty else None
            ),
            "strict_accuracy_ci_lo": round(ci_lo, 4) if ci_lo is not None else None,
            "strict_accuracy_ci_hi": round(ci_hi, 4) if ci_hi is not None else None,
            "judge_scored_n": int(len(judged)),
            "judge_human_weighted_kappa": round(judge_kappa, 4)
            if judge_kappa is not None else None,
            "human_rater_weighted_kappa": round(human_kappa, 4)
            if human_kappa is not None else None,
            "human_rater_exact_agreement": round(human_exact_agreement, 4)
            if human_exact_agreement is not None else None,
            "unadjudicated_n": int((all_architecture_rows["adjudicated_label"] == "").sum()),
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(output_path, index=False)
    if comparisons_output:
        comparisons = test_metric_significance(
            reviewed.rename(columns={"strict_correct": "human_accuracy"}),
            baseline_arch=baseline_architecture,
            metric="human_accuracy",
        )
        comparisons.to_csv(comparisons_output, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    template_parser = subparsers.add_parser(
        "template", help="export a blinded human annotation CSV from raw results"
    )
    template_parser.add_argument("--input", required=True, help="raw_eval_results.csv")
    template_parser.add_argument("--output", required=True, help="annotation template CSV")

    report_parser = subparsers.add_parser(
        "report", help="summarize adjudicated accuracy and judge agreement"
    )
    report_parser.add_argument("--input", required=True, help="raw_eval_results.csv")
    report_parser.add_argument("--labels", required=True, help="completed annotation CSV")
    report_parser.add_argument("--output", required=True, help="summary CSV")
    report_parser.add_argument("--comparisons-output", help="paired comparison CSV")
    report_parser.add_argument(
        "--baseline-architecture", default="Naive RAG",
        help="baseline used for paired human-accuracy comparisons",
    )
    report_parser.add_argument("--bootstrap-iters", type=int, default=2000)
    report_parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    if args.command == "template":
        create_template(args.input, args.output)
        print(f"Blinded annotation template saved to {args.output}")
    else:
        summary = create_report(
            args.input,
            args.labels,
            args.output,
            comparisons_output=args.comparisons_output,
            baseline_architecture=args.baseline_architecture,
            bootstrap_iters=args.bootstrap_iters,
            seed=args.seed,
        )
        print(summary.to_string(index=False))
        print(f"Accuracy summary saved to {args.output}")


if __name__ == "__main__":
    main()
