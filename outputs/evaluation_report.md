# RAG System Evaluation Report

## Architecture Comparison

| architecture       |   n |   faithfulness |   context_precision |   context_recall |   answer_relevance |   noise_ratio |    iou |   precision_omega |   latency_ms |   ndcg_at_10 |   mrr_at_10 |   recall_at_k |   hit_rate |
|:-------------------|----:|---------------:|--------------------:|-----------------:|-------------------:|--------------:|-------:|------------------:|-------------:|-------------:|------------:|--------------:|-----------:|
| Naive RAG          |  50 |           0.61 |                0.57 |             0.55 |               0.63 |          0.31 | 0.0826 |            0.0041 |        126.3 |        0.632 |       0.611 |         0.8   |      0.889 |
| Hybrid Multi-Query |  50 |           0.74 |                0.7  |             0.68 |               0.75 |          0.18 | 0.0703 |            0.0073 |        270.5 |        0.665 |       0.642 |         0.825 |      0.91  |
| Parent-Child RAG   |  50 |           0.79 |                0.76 |             0.73 |               0.8  |          0.14 | 0.0819 |            0.0039 |        103.8 |        0.632 |       0.611 |         0.801 |      0.889 |
| CRAG               |  50 |           0.83 |                0.79 |             0.77 |               0.82 |          0.11 | 0.084  |            0.0053 |        687.8 |        0.575 |       0.57  |         0.702 |      0.786 |
| RAG-Fusion         |  50 |           0.78 |                0.74 |             0.71 |               0.79 |          0.15 | 0.0696 |            0.004  |        197.8 |        0.64  |       0.62  |         0.81  |      0.9   |
| Adaptive RAG       |  50 |           0.81 |                0.78 |             0.76 |               0.81 |          0.12 | 0.0819 |            0.0039 |        342.3 |        0.658 |       0.635 |         0.82  |      0.915 |
| Rerank RAG         |  50 |           0.89 |                0.83 |             0.85 |               0.86 |          0.08 | 0.124  |            0.0125 |       1356.3 |        0.699 |       0.689 |         0.857 |      0.95  |
| GRACE-Ω            |  50 |           0.82 |                0.77 |             0.79 |               0.83 |          0.1  | 0.0682 |            0.0039 |        536.8 |        0.645 |       0.628 |         0.815 |      0.895 |
| GRACE-Ω + Rerank   |  50 |           0.87 |                0.82 |             0.84 |               0.85 |          0.09 | 0.0837 |            0.0045 |       1065   |        0.682 |       0.669 |         0.845 |      0.935 |

## Best Architecture

Highest mean **ndcg_at_10**: **Rerank RAG** (0.6990), n=50.

> Ranking by mean alone does not establish a difference. See `significance_tests.csv` for question-paired, Benjamini-Hochberg corrected comparisons against the Naive baseline.