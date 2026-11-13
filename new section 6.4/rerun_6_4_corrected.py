"""
Corrected Section 6.4 comparison: SE / BTI / SE+BTI / TED scored against
independent HUMAN labels (Appendix C, Annotator 1 = reference), instead
of the internally-derived structural TED label. This removes the
circularity reviewers flagged in the original Table 5.

Inputs (as uploaded):
    merged_annotation_comparison.csv
    filtered_cpd_results_human_eval_subset.csv

NOTE: Neither file contains per-pair Semantic Entropy (SE) scores for
the 50 human-eval pairs, so the SE and SE+BTI rows are NOT computed
here. To complete the four-way table exactly as in the original
Table 5, add an `se` column (keyed by annotation_id) pulled from the
main evaluation pipeline's per-prompt SE output.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score


def binary_metrics(y_true, y_pred):
    if len(set(y_true)) < 2:
        return dict(precision=np.nan, recall=np.nan, f1=np.nan,
                     note="degenerate: no positive/negative variance in human labels")
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f = f1_score(y_true, y_pred, zero_division=0)
    return dict(precision=round(p, 3), recall=round(r, 3), f1=round(f, 3), note="")


def auc_safe(y_true, score):
    if score is None or len(set(y_true)) < 2:
        return np.nan
    return round(roc_auc_score(y_true, score), 3)


def bootstrap_f1_gap(y_true, pred_a, pred_b, n_boot=5000, seed=42):
    """95% CI on F1(a) - F1(b) via bootstrap resampling of pairs."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        if len(set(yt)) < 2:
            continue
        f_a = f1_score(yt, pred_a[idx], zero_division=0)
        f_b = f1_score(yt, pred_b[idx], zero_division=0)
        diffs.append(f_a - f_b)
    diffs = np.array(diffs)
    return diffs.mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), (diffs > 0).mean()


def main():
    merged = pd.read_csv("merged_annotation_comparison.csv")
    filt = pd.read_csv("filtered_cpd_results_human_eval_subset.csv")
    m = merged.merge(
        filt[["annotation_id", "passes_BTI_threshold", "num_clusters",
              "passes_cluster_gate", "TED_A"]],
        on="annotation_id", how="left",
    )

    y2 = m["Annotator1_Q2_bin"].astype(int).values  # human "epistemic dissonance" label

    configs = [
        ("BTI-alone (>=P75 gate)", m["passes_BTI_threshold"].astype(int).values, m["BTI_rel_score"].values),
        ("Plurality-alone (K>=2)", m["passes_cluster_gate"].astype(int).values, m["num_clusters"].values),
        ("CPD-alone (before boilerplate fix)", m["CPD_binary_before"].values, m["CPD_strength_score"].values),
        ("CPD-alone (after boilerplate fix)", m["CPD_binary_after"].values, m["CPD_strength_score"].values),
        ("TED structural (before boilerplate fix)", m["TED_binary_before"].values, None),
        ("TED structural (after boilerplate fix)", m["TED_binary_after"].values, None),
    ]

    rows = []
    for name, pred, score in configs:
        mm = binary_metrics(y2, pred)
        rows.append(dict(method=name, n=len(y2), **mm, auc=auc_safe(y2, score)))
    rows.append(dict(method="TED_A (continuous variant)", n=len(y2),
                      precision=np.nan, recall=np.nan, f1=np.nan, note="",
                      auc=auc_safe(y2, m["TED_A"].values)))

    result = pd.DataFrame(rows)
    print("=" * 90)
    print("Corrected Table 5: components vs. independent HUMAN Q2 labels (Annotator 1, reference)")
    print("(SE / SE+BTI rows require an `se` column not present in the uploaded files -- see docstring)")
    print("=" * 90)
    print(result.to_string(index=False))

    mean_diff, lo, hi, p_win = bootstrap_f1_gap(
        y2, m["TED_binary_after"].values, m["CPD_binary_after"].values
    )
    print("\nBootstrap (5000 resamples): F1(TED) - F1(CPD-alone, post-fix)")
    print(f"  mean diff = {mean_diff:.3f}, 95% CI = [{lo:.3f}, {hi:.3f}], "
          f"P(TED F1 > CPD F1) = {p_win:.3f}")
    print("\nNOTE: with n=50, treat this as a directional check, not a robust win.")

    result.to_csv("corrected_table5_vs_human_labels.csv", index=False)
    print("\nSaved: corrected_table5_vs_human_labels.csv")


if __name__ == "__main__":
    main()
