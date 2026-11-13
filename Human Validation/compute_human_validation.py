"""
Human Validation Analysis — Supplementary Material
====================================================
TED Framework (Thematic Epistemic Dissonance) — ACML Submission

This script computes:
  1. Inter-annotator agreement (Cohen's kappa) between two annotators
  2. Precision / Recall / F1 of TED predictions vs. Annotator 1 (reference)
  3. Precision / Recall / F1 of CPD predictions vs. Annotator 1 (reference)
  4. Confusion matrices
  5. False-positive error-type breakdown (TED+ / Annotator1-negative cases)

Ground truth: Annotator 1 (first author) is treated as the reference
label, consistent with the annotation protocol (Appendix C): "the first
author's labels were treated as reference, with inter-annotator
agreement reported for transparency." Annotator 2's labels are used only
to compute Cohen's kappa, not as part of the TED/CPD evaluation itself.

Input:  human_validation_annotations.xlsx (sheet: "Annotations")
Output: printed metrics + human_validation_results.json
"""

import pandas as pd
import json
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, confusion_matrix

INPUT_XLSX = "human_validation_annotations.xlsx"
SHEET_NAME = "Annotations"

LABEL_MAP = {"Yes": 1, "No": 0, "Uncertain": -1}


def load_data(path=INPUT_XLSX, sheet=SHEET_NAME):
    df = pd.read_excel(path, sheet_name=sheet)
    for col in ["Annotator1_Q1", "Annotator1_Q2", "Annotator2_Q1", "Annotator2_Q2"]:
        df[col + "_enc"] = df[col].map(LABEL_MAP)
    return df


def kappa_excluding_uncertain(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if x != -1 and y != -1]
    if not pairs:
        return float("nan"), 0
    av, bv = zip(*pairs)
    return cohen_kappa_score(av, bv), len(pairs)


def prf_against_pipeline(reference_labels, pipeline_labels):
    """Precision/recall/F1 of pipeline predictions against a reference
    label set, excluding items where the reference is Uncertain (-1)."""
    pairs = [(h, p) for h, p in zip(reference_labels, pipeline_labels) if h != -1]
    if not pairs:
        return None
    yt, yp = zip(*pairs)
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    return {"precision": p, "recall": r, "f1": f1, "n": len(pairs),
            "confusion_matrix": cm.tolist()}


def classify_error_type(row):
    """Heuristic classification of TED+/Annotator1-negative false positives
    based on flagged pair text. The 'Manual_Error_Type' column in the
    workbook contains the final, manually verified categorization used
    in the paper; this function reproduces a first-pass approximation."""
    flagged = str(row.get("Flagged_Pairs", "")).lower()
    if flagged in ("nan", "none", ""):
        return "No flagged pair / signal-only (BTI+K driven)"
    frag_markers = ["be here", "for example", "observe for observed", "assistant"]
    if any(m in flagged for m in frag_markers) or len(flagged) < 40:
        return "Proposition extraction artifact"
    if "polarity" in flagged:
        return "Polarity detection error"
    return "NLI lexical over-trigger (manual review suggested)"


def main():
    df = load_data()

    a1_q1 = df["Annotator1_Q1_enc"].tolist()
    a2_q1 = df["Annotator2_Q1_enc"].tolist()
    a1_q2 = df["Annotator1_Q2_enc"].tolist()
    a2_q2 = df["Annotator2_Q2_enc"].tolist()

    # ── Inter-annotator agreement ───────────────────────────────────────
    kappa_q1, n_q1 = kappa_excluding_uncertain(a1_q1, a2_q1)
    kappa_q2, n_q2 = kappa_excluding_uncertain(a1_q2, a2_q2)

    print("=== Inter-Annotator Agreement ===")
    print(f"Cohen's kappa Q1 (contradiction present): {kappa_q1:.3f}  [N={n_q1}]")
    print(f"Cohen's kappa Q2 (epistemic dissonance):  {kappa_q2:.3f}  [N={n_q2}]")
    print()

    # ── TED / CPD vs. Annotator 1 (reference ground truth) ─────────────
    ted_metrics = prf_against_pipeline(a1_q2, df["TED_binary"].tolist())
    cpd_metrics = prf_against_pipeline(a1_q1, df["CPD_binary"].tolist())

    print("=== TED vs. Annotator 1 (Q2, reference label) ===")
    print(f"Precision={ted_metrics['precision']:.3f}  Recall={ted_metrics['recall']:.3f}  "
          f"F1={ted_metrics['f1']:.3f}  N={ted_metrics['n']}")
    print(f"Confusion matrix [[TN,FP],[FN,TP]]: {ted_metrics['confusion_matrix']}")
    print()

    print("=== CPD vs. Annotator 1 (Q1, reference label) ===")
    print(f"Precision={cpd_metrics['precision']:.3f}  Recall={cpd_metrics['recall']:.3f}  "
          f"F1={cpd_metrics['f1']:.3f}  N={cpd_metrics['n']}")
    print(f"Confusion matrix [[TN,FP],[FN,TP]]: {cpd_metrics['confusion_matrix']}")
    print()

    # ── False positive analysis (TED+ / Annotator1 Q2 = No) ────────────
    fp_mask = (df["TED_binary"] == 1) & (df["Annotator1_Q2"] == "No")
    fp_df = df[fp_mask].copy()
    fp_df["error_type_auto"] = fp_df.apply(classify_error_type, axis=1)

    print(f"=== False Positives: TED+ / Annotator1-negative (N={len(fp_df)}) ===")
    if "Manual_Error_Type" in fp_df.columns and fp_df["Manual_Error_Type"].notna().any():
        print("Using manually verified Manual_Error_Type column:")
        print(fp_df["Manual_Error_Type"].value_counts().to_string())
    else:
        print("Using heuristic auto-classification (no manual labels found):")
        print(fp_df["error_type_auto"].value_counts().to_string())
    print()

    # ── Save everything to JSON for reproducibility ─────────────────────
    results = {
        "kappa_q1": kappa_q1,
        "kappa_q2": kappa_q2,
        "ted_vs_annotator1": ted_metrics,
        "cpd_vs_annotator1": cpd_metrics,
        "false_positive_error_types": fp_df["Manual_Error_Type"].value_counts().to_dict()
            if "Manual_Error_Type" in fp_df.columns else {},
    }
    with open("human_validation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved human_validation_results.json")

    fp_df.to_csv("false_positive_cases.csv", index=False)
    print("Saved false_positive_cases.csv")


if __name__ == "__main__":
    main()
