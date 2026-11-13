"""
Appendix D — Singleton-Cluster Summary Table
=============================================
Reads the per-prompt detail produced by ted_singleton_analysis.py
(ted_singleton_analysis_detailed.csv) and reduces it to the four
publishable numbers:

    1. Mean singleton response %      (mean of pct_singleton_responses)
    2. Median singleton response %    (median of pct_singleton_responses)
    3. % of TED-positive prompts with >=2 supported clusters
    4. Maximum singleton response %

Also prints the one-sentence Appendix D robustness statement.

Usage:
    python appendix_d_summary.py
(assumes ted_singleton_analysis_detailed.csv is in the same directory;
 pass a different path as the first CLI arg if needed)
"""

import sys
import pandas as pd

DETAIL_CSV = sys.argv[1] if len(sys.argv) > 1 else "ted_singleton_analysis_detailed.csv"


def four_number_summary(df):
    return {
        "mean_singleton_pct": df["pct_singleton_responses"].mean(),
        "median_singleton_pct": df["pct_singleton_responses"].median(),
        "pct_with_2plus_supported_clusters": 100.0 * df["has_two_supported_clusters"].mean(),
        "max_singleton_pct": df["pct_singleton_responses"].max(),
        "n_prompts": len(df),
    }


def print_table(name, stats):
    print(f"\n=== {name} (n={stats['n_prompts']} TED-positive prompts) ===")
    print(f"{'Statistic':<45}{'Value':>10}")
    print(f"{'-'*55}")
    print(f"{'Mean singleton responses':<45}{stats['mean_singleton_pct']:>9.1f}%")
    print(f"{'Median singleton responses':<45}{stats['median_singleton_pct']:>9.1f}%")
    print(f"{'TED prompts with >=2 supported clusters':<45}{stats['pct_with_2plus_supported_clusters']:>9.1f}%")
    print(f"{'Maximum singleton responses':<45}{stats['max_singleton_pct']:>9.1f}%")


def main():
    df = pd.read_csv(DETAIL_CSV)

    # Overall, across all models
    overall = four_number_summary(df)
    print_table("ALL MODELS COMBINED", overall)

    # Per model, for the appendix table / robustness check across models
    per_model_rows = []
    for model, sub in df.groupby("model"):
        stats = four_number_summary(sub)
        stats["model"] = model
        per_model_rows.append(stats)
        print_table(model, stats)

    # Write a tidy summary table (overall + per-model) to CSV
    out_rows = [{"model": "ALL", **overall}] + per_model_rows
    out_df = pd.DataFrame(out_rows)[
        ["model", "n_prompts", "mean_singleton_pct", "median_singleton_pct",
         "pct_with_2plus_supported_clusters", "max_singleton_pct"]
    ]
    out_path = "appendix_d_summary_table.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSummary table written to: {out_path}")

    # The one-sentence robustness statement, auto-filled with the real numbers
    pct = overall["pct_with_2plus_supported_clusters"]
    majority_or_most = "the majority" if pct > 50 else "a substantial share"
    sentence = (
        f"Across TED-positive prompts, {majority_or_most} "
        f"({pct:.0f}%) contained at least two semantic clusters supported by "
        f"multiple generations, indicating that TED typically arises from "
        f"competing recurring semantic modes rather than isolated singleton "
        f"outliers."
    )
    print("\n--- Appendix D sentence (auto-filled) ---")
    print(sentence)


if __name__ == "__main__":
    main()
