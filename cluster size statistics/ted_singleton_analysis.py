import pickle
import glob
import os
from collections import Counter
import pandas as pd

# ---------------------------------------------------------------------------
# 1. CONFIG — edit paths here if needed
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    "llama":   {
        "csv": "complete_final_results_llama.csv",
        "checkpoint_dir": "llama/checkpoints_llama/Llama-2-7b-chat-hf",
    },
    "mistral": {
        "csv": "complete_final_results_mistral.csv",
        "checkpoint_dir": "mistral/checkpoints_mistral/Mistral-7B-Instruct-v0.2",
    },
    "qwen3":   {
        "csv": "complete_final_results_qwen.csv",
        "checkpoint_dir": "qwen3/checkpoints_qwen3/Qwen3-8B",
    },
    "gemma2":  {
        "csv": "complete_final_results_gemma.csv",
        "checkpoint_dir": "gemma2/checkpoints_gemma2/gemma-2-9b-it",
    },
}

TED_COLUMN = "TED_structural_binary"
PROMPT_ID_COLUMN = "prompt_id"


# ---------------------------------------------------------------------------
# 2. Per-prompt cluster stats
# ---------------------------------------------------------------------------
def load_cluster_labels(checkpoint_dir, prompt_id):
    """Load the length-20 cluster_labels list for one prompt."""
    path = os.path.join(checkpoint_dir, f"p_{prompt_id}.pkl")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["layer3"]["cluster_labels"]


def cluster_stats_from_labels(labels):
    """Given a list of cluster labels (one per generation), compute stats."""
    sizes = sorted(Counter(labels).values(), reverse=True)
    n_generations = len(labels)
    K = len(sizes)
    singleton_sizes = [s for s in sizes if s == 1]
    n_singletons = len(singleton_sizes)
    singleton_responses = sum(singleton_sizes)
    largest = sizes[0] if sizes else 0
    second_largest = sizes[1] if len(sizes) > 1 else 0
    supported_sizes = [s for s in sizes if s >= 2]
    has_two_supported_clusters = len(supported_sizes) >= 2

    return {
        "K": K,
        "sizes": sizes,
        "n_singletons": n_singletons,
        "singleton_responses": singleton_responses,
        "pct_singleton_responses": 100.0 * singleton_responses / n_generations,
        "largest_cluster": largest,
        "second_largest_cluster": second_largest,
        "has_two_supported_clusters": has_two_supported_clusters,
        "n_generations": n_generations,
    }


# ---------------------------------------------------------------------------
# 3. Run analysis for one model
# ---------------------------------------------------------------------------
def analyze_model(model_name, csv_path, checkpoint_dir):
    df = pd.read_csv(csv_path)

    if TED_COLUMN not in df.columns:
        raise ValueError(f"{csv_path} has no column '{TED_COLUMN}'. "
                          f"Available columns: {list(df.columns)}")

    ted_positive = df[df[TED_COLUMN] == 1].copy()

    rows = []
    missing = []
    for _, row in ted_positive.iterrows():
        pid = row[PROMPT_ID_COLUMN]
        labels = load_cluster_labels(checkpoint_dir, pid)
        if labels is None:
            missing.append(pid)
            continue
        stats = cluster_stats_from_labels(labels)
        stats["prompt_id"] = pid
        rows.append(stats)

    if missing:
        print(f"  [warning] {len(missing)} TED-positive prompt(s) had no matching "
              f"checkpoint file and were skipped: {missing}")

    result_df = pd.DataFrame(rows)
    return result_df


def summarize(result_df, model_name):
    n = len(result_df)
    if n == 0:
        print(f"\n=== {model_name}: no TED-positive prompts found ===")
        return None

    n_supported = result_df["has_two_supported_clusters"].sum()
    n_singleton_only = n - n_supported

    summary = {
        "model": model_name,
        "n_ted_positive": n,
        "mean_K": result_df["K"].mean(),
        "mean_largest": result_df["largest_cluster"].mean(),
        "mean_second_largest": result_df["second_largest_cluster"].mean(),
        "mean_n_singletons": result_df["n_singletons"].mean(),
        "mean_singleton_responses": result_df["singleton_responses"].mean(),
        "n_with_2plus_supported_clusters": int(n_supported),
        "pct_with_2plus_supported_clusters": 100.0 * n_supported / n,
        "n_singleton_only": int(n_singleton_only),
        "pct_singleton_only": 100.0 * n_singleton_only / n,
    }

    print(f"\n=== {model_name} ===")
    print(f"TED-positive prompts: {summary['n_ted_positive']}")
    print(f"Mean clusters:                 {summary['mean_K']:.2f}")
    print(f"Mean largest cluster:          {summary['mean_largest']:.2f}")
    print(f"Mean second-largest cluster:   {summary['mean_second_largest']:.2f}")
    print(f"Mean singleton clusters:       {summary['mean_n_singletons']:.2f}")
    print(f"Mean singleton responses:      {summary['mean_singleton_responses']:.2f}")
    print(f"Prompts with >=2 supported clusters (size>=2): "
          f"{summary['n_with_2plus_supported_clusters']}/{n} "
          f"({summary['pct_with_2plus_supported_clusters']:.0f}%)")
    print(f"Prompts relying only on singleton plurality: "
          f"{summary['n_singleton_only']}/{n} "
          f"({summary['pct_singleton_only']:.0f}%)")

    return summary


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main():
    all_summaries = []
    all_details = {}

    for model_name, cfg in MODEL_CONFIGS.items():
        if not os.path.exists(cfg["csv"]):
            print(f"[skip] {model_name}: CSV not found at {cfg['csv']}")
            continue
        if not os.path.isdir(cfg["checkpoint_dir"]):
            print(f"[skip] {model_name}: checkpoint dir not found at {cfg['checkpoint_dir']}")
            continue

        result_df = analyze_model(model_name, cfg["csv"], cfg["checkpoint_dir"])
        all_details[model_name] = result_df
        summary = summarize(result_df, model_name)
        if summary:
            all_summaries.append(summary)

    # Combined summary across all models
    if all_details:
        combined = pd.concat(
            [df.assign(model=m) for m, df in all_details.items()],
            ignore_index=True
        )
        print("\n" + "=" * 60)
        print("COMBINED ACROSS ALL MODELS")
        print("=" * 60)
        summarize(combined, "ALL MODELS COMBINED")

        combined.to_csv("ted_singleton_analysis_detailed.csv", index=False)
        print("\nPer-prompt detail written to: ted_singleton_analysis_detailed.csv")

    if all_summaries:
        summary_df = pd.DataFrame(all_summaries)
        summary_df.to_csv("ted_singleton_analysis_summary.csv", index=False)
        print("Per-model summary written to: ted_singleton_analysis_summary.csv")


if __name__ == "__main__":
    main()
