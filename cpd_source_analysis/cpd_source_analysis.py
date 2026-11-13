"""
CPD Source Characterization
============================
Analyzes what mechanism (explicit polarity opposition vs. NLI-based semantic
contradiction) is driving each CPD-positive detection across all four models.

Input: the four "complete_final_results_<model>.csv" files (one row per prompt,
per model), each containing a `contradiction_summary` column with entries like:

    ['prop a text' vs 'prop b text' | nli:0.888]; ['prop c' vs 'prop d' | polarity]

Outputs three tables:
  Option A - per-prompt: for each CPD-positive prompt, which source(s) fired
             (polarity-only / nli-only / both)
  Option B - per-pair: raw count of polarity vs nli contradiction pairs
             (NOTE: contradiction_summary is truncated to the first 5 pairs
             per prompt in the pipeline, so Option B slightly undercounts
             prompts with >5 flagged pairs -- see caveat printed at runtime)
  Option C - avg / median strength by source (CPD_strength per prompt-level
             category, and NLI similarity score for nli-driven pairs)
"""
import re
import pandas as pd

FILES = {
    'Llama-2-7b-chat-hf': '',
    'Mistral-7B-Instruct-v0.2': '',
    'Qwen3-8B': '',
    'gemma-2-9b-it': '',
}

PAIR_RE = re.compile(r"\|\s*(polarity|nli:([0-9.]+))\s*\]")


def parse_pairs(summary):
    """Return list of ('polarity', None) or ('nli', score) tuples for one prompt."""
    if pd.isna(summary) or summary == '':
        return []
    out = []
    for m in PAIR_RE.finditer(summary):
        if m.group(1) == 'polarity':
            out.append(('polarity', None))
        else:
            out.append(('nli', float(m.group(2))))
    return out


def main():
    dfs = []
    for model, path in FILES.items():
        df = pd.read_csv(path)
        df['model_name'] = model  # normalize in case column already exists but differs
        dfs.append(df)
    df_all = pd.concat(dfs, ignore_index=True)

    cpd_pos = df_all[df_all['CPD_binary'] == 1].copy()
    cpd_pos['pairs'] = cpd_pos['contradiction_summary'].apply(parse_pairs)

    # ---- truncation caveat ----
    n_at_cap = (cpd_pos['pairs'].apply(len) == 5).sum()
    print(f"CPD-positive prompts: {len(cpd_pos)} / {len(df_all)} total")
    print(f"NOTE: contradiction_summary is capped at 5 pairs/prompt in the pipeline.")
    print(f"      {n_at_cap} prompt(s) hit this cap -> Option B counts are a lower bound for those.\n")

    # ---------------- Option A: per-prompt source classification ----------------
    def classify_prompt(pairs):
        methods = {p[0] for p in pairs}
        if methods == {'polarity'}:
            return 'polarity_only'
        if methods == {'nli'}:
            return 'nli_only'
        if methods == {'polarity', 'nli'}:
            return 'both'
        return 'none'  # CPD positive but summary empty/unparsed (edge case)

    cpd_pos['prompt_source'] = cpd_pos['pairs'].apply(classify_prompt)
    a_counts = cpd_pos['prompt_source'].value_counts()
    a_pct = (a_counts / len(cpd_pos) * 100).round(1)
    table_a = pd.DataFrame({'Count': a_counts, 'Percent': a_pct})
    print("=== Option A: per-prompt CPD detection source ===")
    print(table_a, "\n")

    # ---------------- Option B: per-pair counts ----------------
    all_pairs = [p for pairs in cpd_pos['pairs'] for p in pairs]
    n_polarity = sum(1 for p in all_pairs if p[0] == 'polarity')
    n_nli = sum(1 for p in all_pairs if p[0] == 'nli')
    n_total_pairs = len(all_pairs)
    table_b = pd.DataFrame({
        'Source': ['Polarity', 'NLI'],
        'Count': [n_polarity, n_nli],
        'Percent': [round(n_polarity / n_total_pairs * 100, 1),
                    round(n_nli / n_total_pairs * 100, 1)],
    })
    print("=== Option B: per-pair CPD detection source ===")
    print(table_b, "\n")

    # ---------------- Option C: strength by source ----------------
    # C1: avg CPD_strength (prompt-level score) grouped by which source(s) fired
    c1 = cpd_pos.groupby('prompt_source')['CPD_strength'].agg(['mean', 'median', 'count']).round(4)
    print("=== Option C1: avg/median CPD_strength by prompt-level source category ===")
    print(c1, "\n")

    # C2: avg/median raw NLI similarity score, for nli-driven pairs only
    nli_scores = [p[1] for p in all_pairs if p[0] == 'nli']
    if nli_scores:
        s = pd.Series(nli_scores)
        print("=== Option C2: NLI pair-level similarity score (nli-flagged pairs only) ===")
        print(f"mean={s.mean():.4f}  median={s.median():.4f}  n={len(s)}\n")

    # ---------------- breakdown by model (useful appendix table) ----------------
    by_model = cpd_pos.groupby(['model_name', 'prompt_source']).size().unstack(fill_value=0)
    print("=== Breakdown by model (Option A, per-model) ===")
    print(by_model, "\n")

    # save everything
    table_a.to_csv('/mnt/user-data/outputs/cpd_source_option_a_per_prompt.csv')
    table_b.to_csv('/mnt/user-data/outputs/cpd_source_option_b_per_pair.csv', index=False)
    c1.to_csv('/mnt/user-data/outputs/cpd_source_option_c_strength.csv')
    by_model.to_csv('/mnt/user-data/outputs/cpd_source_by_model.csv')
    cpd_pos[['prompt_id', 'model_name', 'Domain', 'CPD_strength', 'polarity_flip_count',
             'prompt_source', 'contradiction_summary']].to_csv(
        '/mnt/user-data/outputs/cpd_positive_prompts_detail.csv', index=False)
    print("Saved: cpd_source_option_a_per_prompt.csv, cpd_source_option_b_per_pair.csv, "
          "cpd_source_option_c_strength.csv, cpd_source_by_model.csv, "
          "cpd_positive_prompts_detail.csv")


if __name__ == '__main__':
    main()
