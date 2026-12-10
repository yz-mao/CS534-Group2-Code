"""Summarise char_ling_seeds.py: four-seed stability of L2/RF/MLP on character+linguistic features.

* Verifies the seed-42 L2 rows reproduce raid_project/metrics.csv (hash_no_word) exactly.
* Per seed: macro AUROC (and TPR at 5% FPR) mean +/- SD across held-out environments.
* Across seeds: mean +/- SD of the per-seed macro.
* Paired MLP - L2 and RF - L2 macro differences on identical rows, per seed, with a source-grouped
  bootstrap 95% CI (1,000 replicates).

Usage (from CS534_Codex/): python raid_project/summarize_char_ling_seeds.py
Outputs: raid_project/char_ling_seed_runs/{per_seed_macro.csv,across_seed_summary.csv,paired_differences.csv,summary.md}
         raid_project/figures/20_char_ling_seed_stability.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from shift_common import P, SETTINGS, atomic_csv, fmt_pm, grouped_bootstrap_macro_diff, macro_table

RUNS = P / "char_ling_seed_runs"
EXPECTED = {"ID": 1, "Generator OOD": 11, "Domain OOD": 8}


def load():
    m = pd.concat([pd.read_csv(f) for f in sorted(RUNS.glob("seed_*/metrics.csv"))], ignore_index=True)
    cnt = m.groupby(["seed", "model", "setting"]).size()
    incomplete = cnt[cnt != cnt.index.get_level_values("setting").map(EXPECTED)]
    if len(incomplete): print("WARNING incomplete coverage (excluded):\n", incomplete.to_string())
    ok = cnt[cnt == cnt.index.get_level_values("setting").map(EXPECTED)].reset_index()[["seed", "model", "setting"]]
    complete = ok.groupby(["seed", "model"]).size().loc[lambda s: s == 3].reset_index()[["seed", "model"]]
    return m.merge(complete, on=["seed", "model"])


def check_seed42(m):
    ref = pd.read_csv(P / "metrics.csv"); ref = ref[ref.model.eq("L2") & ref.features.eq("hash_no_word")]
    new = m[m.seed.eq(42) & m.model.eq("L2")]
    if new.empty: return "seed-42 L2 not available"
    j = new.merge(ref, on=["setting", "held"], suffixes=("", "_ref"))
    diff = (j.auc - j.auc_ref).abs().max()
    # liblinear (random_state unset, as in resume.py) shuffles with NumPy's global RNG, so the order of
    # fits can move AUROC in the 5th decimal; the selected C must match exactly.
    if len(j) != 20 or diff > 1e-4 or (j.param.astype(float) != j.param_ref.astype(float)).any():
        raise AssertionError(f"seed-42 L2 does not reproduce metrics.csv (max diff {diff})")
    return (f"seed-42 L2 char+ling reproduces metrics.csv on all 20 environments: identical selected C, "
            f"max |AUROC diff| = {diff:.1e} (liblinear global-RNG shuffling)")


def preds(seed, model, setting):
    out = {}
    for f in sorted((RUNS / f"seed_{seed}").glob(f"pred_{setting.replace(' ', '_')}_*_{model}_hash_no_word.csv.gz")):
        d = pd.read_csv(f); out[d.held.iloc[0]] = d[["id", "source_id", "y", "score"]]
    return out


def main():
    m = load(); msg = check_seed42(m); print(msg)
    per_seed = macro_table(m, by=("seed", "model"))
    tpr = macro_table(m, by=("seed", "model"), value="tpr_at_5fpr")[["seed", "model", "setting", "macro", "env_sd"]]
    per_seed = per_seed.merge(tpr, on=["seed", "model", "setting"], suffixes=("", "_tpr5"))
    atomic_csv(per_seed, RUNS / "per_seed_macro.csv")

    across = per_seed.groupby(["model", "setting"]).agg(n_seeds=("seed", "nunique"), seed_mean=("macro", "mean"),
                                                        seed_sd=("macro", "std"), mean_env_sd=("env_sd", "mean"),
                                                        tpr5_seed_mean=("macro_tpr5", "mean"), tpr5_seed_sd=("macro_tpr5", "std")).reset_index()
    atomic_csv(across, RUNS / "across_seed_summary.csv")

    rows = []
    for seed in sorted(m.seed.unique()):
        for other in ("MLP", "RF"):
            for setting in SETTINGS:
                a, b = preds(seed, other, setting), preds(seed, "L2", setting)
                if len(a) != EXPECTED[setting] or len(b) != EXPECTED[setting]: continue
                est = np.mean([roc_auc_score(a[k].y, a[k].score) - roc_auc_score(b[k].y, b[k].score) for k in a])
                lo, hi = grouped_bootstrap_macro_diff(a, b, reps=1000, seed=seed)
                rows.append(dict(seed=seed, comparison=f"{other} - L2", setting=setting, diff=est, ci_low=lo, ci_high=hi,
                                 excludes_zero=bool(lo > 0 or hi < 0)))
    paired = pd.DataFrame(rows); atomic_csv(paired, RUNS / "paired_differences.csv")

    md = ["# Character+linguistic features across four source splits\n", msg + "\n",
          "## Macro AUROC: mean ± SD across seeds of the per-seed macro (in brackets: mean SD across held-out environments)\n",
          "| Model | " + " | ".join(SETTINGS) + " |", "|---|---|---|---|"]
    for model in ["L2", "MLP", "RF"]:
        a = across[across.model.eq(model)].set_index("setting")
        if a.empty: continue
        md.append(f"| {model} | " + " | ".join(f"{fmt_pm(a.loc[s, 'seed_mean'], a.loc[s, 'seed_sd'])} [env SD {a.loc[s, 'mean_env_sd']:.3f}]"
                                                if s != "ID" else fmt_pm(a.loc[s, "seed_mean"], a.loc[s, "seed_sd"]) for s in SETTINGS) + " |")
    md += ["\n## TPR at 5% FPR (mean ± SD across seeds)\n", "| Model | " + " | ".join(SETTINGS) + " |", "|---|---|---|---|"]
    for model in ["L2", "MLP", "RF"]:
        a = across[across.model.eq(model)].set_index("setting")
        if not a.empty: md.append(f"| {model} | " + " | ".join(fmt_pm(a.loc[s, "tpr5_seed_mean"], a.loc[s, "tpr5_seed_sd"]) for s in SETTINGS) + " |")
    md += ["\n## Per seed: macro ± SD across held-out environments\n", "| Seed | Model | " + " | ".join(SETTINGS) + " |", "|---|---|---|---|---|"]
    for (seed, model), g in per_seed.groupby(["seed", "model"]):
        g = g.set_index("setting"); md.append(f"| {seed} | {model} | " + " | ".join(fmt_pm(g.loc[s, "macro"], g.loc[s, "env_sd"]) for s in SETTINGS) + " |")
    if len(paired):
        md += ["\n## Paired differences on identical rows (source-grouped bootstrap 95% CI)\n",
               "| Seed | Comparison | Setting | Δ macro AUROC | 95% CI |", "|---|---|---|---|---|"]
        md += [f"| {r.seed} | {r.comparison} | {r.setting} | {r.diff:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] |" for r in paired.itertuples()]
    (RUNS / "summary.md").write_text("\n".join(md) + "\n"); print("\n".join(md))

    (P / "figures").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, s in zip(axes, SETTINGS):
        for model, mk in [("L2", "s"), ("MLP", "o"), ("RF", "^")]:
            v = per_seed[per_seed.model.eq(model) & per_seed.setting.eq(s)].sort_values("seed")
            if len(v): ax.errorbar(v.seed.astype(str), v.macro, yerr=v.env_sd.fillna(0), marker=mk, capsize=3, label=model, alpha=.85)
        ax.set_title({"ID": "Seen environment"}.get(s, s)); ax.set_xlabel("Split/CV seed"); ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Macro AUROC (± SD across envs)"); axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Character + linguistic features: four-seed stability"); fig.tight_layout()
    fig.savefig(P / "figures/20_char_ling_seed_stability.png", dpi=200, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
