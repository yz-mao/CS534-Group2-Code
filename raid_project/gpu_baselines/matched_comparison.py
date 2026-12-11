"""Matched-ID comparison of every detector (report Tables 6, 7 and 9), with the selected model.

Table 6 (per held-out environment) now shows the *selected* L2 character+linguistic model
(``hash_no_word``) next to the full-stack L2 (``hash_all``) the stored LM exports were originally
matched to, plus MLP char+ling, fine-tuned RoBERTa, Ghostbuster-style and Binoculars. Every macro
average is reported as mean +/- SD across held-out environments (ddof=1) with the worst
environment. Rows are asserted to be identical across detectors for each environment.

Table 9 (common 336-document subset, zero_shot_llm.py) compares the same detectors and the zero-shot
judges on identical documents: the seen-environment AUROC uses ID predictions on all 336 rows; the
generator (domain) macro uses, for each held-out generator (domain), the subset rows of that slice
scored by the model trained without it. Untrained detectors (Binoculars, judges) use the same scores
in every slice. Human FPR uses each method's own fixed decision rule on the ID rows.

Usage (from CS534_Codex/): python raid_project/gpu_baselines/matched_comparison.py
Outputs: raid_project/gpu_baselines/matched_comparison_seed42/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shift_common import P, SETTINGS, atomic_csv, fmt_pm, macro_table, tpr_at_fpr  # noqa: E402

OUT = P / "gpu_baselines/matched_comparison_seed42"
GB = P / "gpu_baselines/ghostbuster_style_seed42_v1/predictions.csv.gz"
BINO = P / "gpu_baselines/binoculars_seed42_v1/predictions.csv.gz"
BINO_THRESHOLD = 0.8536432310785527  # official Binoculars low-FPR threshold (binoculars_raid.py)
ROBERTA = P / "gpu_baselines/roberta_seed42_v1"
ZERO = P / "gpu_baselines/zero_shot_seed42_v1"
SEEDRUN = P / "char_ling_seed_runs/seed_42"
COLS = ["setting", "held", "id", "y", "score", "decision"]


def primary(model, features):
    cov = pd.read_csv(P / "prediction_coverage.csv")
    cov = cov[cov.model.eq(model) & cov.features.eq(features) & cov.usable]
    if len(cov) != 20: raise AssertionError(f"{model}/{features}: {len(cov)} usable environments")
    parts = []
    for r in cov.itertuples():
        f = pd.read_csv(P / r.selected_file)
        parts.append(f[f.setting.eq(r.setting) & f.held.eq(r.held) & f.model.eq(model) & f.features.eq(features)])
    out = pd.concat(parts); return out.assign(decision=out.score >= .5)[COLS]


def from_dir(directory, pattern, filt=None):
    files = sorted(directory.glob(pattern))
    if not files: return None
    out = pd.concat(pd.read_csv(f) for f in files)
    if filt is not None: out = filt(out)
    return out.assign(decision=out.score >= .5)[COLS]


def untrained(scores, decision, reference):
    """Slice one fixed score per document into every environment defined by ``reference``."""
    s = pd.DataFrame({"id": scores.index, "score": scores.to_numpy(), "decision": decision.to_numpy()})
    return reference[["setting", "held", "id", "y"]].merge(s, on="id", how="left", validate="many_to_one")[COLS]


def load_detectors():
    det = {"L2 char+ling (selected)": primary("L2", "hash_no_word"), "L2 full stack": primary("L2", "hash_all")}
    ref = det["L2 char+ling (selected)"]
    mlp = from_dir(SEEDRUN, "pred_*_MLP_hash_no_word.csv.gz")
    if mlp is not None: det["MLP char+ling"] = mlp
    rob = from_dir(ROBERTA, "pred_*.csv.gz")
    if rob is not None: det["RoBERTa-base fine-tuned"] = rob
    gb = pd.read_csv(GB); det["Ghostbuster-style"] = gb.assign(decision=gb.score >= .5)[COLS]
    b = pd.read_csv(BINO).set_index("id")
    det["Binoculars"] = untrained(b.ai_score, b.native_score < BINO_THRESHOLD, ref)
    for f in sorted(ZERO.glob("pred_test_*.csv.gz")):  # zero-shot judges scored on the full test split
        z = pd.read_csv(f).set_index("id"); det[f"Zero-shot {f.name[10:-7]}"] = untrained(z.score, z.score > 0, ref)
    return det, ref


def per_environment(det, ref):
    rows = []
    for name, d in det.items():
        for (setting, held), r in ref.groupby(["setting", "held"], sort=False):
            g = d[d.setting.eq(setting) & d.held.eq(held)].set_index("id")
            if len(g) == 0: continue
            if set(g.index) != set(r.id) or g.score.isna().any(): raise AssertionError(f"{name} {setting}/{held}: rows differ")
            g = g.loc[r.id]
            if not np.array_equal(g.y.to_numpy(), r.y.to_numpy()): raise AssertionError(f"{name}: labels differ")
            rows.append(dict(detector=name, setting=setting, held=held, n=len(g), auc=roc_auc_score(g.y, g.score),
                             tpr_at_5fpr=tpr_at_fpr(g.y, g.score), human_fpr=g.decision[g.y.eq(0)].mean()))
    return pd.DataFrame(rows)


def table6_markdown(env):
    lines = []
    for setting, label in [("Generator OOD", "Held-out generator"), ("Domain OOD", "Held-out domain")]:
        e = env[env.setting.eq(setting)]; piv = e.pivot(index="held", columns="detector", values="auc")[e.detector.unique()]
        best = piv.idxmax(axis=1)
        lines += [f"\n### {label} (AUROC; bold = best in row)\n", "| " + label + " | " + " | ".join(piv.columns) + " |",
                  "|---" * (len(piv.columns) + 1) + "|"]
        for held, row in piv.iterrows():
            lines.append(f"| {held} | " + " | ".join(f"**{v:.3f}**" if c == best[held] else f"{v:.3f}" for c, v in row.items()) + " |")
        m = macro_table(e.rename(columns={"detector": "model"}), by=("model",)).set_index("model").loc[piv.columns]
        lines.append("| Macro ± SD | " + " | ".join(fmt_pm(r.macro, r.env_sd) for r in m.itertuples()) + " |")
        lines.append("| Worst | " + " | ".join(f"{r.worst:.3f} ({r.worst_env})" for r in m.itertuples()) + " |")
    return "\n".join(lines) + "\n"


def summary(env):
    m = macro_table(env.rename(columns={"detector": "model"}), by=("model",))
    t = macro_table(env.rename(columns={"detector": "model"}), by=("model",), value="tpr_at_5fpr")
    out = m.merge(t[["model", "setting", "macro", "env_sd"]], on=["model", "setting"], suffixes=("", "_tpr5"))
    out["auc_macro_pm_sd"] = [fmt_pm(a, b) for a, b in zip(out.macro, out.env_sd)]
    out["tpr5_macro_pm_sd"] = [fmt_pm(a, b) for a, b in zip(out.macro_tpr5, out.env_sd_tpr5)]
    return out.rename(columns={"model": "detector"})


def common_subset(det):
    path = ZERO / "common_subset_ids.csv"
    if not path.exists(): return None
    sub = pd.read_csv(path); judges = {}
    for f in sorted(ZERO.glob("pred_subset_*.csv.gz")):
        z = pd.read_csv(f).set_index("id"); judges[f"Zero-shot {f.name[12:-7]}"] = z
    rows = []
    allnames = list(det) + list(judges)
    for name in allnames:
        if name in judges:
            z = judges[name].loc[sub.id]; s = sub.assign(score=z.score.to_numpy(), decision=z.score.to_numpy() > 0)
            sliced = {("ID", "all"): s}
            sliced.update({("Generator OOD", g): s[s.model.isin(["human", g])] for g in sorted(set(s.model) - {"human"})})
            sliced.update({("Domain OOD", d): s[s.domain.eq(d)] for d in sorted(set(s.domain))})
        else:
            d = det[name]; sliced = {}
            for (setting, held), g in d.groupby(["setting", "held"]):
                g = g[g.id.isin(sub.id)]
                if len(g): sliced[setting, held] = g
            if len(sliced) != 20: continue
        rec = dict(detector=name)
        for setting in SETTINGS:
            aucs = [roc_auc_score(g.y, g.score) for (st, _), g in sliced.items() if st == setting]
            rec[setting] = fmt_pm(np.mean(aucs), np.std(aucs, ddof=1) if len(aucs) > 1 else np.nan)
            rec[setting + " (n_env)"] = len(aucs)
        i = sliced["ID", "all"]; rec["Human FPR (ID rule)"] = f"{100 * i.decision[i.y.eq(0)].mean():.1f}%"
        rec["n_docs"] = len(i); rows.append(rec)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det, ref = load_detectors(); env = per_environment(det, ref)
    atomic_csv(env, OUT / "per_environment.csv")
    s = summary(env); atomic_csv(s, OUT / "macro_summary.csv")
    md = "# Matched-ID comparison, seed 42 (macro = mean ± SD across held-out environments)\n"
    piv = s.pivot(index="detector", columns="setting", values="auc_macro_pm_sd").reindex(columns=SETTINGS).loc[list(det)]
    tp = s.pivot(index="detector", columns="setting", values="tpr5_macro_pm_sd").reindex(columns=SETTINGS).loc[list(det)]
    md += "\n## AUROC\n\n" + piv.to_markdown(disable_numparse=True) + "\n\n## TPR at 5% FPR\n\n" + tp.to_markdown(disable_numparse=True) + "\n" + table6_markdown(env)
    cs = common_subset(det)
    if cs is not None:
        atomic_csv(cs, OUT / "common_subset_table.csv")
        md += "\n## Common 336-document subset (AUROC, macro ± SD across environments)\n\n" + cs.to_markdown(index=False, disable_numparse=True) + "\n"
    (OUT / "tables.md").write_text(md); print(md)


if __name__ == "__main__":
    main()
