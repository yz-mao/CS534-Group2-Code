"""Shared, seed-parameterised pipeline for the post-feedback experiments.

This module reproduces the exact seed-42 protocol of ``resume.py`` /
``char_tfidf.py`` (same cleaning, split, StratifiedGroupKFold folds, fold-local
scaling and TF-IDF, balanced undersampling, hyperparameter grids and
classifiers) but with the seed exposed so the same code runs seeds 7/21/84,
and with an optional text transform for the formatting ablation.

Data root: ``$CS534_ROOT`` if set, else the parent of this folder
(``CS534_Codex/``), which must contain ``raid_subset.csv`` and the caches
``raid_project/ling_cache.npy``, ``raid_project/hash_word.npz`` and
``raid_project/char_chunk_*.npz``.
"""
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, load_npz, vstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("CS534_ROOT", Path(__file__).resolve().parents[1])).resolve()
P = ROOT / "raid_project"

STYLE = ["log_words", "log_chars", "sentence_mean", "sentence_std", "word_mean", "uppercase", "digits",
         "comma", "period", "question", "exclamation", "newline", "readability_proxy"]
LEXICAL = ["log_vocab", "type_token_ratio", "stopword_rate", "hapax_rate", "bigram_repeat", "trigram_repeat"]
LING = STYLE + LEXICAL

# Feature-set names follow metrics.csv: hash_no_word = character hash + 19 linguistic ("char+ling",
# the selected representation); hash_all = full stack (linguistic + word hash + character hash).
FEATURE_SETS = {"hash_no_word": ("ling", "char"), "hash_all": ("ling", "word", "char"),
                "hash_char": ("char",), "ling": ("ling",)}
PARS = {"L2": [.1, 1, 10], "L1": [.1, 1, 10], "RF": [8, None], "MLP": [.001, .01]}
SETTINGS = ["ID", "Generator OOD", "Domain OOD"]


def load_data(path=None):
    data = pd.read_csv(path or ROOT / "raid_subset.csv")
    data = data.dropna(subset=["generation", "source_id"]).copy()
    data["norm"] = data.generation.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    bad = data.groupby("norm").source_id.nunique()
    data = data[~data.norm.isin(bad[bad > 1].index)]
    data = data.drop_duplicates(["source_id", "norm", "model"]).reset_index(drop=True)
    data["y"] = (data.model != "human").astype(int)
    if len(data) != 27_994:
        raise AssertionError(f"Expected 27,994 clean rows, got {len(data)}")
    return data


def extract_ling(text):
    """Identical to ``extract`` in run.py/resume.py (19 handcrafted statistics)."""
    w = re.findall(r"\b[\w']+\b", text.lower()); n = max(1, len(w)); c = max(1, len(text)); co = Counter(w)
    s = [len(z.split()) for z in re.split(r"[.!?]+", text) if z.strip()] or [0]
    a = np.mean([len(z) for z in w]) if w else 0

    def rep(k):
        g = list(zip(*(w[j:] for j in range(k)))); return 1 - len(set(g)) / len(g) if g else 0
    return [np.log1p(len(w)), np.log1p(len(text)), np.mean(s), np.std(s), a,
            sum(z.isupper() for z in text) / c, sum(z.isdigit() for z in text) / c,
            *[text.count(z) / c for z in [",", ".", "?", "!", "\n"]], 4.71 * a + .5 * np.mean(s) - 21.43,
            np.log1p(len(co)), len(co) / n, sum(z in ENGLISH_STOP_WORDS for z in w) / n,
            sum(v == 1 for v in co.values()) / n, rep(2), rep(3)]


def hash_texts(texts, analyzer):
    v = HashingVectorizer(analyzer=analyzer, ngram_range=(1, 2) if analyzer == "word" else (3, 4),
                          n_features=8192, alternate_sign=False, norm=None, dtype=np.float32)
    return vstack([v.transform(texts[i:i + 1000]) for i in range(0, len(texts), 1000)], format="csr")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_caches(blocks=("ling", "char")):
    """Original seed-42 caches, row-aligned with ``load_data()``."""
    out = {}
    if "ling" in blocks:
        out["ling"] = np.load(P / "ling_cache.npy")
    if "word" in blocks:
        out["word"] = load_npz(P / "hash_word.npz").tocsr()
    if "char" in blocks:
        out["char"] = vstack([load_npz(p) for p in sorted(P.glob("char_chunk_*.npz"))], format="csr")
    for k, v in out.items():
        if v.shape[0] != 27_994:
            raise AssertionError(f"{k} cache has {v.shape[0]} rows")
    return out


def build_split(data, seed):
    """Source-grouped 80/20 split stratified by domain (identical to run.py for seed 42)."""
    rng = np.random.default_rng(seed); test_sources = set()
    for _, g in data.groupby("domain"):
        ids = g.source_id.unique(); test_sources.update(rng.choice(ids, int(len(ids) * .2), replace=False))
    test = data.source_id.isin(test_sources).to_numpy()
    return np.flatnonzero(~test), np.flatnonzero(test)


def jobs(data, train, test, settings=SETTINGS):
    M, D = data.model.to_numpy(), data.domain.to_numpy(); out = []
    if "ID" in settings:
        out.append(("ID", "all", train, test))
    if "Generator OOD" in settings:
        out += [("Generator OOD", m, train[M[train] != m], test[np.isin(M[test], ["human", m])])
                for m in sorted(set(M) - {"human"})]
    if "Domain OOD" in settings:
        out += [("Domain OOD", z, train[D[train] != z], test[D[test] == z]) for z in sorted(set(D))]
    return out


def balance(idx, y, seed):
    r = np.random.default_rng(seed); h = idx[y[idx] == 0]; m = idx[y[idx] == 1]
    return r.permutation(np.r_[h, r.choice(m, len(h), False)])


def transform(fit_rows, eval_rows, caches, blocks):
    """Fold-local StandardScaler (linguistic) and sublinear TF-IDF (hash blocks)."""
    A, B = [], []
    if "ling" in blocks:
        sc = StandardScaler().fit(caches["ling"][fit_rows])
        A.append(csr_matrix(sc.transform(caches["ling"][fit_rows]))); B.append(csr_matrix(sc.transform(caches["ling"][eval_rows])))
    for k in ("word", "char"):
        if k in blocks:
            t = TfidfTransformer(sublinear_tf=True)
            A.append(t.fit_transform(caches[k][fit_rows])); B.append(t.transform(caches[k][eval_rows]))
    return hstack(A, format="csr"), hstack(B, format="csr")


def make_clf(name, p, seed):
    if name == "L2": return LogisticRegression(C=p, solver="liblinear", max_iter=500)
    if name == "L1": return LogisticRegression(C=p, penalty="l1", solver="liblinear", max_iter=500)
    if name == "RF": return RandomForestClassifier(n_estimators=40, max_depth=p, random_state=seed, n_jobs=2)
    if name == "MLP": return MLPClassifier(hidden_layer_sizes=(32,), alpha=p, max_iter=150, random_state=seed)
    raise ValueError(name)


def tpr_at_fpr(y, s, fpr=0.05):
    """Highest TPR whose FPR does not exceed ``fpr`` (RAID's headline operating point)."""
    f, t, _ = roc_curve(y, s); return float(t[f <= fpr].max())


def atomic_csv(frame, path, **kw):
    path = Path(path); tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    frame.to_csv(tmp, index=False, **kw); os.replace(tmp, path)


def run_environment(setting, held, fit_pool, held_out, configs, data, caches, seed, out_dir, done, metrics):
    """Tune by 5-fold grouped CV on ``fit_pool``, refit on its balanced version, score ``held_out``.

    Checkpoints metrics.csv and one prediction file per configuration after every fit."""
    y, g = data.y.to_numpy(), data.source_id.to_numpy()
    configs = [c for c in configs if (setting, held, *c) not in done]
    if not configs:
        return
    if set(g[fit_pool]) & set(g[held_out]): raise AssertionError("source leakage")
    if setting == "Generator OOD" and held in set(data.model.iloc[fit_pool]): raise AssertionError("held generator in fit")
    if setting == "Domain OOD" and held in set(data.domain.iloc[fit_pool]): raise AssertionError("held domain in fit")
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    folds = [(balance(fit_pool[i], y, seed + j), fit_pool[k])
             for j, (i, k) in enumerate(cv.split(fit_pool, y[fit_pool], g[fit_pool]))]
    feature_keys = sorted({f for _, f in configs})
    vals = {c: {p: [] for p in PARS[c[0]]} for c in configs}
    for aa, bb in folds:
        mats = {f: transform(aa, bb, caches, FEATURE_SETS[f]) for f in feature_keys}
        for m, f in configs:
            A, B = mats[f]
            for p in PARS[m]:
                vals[m, f][p].append(roc_auc_score(y[bb], make_clf(m, p, seed).fit(A, y[aa]).predict_proba(B)[:, 1]))
    fit = balance(fit_pool, y, seed)
    mats = {f: transform(fit, held_out, caches, FEATURE_SETS[f]) for f in feature_keys}
    for m, f in configs:
        A, B = mats[f]; p = max(PARS[m], key=lambda q: np.mean(vals[m, f][q]))
        prob = make_clf(m, p, seed).fit(A, y[fit]).predict_proba(B)[:, 1]; hard = prob >= .5; yt = y[held_out]
        metrics.append(dict(seed=seed, setting=setting, held=held, model=m, features=f, n_train=len(fit),
                            n_test=len(held_out), prevalence=yt.mean(), param=str(p), cv_auc=np.mean(vals[m, f][p]),
                            auc=roc_auc_score(yt, prob), tpr_at_5fpr=tpr_at_fpr(yt, prob),
                            accuracy=accuracy_score(yt, hard), precision=precision_score(yt, hard, zero_division=0),
                            recall=recall_score(yt, hard), f1=f1_score(yt, hard, zero_division=0)))
        pred = pd.DataFrame(dict(seed=seed, setting=setting, held=held, model=m, features=f, param=str(p),
                                 id=data.id.iloc[held_out].to_numpy(), source_id=g[held_out], y=yt, score=prob))
        atomic_csv(pred, out_dir / f"pred_{setting.replace(' ', '_')}_{held}_{m}_{f}.csv.gz", compression="gzip")
        atomic_csv(pd.DataFrame(metrics), out_dir / "metrics.csv")
        done.add((setting, held, m, f))
        print("checkpoint", seed, setting, held, m, f, "param", p, "auc", round(metrics[-1]["auc"], 4), flush=True)


def load_done(out_dir):
    path = out_dir / "metrics.csv"
    metrics = pd.read_csv(path).to_dict("records") if path.exists() else []
    return metrics, {(r["setting"], r["held"], r["model"], r["features"]) for r in metrics}


def macro_table(metrics, by=("model", "features"), value="auc"):
    """Macro mean +/- SD *across held-out environments* (ddof=1), with environment count and worst case.

    ID has a single environment, so its SD is reported as NaN."""
    rows = []
    for key, grp in metrics.groupby(list(by) + ["setting"], sort=False):
        v = grp[value].to_numpy(dtype=float)
        rows.append({**dict(zip(list(by) + ["setting"], key)), "n_env": len(v), "macro": v.mean(),
                     "env_sd": v.std(ddof=1) if len(v) > 1 else np.nan, "worst": v.min(),
                     "worst_env": grp.held.iloc[int(v.argmin())]})
    return pd.DataFrame(rows)


def fmt_pm(mean, sd, digits=3):
    return f"{mean:.{digits}f}" if pd.isna(sd) else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def grouped_bootstrap_macro_diff(preds_a, preds_b, reps=1000, seed=42):
    """Paired source-grouped bootstrap of (macro AUROC of A) - (macro AUROC of B).

    ``preds_*`` map environment -> DataFrame(id, source_id, y, score) on identical rows. Sources are
    resampled within each environment and the same draw is used for A and B."""
    rng = np.random.default_rng(seed); diffs = np.zeros(reps)
    for env in preds_a:
        a = preds_a[env].sort_values("id").reset_index(drop=True); b = preds_b[env].sort_values("id").reset_index(drop=True)
        if not a[["id", "y"]].equals(b[["id", "y"]]): raise AssertionError(f"rows differ for {env}")
        groups = [ix.to_numpy() for _, ix in a.groupby("source_id").groups.items()]
        ya, sa, sb = a.y.to_numpy(), a.score.to_numpy(), b.score.to_numpy()
        for r in range(reps):
            ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            if len(set(ya[ix])) < 2: ix = np.arange(len(ya))
            diffs[r] += roc_auc_score(ya[ix], sa[ix]) - roc_auc_score(ya[ix], sb[ix])
    diffs /= len(preds_a)
    return float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))


def write_manifest(out_dir, extra):
    man = dict(extra, dataset_sha256=sha256(ROOT / "raid_subset.csv"))
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2, default=str) + "\n")
