import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from binoculars_raid import PROJECT, ROOT, atomic_csv, load_evaluation

REVISIONS = {
    "gpt2": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    "gpt2-medium": "6dcaa7a952f72f9298047fd5137cd6e4f05f41da",
}
SEED = 42
GRID = (.1, 1., 10.)
MAX_TOKENS = 512
BATCH = 16


def logprobs(model, ids, mask):
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1]
    actual = logits.gather(-1, ids[:, 1:, None]).squeeze(-1).float()
    return actual - logits.float().logsumexp(dim=-1)


def describe(values):
    return [values.mean(), values.std(), *np.quantile(values, [.1, .5, .9, .99])]


class Extractor:
    def __init__(self, root):
        paths = [root / name for name in REVISIONS]
        self.tokenizer, medium = [AutoTokenizer.from_pretrained(p, local_files_only=True)
                                  for p in paths]
        if self.tokenizer.backend_tokenizer.to_str() != medium.backend_tokenizer.to_str():
            raise ValueError("GPT-2 tokenizer definitions differ")
        self.bos = self.tokenizer.bos_token_id
        self.models = [AutoModelForCausalLM.from_pretrained(
            p, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        ).to("cuda").eval() for p in paths]

    @torch.inference_mode()
    def __call__(self, texts):
        rows = self.tokenizer(texts, truncation=True, max_length=MAX_TOKENS - 1,
                              add_special_tokens=False)["input_ids"]
        width = max(map(len, rows)) + 1
        if any(not row for row in rows):
            raise ValueError("A text has no tokens")
        ids = torch.tensor([[self.bos, *row, *([self.bos] * (width - len(row) - 1))]
                            for row in rows], device="cuda")
        mask = torch.arange(width, device="cuda")[None, :] <= torch.tensor(
            [len(row) for row in rows], device="cuda")[:, None]
        small, medium = [logprobs(model, ids, mask).cpu().numpy() for model in self.models]
        features = []
        for row, small_row, medium_row in zip(rows, small, medium):
            a, b = small_row[:len(row)], medium_row[:len(row)]
            features.append([*describe(a), *describe(b), *describe(b - a), (b > a).mean()])
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite token probability features")
        return np.asarray(features, dtype=float).tolist()


def extract(db, model_root, train_text, test_text):
    saved = {row[0] for row in db.execute("SELECT id FROM features")}
    if saved == set(train_text.index) | set(test_text.index):
        return
    extractor = Extractor(model_root)
    for offset in range(0, 5 * BATCH, BATCH):
        extractor(test_text.iloc[offset:offset + BATCH].tolist())
    torch.cuda.synchronize()
    for part, texts in [("test", test_text), ("train", train_text)]:
        for offset in range(0, len(texts), BATCH):
            batch = texts.iloc[offset:offset + BATCH]
            existing = set(batch.index) & saved
            if len(existing) == len(batch):
                continue
            if existing:
                raise ValueError("Partial batch in checkpoint")
            start = perf_counter()
            features = extractor(batch.tolist())
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) / len(batch)
            with db:
                db.executemany("INSERT INTO features VALUES (?, ?, ?)", [
                    (idx, json.dumps(feature), elapsed) for idx, feature in zip(batch.index, features)
                ])
            if offset % (40 * BATCH) == 0:
                print(f"{part}: {offset + len(batch)}/{len(texts)} feature rows saved", flush=True)


def evaluate(db, split, refs, output):
    features = pd.read_sql_query("SELECT * FROM features", db).set_index("id")
    if set(features.index) != set(split.index):
        raise ValueError("Feature checkpoint IDs differ from split")
    features = features.loc[split.index]
    x = np.asarray(features.vector.map(json.loads).tolist())
    y, groups = split.y.to_numpy(), split.source_id.to_numpy()
    train = split.split.eq("train")
    binoculars = pd.read_csv(PROJECT / "gpu_baselines/binoculars_seed42_v1/predictions.csv.gz").set_index("id")
    records = []
    for (setting, held), ref in refs.items():
        test_positions = split.index.get_indexer(ref.index)
        include = train.copy()
        if setting == "Domain OOD":
            include &= split.domain.ne(held)
        if setting == "Generator OOD":
            include &= split.model.ne(held)
        candidate = np.flatnonzero(include)
        if set(groups[candidate]) & set(groups[test_positions]):
            raise ValueError("Overlapping source groups")
        previous = db.execute(
            "SELECT record FROM evaluations WHERE setting=? AND held=?", (setting, held)
        ).fetchone()
        if previous:
            record = json.loads(previous[0])
        else:
            record, prediction = fit_one(x, y, groups, candidate, test_positions, ref, binoculars)
            record.update(setting=setting, held=held, gpt2_family_holdout=held == "gpt2")
            with db:
                db.execute("INSERT INTO evaluations VALUES (?, ?, ?, ?)", (
                    setting, held, json.dumps(record), prediction.to_json(orient="records", double_precision=15),
                ))
            print(setting, held, f"C={record['C']}, AUROC={record['auc']:.5f}", flush=True)
        records.append(record)
    results = pd.DataFrame(records)
    atomic_csv(results, output / "coverage_and_auroc.csv")
    predictions = pd.concat([
        pd.DataFrame(json.loads(rows)).assign(setting=setting, held=held)
        for setting, held, rows in db.execute("SELECT setting, held, predictions FROM evaluations")
    ], ignore_index=True)
    atomic_csv(predictions, output / "predictions.csv.gz", compression="gzip")
    macro = results.groupby("setting")[["auc", "l2_auc", "binoculars_auc"]].mean().reset_index()
    # SD across held-out environments (ddof=1; NaN for the single ID test), reported next to each macro.
    spread = results.groupby("setting")[["auc", "l2_auc", "binoculars_auc"]].std(ddof=1).add_suffix("_env_sd").reset_index()
    macro = macro.merge(spread, on="setting")
    macro["complete_holdouts"] = macro.setting.map(results.setting.value_counts())
    atomic_csv(macro, output / "macro_auroc.csv")
    test_seconds = features.loc[refs["ID", "all"].index, "elapsed"].sum()
    end_to_end = test_seconds + float(results.loc[results.setting.eq("ID"), "classifier_s"].iloc[0])
    atomic_csv(pd.DataFrame([{
        "n_texts": len(refs["ID", "all"]), "batch_size": BATCH, "warmup_batches": 5,
        "feature_s": test_seconds, "end_to_end_s": end_to_end,
        "end_to_end_ms_per_text": 1000 * end_to_end / len(refs["ID", "all"]),
    }]), output / "runtime.csv")
    print(macro.to_string(index=False), flush=True)


def fit_one(x, y, groups, candidate, test, ref, binoculars):
    def fit(rows, c, seed):
        human = rows[y[rows] == 0]
        machine = rows[y[rows] == 1]
        rng = np.random.default_rng(seed)
        balanced = rng.permutation(np.r_[human, rng.choice(machine, len(human), replace=False)])
        pipeline = make_pipeline(StandardScaler(), LogisticRegression(C=c, solver="liblinear", max_iter=500))
        return pipeline.fit(x[balanced], y[balanced])

    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    scores = {c: [] for c in GRID}
    for j, (train, valid) in enumerate(folds.split(candidate, y[candidate], groups[candidate])):
        train, valid = candidate[train], candidate[valid]
        if set(groups[train]) & set(groups[valid]):
            raise ValueError("Overlapping CV source groups")
        for c in GRID:
            score = fit(train, c, SEED + j).predict_proba(x[valid])[:, 1]
            scores[c].append(roc_auc_score(y[valid], score))
    best = max(GRID, key=lambda c: np.mean(scores[c]))
    model = fit(candidate, best, SEED)
    for launch in range(5):
        model.predict_proba(x[test[launch * BATCH:(launch + 1) * BATCH]])
    start = perf_counter()
    prob = np.concatenate([model.predict_proba(x[test[i:i + BATCH]])[:, 1]
                           for i in range(0, len(test), BATCH)])
    elapsed = perf_counter() - start
    pred = prob >= .5
    precision, recall, f1, _ = precision_recall_fscore_support(y[test], pred, average="binary", zero_division=0)
    b = binoculars.loc[ref.index]
    if not b.y.equals(ref.y) or not np.array_equal(y[test], ref.y):
        raise ValueError("Comparator IDs or labels differ")
    return {
        "C": best, "cv_auc": float(np.mean(scores[best])), "expected": len(test), "scored": len(prob),
        "auc": roc_auc_score(y[test], prob), "l2_auc": roc_auc_score(y[test], ref.score),
        "binoculars_auc": roc_auc_score(y[test], b.ai_score),
        "accuracy": float((pred == y[test]).mean()), "precision": float(precision),
        "recall": float(recall), "f1": float(f1), "classifier_s": elapsed,
    }, pd.DataFrame({"id": ref.index, "y": y[test], "score": prob, "C": best})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    test, refs = load_evaluation()
    split = pd.read_csv(PROJECT / "splits.csv").set_index("id", verify_integrity=True)
    raw = pd.read_csv(ROOT / "raid_subset.csv", keep_default_na=False).set_index("id", verify_integrity=True)
    train = raw.loc[split.loc[split.split.eq("train")].index.sort_values(), "generation"]
    torch.cuda.init()
    metadata = {
        "seed": SEED, "model_revisions": REVISIONS, "max_tokens_including_bos": MAX_TOKENS,
        "batch_size": BATCH, "dtype": "bfloat16, float32 logsumexp", "decision_threshold": .5,
        "C_grid": list(GRID), "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "split_sha256": hashlib.sha256((PROJECT / "splits.csv").read_bytes()).hexdigest(),
        "dataset_sha256": hashlib.sha256((ROOT / "raid_subset.csv").read_bytes()).hexdigest(),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (args.output / "writer.lock").open("a") as lock, closing(
        sqlite3.connect(args.output / "checkpoint.sqlite3")
    ) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != metadata:
            raise ValueError("Checkpoint configuration mismatch")
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(json.dumps(metadata, indent=2) + "\n")
        os.replace(tmp, manifest)
        db.execute("CREATE TABLE IF NOT EXISTS features (id TEXT PRIMARY KEY, vector TEXT, elapsed REAL)")
        db.execute("CREATE TABLE IF NOT EXISTS evaluations (setting TEXT, held TEXT, record TEXT, predictions TEXT, PRIMARY KEY(setting, held))")
        extract(db, args.models, train, test)
        evaluate(db, split, refs, args.output)


if __name__ == "__main__":
    main()
