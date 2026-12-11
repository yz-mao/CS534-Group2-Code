import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "raid_project"
UPSTREAM = ROOT / "external/Binoculars"
COMMIT = "c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8"
REVISIONS = {
    "falcon-7b": "ec89142b67d748a1865ea4451372db8313ada0d8",
    "falcon-7b-instruct": "8782b5c5d8c9290412416618f36a133653e85285",
}
THRESHOLD = 0.8536432310785527


def load_evaluation():
    splits = pd.read_csv(PROJECT / "splits.csv").set_index("id", verify_integrity=True)
    train, test = (splits.loc[splits.split.eq(name)] for name in ("train", "test"))
    if set(train.source_id) & set(test.source_id):
        raise ValueError("Original train and test sources overlap")
    metrics = pd.read_csv(PROJECT / "metrics.csv")
    coverage = pd.read_csv(PROJECT / "prediction_coverage.csv")
    select = lambda frame: frame.loc[frame.model.eq("L2") & frame.features.eq("hash_all")]
    baseline = select(coverage).merge(
        select(metrics)[["setting", "held", "n_test", "auc"]],
        on=["setting", "held"], validate="one_to_one",
    )
    if baseline.groupby("setting").size().to_dict() != {"Domain OOD": 8, "Generator OOD": 11, "ID": 1}:
        raise ValueError("Unexpected baseline configuration coverage")
    references = {}
    for row in baseline.itertuples():
        if not row.usable:
            raise ValueError(f"Reference prediction audit failed: {row}")
        setting, held = row.setting, row.held
        expected = test
        if setting == "Domain OOD":
            expected = test.loc[test.domain.eq(held)]
        if setting == "Generator OOD":
            expected = test.loc[test.model.isin(["human", held])]
        frame = pd.read_csv(PROJECT / row.selected_file)
        ref = frame.loc[
            frame.setting.eq(setting) & frame.held.eq(held)
            & frame.model.eq("L2") & frame.features.eq("hash_all"),
            ["id", "y", "score"],
        ].set_index("id", verify_integrity=True).sort_index()
        if len(ref) != row.n_test or not ref.y.equals(expected.y.sort_index()):
            raise ValueError(f"Reference IDs or labels differ: {setting}/{held}")
        if not math.isclose(roc_auc_score(ref.y, ref.score), row.auc, abs_tol=1e-12):
            raise ValueError(f"Reference AUROC differs: {setting}/{held}")
        references[setting, held] = ref
    data = pd.read_csv(ROOT / "raid_subset.csv", keep_default_na=False).set_index("id", verify_integrity=True)
    texts = data.loc[references["ID", "all"].index, "generation"]
    return texts, references


def atomic_csv(frame, path, **kwargs):
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False, **kwargs)
    os.replace(temp, path)


def export(output, scored, refs):
    records = []
    for (setting, held), ref in refs.items():
        joined = ref.join(scored)
        valid = joined.dropna(subset=["native_score"])
        both_classes = valid.y.nunique() == 2
        decisions = valid.native_score.lt(THRESHOLD)
        precision, recall, f1 = (None, None, None)
        if len(valid):
            precision, recall, f1, _ = precision_recall_fscore_support(
                valid.y, decisions, average="binary", zero_division=0,
            )
        records.append({
            "setting": setting,
            "held": held,
            "expected": len(ref),
            "attempted": int(joined.elapsed_s.notna().sum()),
            "scored": len(valid),
            "missing": len(ref) - len(valid),
            "binoculars_auc": roc_auc_score(valid.y, -valid.native_score) if both_classes else None,
            "l2_hash_all_matched_auc": roc_auc_score(valid.y, valid.score) if both_classes else None,
            "native_threshold_accuracy": (decisions == valid.y).mean(),
            "native_threshold_precision": precision,
            "native_threshold_recall": recall,
            "native_threshold_f1": f1,
            "amortized_inference_s": joined.elapsed_s.sum(),
            "complete": len(valid) == len(ref),
        })
    metrics = pd.DataFrame(records)
    atomic_csv(metrics, output / "coverage_and_auroc.csv")
    mac = []
    for setting, group in metrics.groupby("setting"):
        complete = bool(group.complete.all())
        mac.append({
            "setting": setting, "expected_holdouts": len(group),
            "complete_holdouts": int(group.complete.sum()),
            "binoculars_macro_auc": group.binoculars_auc.mean() if complete else None,
            "l2_hash_all_macro_auc": group.l2_hash_all_matched_auc.mean() if complete else None,
            # SD across held-out environments (ddof=1; NaN for the single ID test).
            "binoculars_env_sd": group.binoculars_auc.std(ddof=1) if complete else None,
            "l2_hash_all_env_sd": group.l2_hash_all_matched_auc.std(ddof=1) if complete else None,
        })
    atomic_csv(pd.DataFrame(mac), output / "macro_auroc.csv")
    pred = refs["ID", "all"][["y"]].join(scored)
    pred["ai_score"] = -pred.native_score
    pred["status"] = "scored"
    pred.loc[pred.native_score.isna(), "status"] = "nonfinite_score"
    pred.loc[pred.elapsed_s.isna(), "status"] = "not_attempted"
    atomic_csv(pred.reset_index(), output / "predictions.csv.gz", compression="gzip")
    if not scored.empty:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for setting, group in metrics.groupby("setting"):
            fig, ax = plt.subplots(figsize=(7, max(2.4, 0.37 * len(group) + 1.3)),
                                   layout="constrained")
            ax.scatter(group.binoculars_auc, group.held, label="Binoculars", marker="o")
            ax.scatter(group.l2_hash_all_matched_auc, group.held, label="L2 hashed features", marker="x")
            ax.set(xlim=(0, 1), xlabel="AUROC on matched, scored IDs", title=setting)
            ax.axvline(0.5, color="0.6", linestyle=":")
            ax.legend(loc="lower left")
            filename = setting.lower().replace(" ", "_") + ".pdf"
            fig.savefig(output / (filename + ".tmp"), format="pdf")
            os.replace(output / (filename + ".tmp"), output / filename)
            plt.close(fig)


def run(args, db, texts, refs):
    import accelerate
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(UPSTREAM))
    from binoculars.detector import Binoculars, BINOCULARS_FPR_THRESHOLD

    if BINOCULARS_FPR_THRESHOLD != THRESHOLD or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected the original threshold and exactly one allocated CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA GPU does not support bfloat16")
    paths = [args.models / name for name in REVISIONS]
    tokenizers = [AutoTokenizer.from_pretrained(path, local_files_only=True) for path in paths]
    if tokenizers[0].vocab != tokenizers[1].vocab:
        raise ValueError("Falcon tokenizers differ")
    input_file = ROOT / "raid_subset.csv"
    metadata = {
        "seed": 42, "binoculars_commit": COMMIT, "falcon_revisions": REVISIONS,
        "native_ai_rule": f"score < {THRESHOLD}", "ai_auc_score": "-native_score",
        "precision": "bfloat16", "attention_implementation": "eager",
        "max_tokens": 512, "batch_size": args.batch_size, "warmup_batches_per_launch": 5,
        "gpu": torch.cuda.get_device_name(),
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "cuda": torch.version.cuda, "torch": torch.__version__,
        "transformers": transformers.__version__, "accelerate": accelerate.__version__,
        "python": sys.version,
        "input_sha256": hashlib.sha256(input_file.read_bytes()).hexdigest(),
        "split_sha256": hashlib.sha256((PROJECT / "splits.csv").read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "timing": "Synchronized batched tokenizer, both model forwards and score computation; seconds amortized across all input rows in each batch.",
    }
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("Resume metadata differs; use a separate output directory")
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(metadata, indent=2) + "\n")
    os.replace(temp, manifest)

    detector = Binoculars.__new__(Binoculars)
    detector.change_mode("low-fpr")
    detector.max_token_observed = 512
    detector.tokenizer = tokenizers[0]
    if detector.tokenizer.pad_token is None:
        detector.tokenizer.pad_token = detector.tokenizer.eos_token
    start = perf_counter()
    detector.observer_model, detector.performer_model = [
        AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False,
            device_map={"": "cuda:0"}, torch_dtype=torch.bfloat16, attn_implementation="eager",
        ).eval()
        for path in paths
    ]
    torch.cuda.synchronize()
    print(f"Model load: {perf_counter() - start:.2f} s", flush=True)
    existing = {row[0] for row in db.execute("SELECT id FROM scores")}
    for i in range(5):
        warmup = texts.iloc[i * args.batch_size:(i + 1) * args.batch_size].tolist()
        detector.compute_score(warmup)
    torch.cuda.synchronize()
    for start_idx in range(0, len(texts), args.batch_size):
        batch = texts.iloc[start_idx:start_idx + args.batch_size]
        if set(batch.index).issubset(existing):
            continue
        tick = perf_counter()
        scores = detector.compute_score(batch.tolist())
        torch.cuda.synchronize()
        elapsed = (perf_counter() - tick) / len(batch)
        with db:
            db.executemany(
                "INSERT OR IGNORE INTO scores VALUES (?, ?, ?)",
                [(idx, score if math.isfinite(score) else None, elapsed)
                 for idx, score in zip(batch.index, scores, strict=True)],
            )
        if start_idx % (20 * args.batch_size) == 0:
            print(f"Checkpointed {start_idx + len(batch)}/{len(texts)} IDs", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    texts, refs = load_evaluation()
    if args.check_inputs:
        print(f"Verified {len(texts)} unique texts and {len(refs)} original test configurations")
        return
    if not args.output or (not args.export_only and not args.models) or args.batch_size < 1:
        parser.error("Provide --output, positive --batch-size and --models for inference")
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (args.output / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with closing(sqlite3.connect(args.output / "checkpoint.sqlite3")) as db:
            db.execute("CREATE TABLE IF NOT EXISTS scores (id TEXT PRIMARY KEY, native_score REAL, elapsed_s REAL NOT NULL)")
            try:
                if not args.export_only:
                    run(args, db, texts, refs)
            finally:
                scored = pd.read_sql_query("SELECT * FROM scores", db).set_index("id")
                export(args.output, scored, refs)
                print(f"Exported {scored.native_score.notna().sum()}/{len(texts)} finite scores", flush=True)


if __name__ == "__main__":
    main()
