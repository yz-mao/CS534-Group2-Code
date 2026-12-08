import argparse
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.sparse import hstack, load_npz, vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from binoculars_raid import PROJECT, atomic_csv, load_evaluation

sys.path.insert(0, str(PROJECT))
from benchmark_inference import balance, extract, load_clean_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    texts, refs = load_evaluation()
    clean = load_clean_data()
    splits = pd.read_csv(PROJECT / "splits.csv")
    pd.testing.assert_series_equal(clean.id, splits.id)
    labels = splits.y.to_numpy()
    train = np.flatnonzero(splits.split.eq("train").to_numpy())
    fit = balance(train, labels)
    linguistic = np.load(PROJECT / "ling_cache.npy")
    word = load_npz(PROJECT / "hash_word.npz")
    char = vstack([load_npz(path) for path in sorted(PROJECT.glob("char_chunk_*.npz"))],
                  format="csr")
    scaler = StandardScaler().fit(linguistic[fit])
    word_idf = TfidfTransformer(sublinear_tf=True).fit(word[fit])
    char_idf = TfidfTransformer(sublinear_tf=True).fit(char[fit])
    hashing = {"n_features": 8192, "alternate_sign": False, "norm": None, "dtype": np.float32}
    word_vectorizer = HashingVectorizer(analyzer="word", ngram_range=(1, 2), **hashing)
    char_vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 4), **hashing)

    def combine(linguistic_values, word_counts, char_counts):
        return hstack([
            scaler.transform(linguistic_values),
            word_idf.transform(word_counts),
            char_idf.transform(char_counts),
        ], format="csr")

    def featurize(batch):
        return combine(
            np.asarray([extract(text) for text in batch]),
            word_vectorizer.transform(batch),
            char_vectorizer.transform(batch),
        )

    metrics = pd.read_csv(PROJECT / "metrics.csv")
    historical = metrics.loc[metrics.setting.eq("ID") & metrics.model.eq("L2")
                             & metrics.features.eq("hash_all")].iloc[0]
    classifier = LogisticRegression(C=float(historical.param), penalty="l2",
                                    solver="liblinear", max_iter=500, random_state=42)
    classifier.fit(combine(linguistic[fit], word[fit], char[fit]), labels[fit])
    index = pd.Index(splits.id).get_indexer(texts.index)
    auc = roc_auc_score(labels[index], classifier.predict_proba(
        combine(linguistic[index], word[index], char[index])
    )[:, 1])
    if abs(auc - historical.auc) > 1e-4:
        raise ValueError(f"Historical ID AUROC parity check failed: {auc} vs {historical.auc}")

    batches = [texts.iloc[i:i + args.batch_size] for i in range(0, len(texts), args.batch_size)]
    for batch in batches[:5]:
        classifier.predict_proba(featurize(batch.tolist()))
    rows = []
    for batch in batches:
        tick = perf_counter()
        raw_features = featurize(batch.tolist())
        extracted = perf_counter()
        classifier.predict_proba(raw_features)
        done = perf_counter()
        rows.extend({"id": idx, "feature_s": (extracted - tick) / len(batch),
                     "model_s": (done - extracted) / len(batch),
                     "elapsed_s": (done - tick) / len(batch)} for idx in batch.index)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_csv(pd.DataFrame(rows), args.output / "l2_matched_timing.csv")
    cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    atomic_csv(pd.DataFrame([{
        "cpu": cpu, "cpu_affinity": len(os.sched_getaffinity(0)), "batch_size": args.batch_size,
        "warmup_batches": 5, "n_texts": len(texts), "C": historical.param,
        "reconstructed_auc": auc, "historical_auc": historical.auc,
        "openblas_threads": os.environ["OPENBLAS_NUM_THREADS"],
        "omp_threads": os.environ["OMP_NUM_THREADS"],
    }]), args.output / "l2_timing_manifest.csv")
    print(f"L2 timing finished for {len(texts)} texts. Reconstructed ID AUROC {auc:.7f}.")


if __name__ == "__main__":
    main()
