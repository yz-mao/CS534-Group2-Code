import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from binoculars_raid import THRESHOLD, atomic_csv, load_evaluation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("gpu_output", type=Path)
    parser.add_argument("cpu_output", type=Path)
    args = parser.parse_args()
    texts, refs = load_evaluation()
    scored = pd.read_csv(args.gpu_output / "predictions.csv.gz").set_index("id", verify_integrity=True)
    cpu = pd.read_csv(args.cpu_output / "l2_matched_timing.csv").set_index("id", verify_integrity=True)
    if not scored.index.equals(texts.index) or not cpu.index.equals(texts.index):
        raise ValueError("GPU, CPU and reference input sequences differ")
    np.testing.assert_allclose(scored.ai_score, -scored.native_score)
    records = pd.read_csv(args.gpu_output / "coverage_and_auroc.csv").set_index(["setting", "held"])
    for key, ref in refs.items():
        frame = ref.join(scored.drop(columns="y"))
        pd.testing.assert_series_equal(scored.loc[ref.index, "y"], ref.y)
        valid = frame.loc[frame.status.eq("scored")]
        if not np.isfinite(valid.ai_score).all() or not np.isfinite(frame.elapsed_s).all():
            raise ValueError(f"Invalid or unattempted inference for {key}")
        coverage = records.loc[key]
        expected = [len(ref), len(ref), len(valid), len(ref) - len(valid)]
        np.testing.assert_array_equal(coverage[["expected", "attempted", "scored", "missing"]], expected)
        np.testing.assert_allclose(
            coverage[["binoculars_auc", "l2_hash_all_matched_auc", "native_threshold_accuracy"]].astype(float),
            [roc_auc_score(valid.y, valid.ai_score), roc_auc_score(valid.y, valid.score),
             (valid.native_score.lt(THRESHOLD) == valid.y).mean()],
        )

    timing = []
    for name, data in [("Binoculars", scored), ("L2 hash_all ID", cpu)]:
        elapsed = data.elapsed_s
        timing.append({
            "model": name, "n_texts": len(elapsed), "elapsed_s": elapsed.sum(),
            "mean_ms_per_text": 1000 * elapsed.mean(), "texts_per_s": len(elapsed) / elapsed.sum(),
        })
    timing = pd.DataFrame(timing)
    atomic_csv(timing, args.gpu_output / "matched_runtime.csv")
    print(timing.to_string(index=False))
    print(records.to_string())
    print(pd.read_csv(args.gpu_output / "macro_auroc.csv").to_string(index=False))
    print(f"Verified {len(texts)} IDs across {len(refs)} configurations.")


if __name__ == "__main__":
    main()
