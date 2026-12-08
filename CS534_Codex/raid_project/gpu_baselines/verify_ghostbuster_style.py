import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from binoculars_raid import PROJECT, load_evaluation


def main():
    output = PROJECT / "gpu_baselines/ghostbuster_style_seed42_v1"
    texts, refs = load_evaluation()
    bino = pd.read_csv(output.parent / "binoculars_seed42_v1/predictions.csv.gz").set_index("id")
    metrics = pd.read_csv(output / "coverage_and_auroc.csv").set_index(["setting", "held"], verify_integrity=True)
    predictions = pd.read_csv(output / "predictions.csv.gz")
    groups = predictions.groupby(["setting", "held"])
    assert set(groups.groups) == set(metrics.index) == set(refs)
    for key, ref in refs.items():
        pred = groups.get_group(key).set_index("id", verify_integrity=True).sort_index()
        pd.testing.assert_series_equal(ref.y, pred.y)
        row = metrics.loc[key]
        assert len(pred) == row.expected == row.scored and np.isfinite(pred.score).all()
        assert pred.C.eq(row.C).all()
        np.testing.assert_allclose(
            row[["auc", "l2_auc", "binoculars_auc"]].astype(float),
            [roc_auc_score(ref.y, score) for score in (pred.score, ref.score, bino.loc[ref.index, "ai_score"])],
        )
    macro = pd.read_csv(output / "macro_auroc.csv").set_index("setting")
    for setting, group in metrics.reset_index().groupby("setting"):
        assert len(group) == macro.loc[setting, "complete_holdouts"]
        np.testing.assert_allclose(macro.loc[setting, ["auc", "l2_auc", "binoculars_auc"]],
                                   group[["auc", "l2_auc", "binoculars_auc"]].mean())
        fig, ax = plt.subplots(figsize=(7.5, max(2.5, 0.37 * len(group) + 1.3)), layout="constrained")
        for column, label, marker in [
            ("auc", "Ghostbuster-style", "o"), ("l2_auc", "L2 hashed features", "x"),
            ("binoculars_auc", "Binoculars", "^"),
        ]:
            ax.scatter(group[column], group.held, label=label, marker=marker)
        ax.set(xlim=(.5, 1.02), xlabel="AUROC on identical test IDs", title=setting)
        ax.legend(loc="lower left")
        filename = setting.lower().replace(" ", "_") + ".pdf"
        fig.savefig(output / (filename + ".tmp"), format="pdf")
        os.replace(output / (filename + ".tmp"), output / filename)
        plt.close(fig)
    runtime = pd.read_csv(output / "runtime.csv").iloc[0]
    assert runtime.n_texts == len(texts) and runtime.end_to_end_s >= runtime.feature_s > 0
    print(f"Verified {len(texts)} unique test IDs across {len(refs)} configurations.")
    print(macro.to_string())
    print(f"Generator macro excluding GPT-2 (10 holdouts): {metrics.loc['Generator OOD'].drop('gpt2').auc.mean():.6f}")
    print(runtime.to_string())


if __name__ == "__main__":
    main()
