import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import HashingVectorizer


P = Path(__file__).resolve().parent


def cleaned_data():
    data = pd.read_csv(P.parent / "raid_subset.csv")
    data = data.dropna(subset=["generation", "source_id"]).copy()
    data["norm"] = (
        data.generation.str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    bad = data.groupby("norm").source_id.nunique()
    data = data[~data.norm.isin(bad[bad > 1].index)]
    return data.drop_duplicates(["source_id", "norm", "model"]).reset_index(drop=True)


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = cleaned_data()
        cls.split = pd.read_csv(P / "splits.csv")

    def test_cache_row_alignment(self):
        self.assertEqual(len(self.data), 27_994)
        expected = self.data[["id", "source_id", "domain", "model"]].copy()
        expected["y"] = (expected.model != "human").astype(int)
        pd.testing.assert_frame_equal(
            expected.reset_index(drop=True),
            self.split[["id", "source_id", "domain", "model", "y"]]
            .reset_index(drop=True),
            check_dtype=False,
        )
        self.assertEqual(np.load(P / "ling_cache.npy", mmap_mode="r").shape, (27_994, 19))
        word = load_npz(P / "hash_word.npz")
        self.assertEqual(word.shape, (27_994, 8192))
        chunks = sorted(P.glob("char_chunk_*.npz"))
        self.assertEqual(sum(load_npz(path).shape[0] for path in chunks), 27_994)

        indices = np.array([0, 999, 10_000, 27_993])
        texts = self.data.generation.iloc[indices].to_numpy()
        for analyzer, cached in [
            ("word", word),
            ("char", self._char_rows(indices)),
        ]:
            vectorizer = HashingVectorizer(
                analyzer=analyzer,
                ngram_range=(1, 2) if analyzer == "word" else (3, 4),
                n_features=8192,
                alternate_sign=False,
                norm=None,
                dtype=np.float32,
            )
            expected_hash = vectorizer.transform(texts)
            observed = cached[indices] if analyzer == "word" else cached
            self.assertEqual((expected_hash != observed).nnz, 0)

    @staticmethod
    def _char_rows(indices):
        rows = []
        for index in indices:
            start = (int(index) // 1000) * 1000
            chunk = load_npz(P / f"char_chunk_{start:05d}.npz")
            rows.append(chunk[int(index) - start])
        from scipy.sparse import vstack

        return vstack(rows, format="csr")

    def test_source_disjointness(self):
        source_splits = self.split.groupby("source_id").split.nunique()
        self.assertTrue(source_splits.eq(1).all())
        self.assertEqual(set(self.split.split), {"train", "test"})

    def test_no_held_out_environment_in_fitting_data(self):
        train = self.split[self.split.split == "train"]
        test = self.split[self.split.split == "test"]
        domains = sorted(self.data.domain.unique())
        generators = sorted(set(self.data.model) - {"human"})
        self.assertEqual(len(domains), 8)
        self.assertEqual(len(generators), 11)
        for domain in domains:
            fit = train[train.domain != domain]
            held = test[test.domain == domain]
            self.assertNotIn(domain, set(fit.domain))
            self.assertEqual(set(held.domain), {domain})
            self.assertEqual(set(held.y), {0, 1})
        for generator in generators:
            fit = train[train.model != generator]
            held = test[test.model.isin(["human", generator])]
            self.assertNotIn(generator, set(fit.model))
            self.assertEqual(set(held.model), {"human", generator})
            self.assertEqual(set(held.y), {0, 1})

    def test_fold_local_preprocessing(self):
        resume = re.sub(r"\s+", "", (P / "resume.py").read_text())
        full_ood = re.sub(r"\s+", "", (P / "full_ood.py").read_text())
        self.assertIn("o,n=feat(aa,bb,keys)", resume)
        self.assertIn("StandardScaler().fit(X[a])", resume)
        self.assertIn("v.fit_transform(T[a]),v.transform(T[b])", resume)
        self.assertIn(
            "v.fit_transform(cache[k][a]),v.transform(cache[k][b])", full_ood
        )

    def test_checkpoint_coverage_is_truthful(self):
        metrics = pd.read_csv(P / "metrics.csv")
        metrics["model"] = metrics.model.fillna("None")
        keys = ["setting", "held", "model", "features"]
        self.assertFalse(metrics.duplicated(keys).any())
        expected = {"ID": 1, "Generator OOD": 11, "Domain OOD": 8}
        calculated = (
            metrics.groupby(["model", "features", "setting"])
            .auc.agg(["count", "mean"])
            .reset_index()
        )
        calculated["expected"] = calculated.setting.map(expected)
        calculated["complete"] = calculated["count"] == calculated["expected"]
        stored = pd.read_csv(P / "coverage_summary.csv")
        stored["model"] = stored.model.fillna("None")
        cols = ["model", "features", "setting", "count", "expected", "complete"]
        pd.testing.assert_frame_equal(
            calculated[cols].sort_values(cols[:3]).reset_index(drop=True),
            stored[cols].sort_values(cols[:3]).reset_index(drop=True),
            check_dtype=False,
        )


if __name__ == "__main__":
    unittest.main()
