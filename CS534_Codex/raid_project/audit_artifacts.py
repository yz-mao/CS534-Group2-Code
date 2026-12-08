import re
from pathlib import Path

import numpy as np
import pandas as pd


P = Path(__file__).resolve().parent
STYLE = [
    "log_words", "log_chars", "sentence_mean", "sentence_std", "word_mean",
    "uppercase", "digits", "comma", "period", "question", "exclamation",
    "newline", "readability_proxy",
]
LEXICAL = [
    "log_vocab", "type_token_ratio", "stopword_rate", "hapax_rate",
    "bigram_repeat", "trigram_repeat",
]


def clean_data():
    data = pd.read_csv(P.parent / "raid_subset.csv")
    data = data.dropna(subset=["generation", "source_id"]).copy()
    data["norm"] = (
        data.generation.str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    bad = data.groupby("norm").source_id.nunique()
    data = data[~data.norm.isin(bad[bad > 1].index)]
    data = data.drop_duplicates(["source_id", "norm", "model"]).reset_index(drop=True)
    data["y"] = (data.model != "human").astype(int)
    return data


def main():
    data = clean_data()
    split = pd.read_csv(P / "splits.csv")
    data["split"] = split.split
    features = pd.DataFrame(
        np.load(P / "ling_cache.npy"), columns=STYLE + LEXICAL
    )
    correlation = features.corr(method="spearman")
    pairs = []
    for left_index, left in enumerate(correlation.columns):
        for right in correlation.columns[left_index + 1 :]:
            value = correlation.loc[left, right]
            if abs(value) >= 0.8:
                pairs.append(
                    {"feature_a": left, "feature_b": right, "spearman": value}
                )
    pd.DataFrame(pairs).sort_values(
        "spearman", key=lambda values: values.abs(), ascending=False
    ).to_csv(P / "feature_redundancy.csv", index=False)

    text = data.generation.astype(str)
    formatting = pd.DataFrame(
        {
            "domain": data.domain,
            "label": np.where(data.y.eq(1), "AI", "human"),
            "split": data.split,
            "char_length": text.str.len(),
            "line_count": text.str.count("\n") + 1,
            "has_newline": text.str.contains("\n", regex=False),
            "leading_or_trailing_space": text.ne(text.str.strip()),
            "non_ascii_rate": text.map(
                lambda value: sum(ord(char) > 127 for char in value) / max(1, len(value))
            ),
        }
    )
    summary = (
        formatting.groupby(["domain", "label", "split"])
        .agg(
            rows=("char_length", "size"),
            median_chars=("char_length", "median"),
            median_lines=("line_count", "median"),
            newline_rate=("has_newline", "mean"),
            boundary_space_rate=("leading_or_trailing_space", "mean"),
            mean_non_ascii_rate=("non_ascii_rate", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(P / "formatting_audit.csv", index=False)
    balance = (
        data.groupby(["split", "domain", "model"]).size().rename("rows").reset_index()
    )
    balance.to_csv(P / "class_balance_audit.csv", index=False)
    print("High-correlation feature pairs (|Spearman| >= 0.8):")
    print(pd.DataFrame(pairs).to_string(index=False))
    print("\nOverall formatting by label:")
    print(
        formatting.groupby("label")
        .agg(
            rows=("char_length", "size"),
            median_chars=("char_length", "median"),
            newline_rate=("has_newline", "mean"),
            boundary_space_rate=("leading_or_trailing_space", "mean"),
            mean_non_ascii_rate=("non_ascii_rate", "mean"),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
