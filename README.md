# Detecting AI-Generated Text Under Distribution Shift

CS534 Final Project Report code repository.

This project studies how AI-generated text detectors behave when the test data contains an unseen generator or an unseen writing domain. We compare handcrafted linguistic features, word and character n-grams, linear and nonlinear classifiers, Binoculars, and a local Ghostbuster-style baseline on a subset of RAID.

## Evaluation settings

- **IID:** the generator and writing domain are represented in training.
- **Generator OOD:** one generator is excluded from training and used for testing.
- **Domain OOD:** one writing domain is excluded from training and used for testing.

Documents are split by `source_id`, so a human document and its machine-generated rewrites cannot appear on opposite sides of the train/test split. Model selection uses five-fold stratified group cross-validation. AI examples are undersampled only within training folds.

## Main results

The primary metric is AUROC.

| Model and features | IID | Generator OOD | Domain OOD |
|---|---:|---:|---:|
| L2, character n-grams + linguistic features | 0.935 | 0.918 | 0.839 |
| MLP, character n-grams + linguistic features | 0.954 | 0.941 | 0.867 |

Character n-grams transfer more consistently than word n-grams. Domain shift is more difficult than generator shift for the feature-based models. The language-model probability baselines are more stable across domains but have generator-specific failures.

## Repository structure

```text
.
├── README.md
├── raid_subset.csv
└── raid_project/
    ├── run.py
    ├── resume.py
    ├── word_tfidf.py
    ├── char_tfidf.py
    ├── full_ood.py
    ├── robustness_seeds.py
    ├── test_integrity.py
    ├── audit_artifacts.py
    └── gpu_baselines/
        ├── binoculars_raid.py
        ├── ghostbuster_style.py
        └── *.slurm
```

`run.py` creates the initial linguistic-feature experiments. `resume.py` continues an existing checkpoint and selects the experiment family through the `MODE` environment variable. The TF-IDF scripts add hashed word and character features. Files under `gpu_baselines` contain the Binoculars and Ghostbuster-style experiments.

## Data

Place `raid_subset.csv` in the repository root. The required columns are:

```text
id, source_id, model, domain, generation, attack
```

After duplicate and missing-value filtering, the experiments use 27,994 documents from 800 source groups, 11 generators, and eight domains.

## Environment

The CPU experiments require Python and the following packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn matplotlib
```

The neural detector experiments additionally require CUDA-enabled PyTorch, Transformers, and Accelerate:

```bash
python -m pip install torch transformers accelerate
```

## Running the experiments

Run commands from the repository root.

Start a fresh classical-model experiment:

```bash
python raid_project/run.py raid_subset.csv
```

Continue the linguistic and linear-model experiments from existing result files:

```bash
MODE=ling python raid_project/resume.py raid_subset.csv
```

Run RF, MLP, and Naive Bayes:

```bash
MODE=models python raid_project/resume.py raid_subset.csv
```

Run the word and character feature experiments in this order:

```bash
python raid_project/word_tfidf.py
python raid_project/char_tfidf.py
```

Restrict the full hashed-feature experiment to one OOD setting:

```bash
STAGE=generator python raid_project/full_ood.py
STAGE=domain python raid_project/full_ood.py
```

The scripts save metrics, selected hyperparameters, splits, predictions, and feature caches under `raid_project/`. The experiment scripts should not be run concurrently against the same checkpoint directory.

## Verification

After the caches and result files have been generated, run:

```bash
python -m unittest raid_project/test_integrity.py -v
python raid_project/audit_predictions.py
```

## Team contributions

- **Wanying Mo:** word-feature processing, L1/L2 models, and domain-OOD data and experiments.
- **Jingyun Qian:** character-feature processing, RF/MLP models, and generator-OOD data and experiments.
- **Yuzhu Mao:** linguistic-feature processing, Binoculars and Ghostbuster-style models, and IID data and experiments.
