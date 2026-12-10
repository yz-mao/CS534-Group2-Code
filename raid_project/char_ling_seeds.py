"""Four-seed evidence for the selected character+linguistic representation (feedback: seed-to-seed
variation matters most for RF and MLP; the headline MLP char+ling result was seed-42 only).

For each seed in {42, 7, 21, 84} this fits L2, RF and MLP on ``hash_no_word`` (character 3-4-gram hash
TF-IDF + 19 linguistic statistics) for the seen-environment test, 11 generator holdouts and 8 domain
holdouts, using the same protocol as resume.py (seed controls split, CV shuffle, balancing and model
initialisation). Seed 42 reproduces the primary split exactly; the L2 seed-42 rows are checked against
raid_project/metrics.csv by summarize_char_ling_seeds.py.

Usage (from CS534_Codex/):  python raid_project/char_ling_seeds.py --seeds 42 7 21 84
Outputs: raid_project/char_ling_seed_runs/seed_<s>/{metrics.csv,pred_*.csv.gz,manifest.json}
"""
import argparse
import os
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("OMP_NUM_THREADS", "1")
from shift_common import P, build_split, jobs, load_caches, load_data, load_done, run_environment, write_manifest

warnings.filterwarnings("ignore")
OUT = P / "char_ling_seed_runs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 21, 84])
    ap.add_argument("--models", nargs="+", default=["L2", "RF", "MLP"])
    args = ap.parse_args()
    data = load_data(); caches = load_caches(("ling", "char"))
    for seed in args.seeds:
        out = OUT / f"seed_{seed}"; out.mkdir(parents=True, exist_ok=True)
        write_manifest(out, dict(seed=seed, features="hash_no_word (char 3-4 hash TF-IDF + 19 linguistic)",
                                 models=args.models, cv="5-fold StratifiedGroupKFold(shuffle, random_state=seed)",
                                 balance="AI undersampled to human count in each fold and final fit"))
        train, test = build_split(data, seed)
        metrics, done = load_done(out)
        for setting, held, fit_pool, held_out in jobs(data, train, test):
            run_environment(setting, held, fit_pool, held_out, [(m, "hash_no_word") for m in args.models],
                            data, caches, seed, out, done, metrics)


if __name__ == "__main__":
    main()
