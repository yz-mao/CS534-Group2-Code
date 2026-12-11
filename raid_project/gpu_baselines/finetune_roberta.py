"""End-to-end fine-tuned transformer detector under the same source-grouped protocol (feedback:
"How might your approach compare against a model trained end-to-end, such as a fine-tuned T5?").

For each of the 20 seed-42 environments (seen-environment test, 11 generator holdouts, 8 domain
holdouts) a pretrained encoder (default: roberta-base) is fine-tuned on *exactly* the balanced
fitting set used by the final L2/MLP fit (``balance(fit_pool, y, 42)``: 1,280 documents, 1,120 for
domain holdouts) and scored on the identical held-out IDs. No held-out source, generator or domain is
seen. A fixed, standard recipe is used (no test-set selection; there is no hyperparameter search, so
the comparison is conservative for the transformer).

Usage (from CS534_Codex/):
  python raid_project/gpu_baselines/finetune_roberta.py --out raid_project/gpu_baselines/roberta_seed42_v1
Device is auto-selected (CUDA > Apple MPS > CPU).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shift_common import P, ROOT, atomic_csv, balance, build_split, jobs, load_data, sha256, tpr_at_fpr  # noqa: E402

SEED = 42


def device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def batches(enc, rows, size, shuffle=False, gen=None):
    order = rows[torch.randperm(len(rows), generator=gen).numpy()] if shuffle else rows
    for i in range(0, len(order), size):
        yield order[i:i + size]


def collate(tok, ids, rows, dev):
    feats = [{"input_ids": ids[r]} for r in rows]
    # Pad to a multiple of 128 so only four tensor shapes occur: Apple MPS recompiles kernels (and
    # grows memory) for every new shape; on CUDA this only costs a little padding.
    out = tok.pad(feats, return_tensors="pt", pad_to_multiple_of=128)
    return {k: v.to(dev) for k, v in out.items()}


@torch.inference_mode()
def score(model, tok, ids, rows, dev, size):
    model.eval(); out = np.empty(len(rows)); order = np.argsort([len(ids[r]) for r in rows])
    for i in range(0, len(order), size):
        pos = order[i:i + size]; b = collate(tok, ids, rows[pos], dev)
        logits = model(**b).logits.float()
        out[pos] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--out", type=Path, default=P / "gpu_baselines/roberta_seed42_v1")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16, help="effective batch size")
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--settings", nargs="+", default=["ID", "Generator OOD", "Domain OOD"])
    ap.add_argument("--limit-envs", type=int, default=0, help="debug: stop after N environments")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True); dev = device()

    data = load_data(); y = data.y.to_numpy(); train, test = build_split(data, SEED)
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(data.generation.tolist(), truncation=True, max_length=args.max_len)["input_ids"]
    manifest = dict(seed=SEED, model=args.model, max_len=args.max_len, epochs=args.epochs, lr=args.lr,
                    effective_batch=args.batch, micro_batch=args.micro_batch, warmup=0.1, weight_decay=0.01,
                    device=str(dev), torch=torch.__version__, training_rows="balance(fit_pool, y, 42) as in L2 final fit",
                    dataset_sha256=sha256(ROOT / "raid_subset.csv"), code_sha256=sha256(Path(__file__)))
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    mpath = args.out / "metrics.csv"
    metrics = pd.read_csv(mpath).to_dict("records") if mpath.exists() else []
    done = {(r["setting"], r["held"]) for r in metrics}
    accum = args.batch // args.micro_batch
    for n_env, (setting, held, fit_pool, held_out) in enumerate(jobs(data, train, test, args.settings)):
        if args.limit_envs and n_env >= args.limit_envs: break
        if (setting, held) in done: continue
        g = data.source_id.to_numpy()
        assert not set(g[fit_pool]) & set(g[held_out])
        fit = balance(fit_pool, y, SEED)
        torch.manual_seed(SEED); gen = torch.Generator().manual_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        steps = args.epochs * int(np.ceil(len(fit) / args.batch))
        sched = get_linear_schedule_with_warmup(opt, int(.1 * steps), steps)
        labels = torch.tensor(y)
        t0 = time.perf_counter(); model.train()
        for epoch in range(args.epochs):
            losses = []
            for step, rows in enumerate(batches(None, fit, args.micro_batch, True, gen)):
                b = collate(tok, ids, rows, dev)
                loss = model(**b, labels=labels[rows].to(dev)).loss / accum
                loss.backward(); losses.append(loss.item() * accum)
                if step % 100 == 0: print(f"{setting}/{held} epoch {epoch + 1} step {step} {time.perf_counter() - t0:.0f}s", flush=True)
                if (step + 1) % accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            if (step + 1) % accum:  # flush a trailing partial accumulation
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); opt.zero_grad()
            print(f"{setting}/{held} epoch {epoch + 1} loss {np.mean(losses):.4f}", flush=True)
        train_s = time.perf_counter() - t0
        t0 = time.perf_counter(); prob = score(model, tok, ids, held_out, dev, 32); infer_s = time.perf_counter() - t0
        yt = y[held_out]; hard = prob >= .5
        metrics.append(dict(setting=setting, held=held, model=args.model, n_train=len(fit), n_test=len(held_out),
                            auc=roc_auc_score(yt, prob), tpr_at_5fpr=tpr_at_fpr(yt, prob), accuracy=(hard == yt).mean(),
                            human_fpr=hard[yt == 0].mean(), ai_recall=hard[yt == 1].mean(), train_s=train_s,
                            infer_ms_per_text=1000 * infer_s / len(held_out)))
        atomic_csv(pd.DataFrame(dict(setting=setting, held=held, id=data.id.iloc[held_out].to_numpy(),
                                     source_id=g[held_out], y=yt, score=prob)),
                   args.out / f"pred_{setting.replace(' ', '_')}_{held}.csv.gz", compression="gzip")
        atomic_csv(pd.DataFrame(metrics), mpath)
        print("checkpoint", setting, held, "auc", round(metrics[-1]["auc"], 4), f"train {train_s:.0f}s", flush=True)
        del model, opt
        if dev.type == "mps": torch.mps.empty_cache()
        if dev.type == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
