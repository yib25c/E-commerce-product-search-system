#!/usr/bin/env python3
"""Fine-tune a reranker on the train split: Qwen3-Reranker or a cross-encoder.

    # Qwen3-Reranker (causal LM, score = logit("yes") - logit("no"))
    python scripts/train_reranker.py --model Qwen/Qwen3-Reranker-0.6B --out models/qwen3-reranker-ft

    # cross-encoder (bge-reranker-base / -v2-m3, score = classification logit)
    python scripts/train_reranker.py --model BAAI/bge-reranker-base --out models/rr-bge-base --epochs 2

--loss listwise  (default) group = 1 positive + n negatives,
                 L = -log softmax(z_group)[positive]   (closest to MRR)
--loss bce       pointwise BCE(sigmoid(z), label), positives up-weighted.

Evaluation: rerank the top --eval-depth candidates of --eval-system (from an
exp1 candidate file) for the first --eval-n public queries; zero-shot first,
then after every epoch (and every --eval-every steps). Best checkpoint by
MRR@10 is saved. <out>/train_log.json holds everything for the report.
"""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (_dev, RERANK_INSTRUCT, QwenFormatter, fmt_metrics, load_split, metrics,
                    qwen_yes_minus_no)


class QwenScorer:
    def __init__(self, name, max_len, instruct, grad_ckpt):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(_dev())
        if grad_ckpt:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.config.use_cache = False
        self.fmt = QwenFormatter(self.tok, max_len, instruct)

    def __call__(self, pairs):
        enc = self.tok.pad({"input_ids": [self.fmt.ids(q, d) for q, d in pairs]},
                           return_tensors="pt").to(_dev())
        return qwen_yes_minus_no(self.model, enc, self.fmt.yes, self.fmt.no)

    def save(self, out):
        self.model.save_pretrained(out)
        self.tok.save_pretrained(out)


class CrossEncoderScorer:
    def __init__(self, name, max_len, grad_ckpt):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, dtype=torch.float32).to(_dev())
        if grad_ckpt:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        self.max_len = max_len

    def __call__(self, pairs):
        enc = self.tok([q for q, _ in pairs], [d for _, d in pairs], padding=True,
                       truncation="only_second", max_length=self.max_len,
                       return_tensors="pt").to(_dev())
        logits = self.model(**enc).logits
        return logits[:, -1]          # num_labels=1 -> the logit; 2 -> 'relevant' logit

    def save(self, out):
        self.model.save_pretrained(out)
        self.tok.save_pretrained(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-Reranker-0.6B")
    ap.add_argument("--kind", choices=["auto", "qwen", "ce"], default="auto")
    ap.add_argument("--mined", default="results/mined_judge.jsonl")
    ap.add_argument("--train-products", default="data/train/products.jsonl")
    ap.add_argument("--out", default="models/qwen3-reranker-ft")
    ap.add_argument("--instruct", default=RERANK_INSTRUCT)
    ap.add_argument("--loss", choices=["listwise", "bce"], default="listwise")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--n-neg", type=int, default=7)
    ap.add_argument("--neg-range", type=int, nargs=2, default=[0, 50])
    ap.add_argument("--groups-per-step", type=int, default=8, help="effective batch (queries)")
    ap.add_argument("--micro", type=int, default=1, help="groups per forward pass")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    ap.add_argument("--eval-split", default="data/public")
    ap.add_argument("--eval-system", required=True)
    ap.add_argument("--eval-cands", required=True)
    ap.add_argument("--eval-n", type=int, default=1000)
    ap.add_argument("--eval-depth", type=int, default=30)
    ap.add_argument("--eval-bs", type=int, default=32)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--use-holdout", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import get_linear_schedule_with_warmup

    from ecom_search.data import load_products

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    kind = args.kind
    if kind == "auto":
        kind = "qwen" if "qwen3-reranker" in args.model.lower() else "ce"
    scorer = (QwenScorer(args.model, args.max_len, args.instruct, args.grad_ckpt) if kind == "qwen"
              else CrossEncoderScorer(args.model, args.max_len, args.grad_ckpt))
    model = scorer.model
    print(f"reranker kind = {kind}")

    # ---------------- eval ----------------
    e_queries, e_pids, e_texts, e_gold = load_split(args.eval_split)
    C = np.load(args.eval_cands)[args.eval_system][: args.eval_n, : args.eval_depth]
    e_gold = e_gold[: len(C)]
    e_pairs = [(e_queries[i]["query"], e_texts[C[i, j]])
               for i in range(len(C)) for j in range(C.shape[1])]
    e_order = np.argsort([len(q) + len(d) for q, d in e_pairs])
    first_stage = metrics(C, e_gold, ks=(10,))

    def evaluate(tag):
        model.eval()
        out = np.empty(len(e_pairs), dtype=np.float32)
        with torch.inference_mode(), torch.autocast(_dev(), dtype=torch.bfloat16):
            for s in range(0, len(e_order), args.eval_bs):
                bi = e_order[s:s + args.eval_bs]
                out[bi] = scorer([e_pairs[i] for i in bi]).float().cpu().numpy()
        ranked = np.take_along_axis(C, np.argsort(-out.reshape(C.shape), 1), 1)
        m = metrics(ranked, e_gold, ks=(10,))
        print(f"[{tag}] first stage {fmt_metrics(first_stage)} -> reranked {fmt_metrics(m)}",
              flush=True)
        model.train()
        return m

    # ---------------- data ----------------
    products = load_products(args.train_products)
    rows = [json.loads(l) for l in open(args.mined, encoding="utf-8")]
    holdout = set(open(args.mined + ".holdout.txt").read().split())
    if not args.use_holdout:
        rows = [r for r in rows if r["qid"] not in holdout]
    lo, hi = args.neg_range
    rows = [r for r in rows if r["negs"]]
    for r in rows:
        r["pool"] = [n[0] for n in r["negs"] if lo <= n[1] < hi] or [n[0] for n in r["negs"]]
    print(f"training queries: {len(rows)}")

    zs = evaluate("zero-shot")
    log = {"args": vars(args), "kind": kind, "first_stage": first_stage, "zero_shot": zs,
           "evals": [], "best": None, "saved": False}
    best = zs["MRR@10"]
    os.makedirs(args.out, exist_ok=True)

    def maybe_save(m, tag):
        nonlocal best
        log["evals"].append({"tag": tag, **m})
        if m["MRR@10"] > best:
            best = m["MRR@10"]
            scorer.save(args.out)
            log["best"], log["saved"] = {"tag": tag, **m}, True
            print(f"  saved best -> {args.out}")
        json.dump(log, open(os.path.join(args.out, "train_log.json"), "w"), indent=1)

    steps_per_epoch = max(1, len(rows) // args.groups_per_step)
    total = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    model.train()
    step = 0
    for ep in range(1, args.epochs + 1):
        random.shuffle(rows)
        run = 0.0
        for st in range(steps_per_epoch):
            groups = rows[st * args.groups_per_step:(st + 1) * args.groups_per_step]
            for m0 in range(0, len(groups), args.micro):
                pairs, labels = [], []
                for r in groups[m0:m0 + args.micro]:
                    negs = random.sample(r["pool"], min(args.n_neg, len(r["pool"])))
                    negs += random.choices(r["pool"], k=args.n_neg - len(negs))
                    pairs += [(r["query"], products[p]) for p in [r["pos"]] + negs]
                    labels += [1.0] + [0.0] * args.n_neg
                with torch.autocast(_dev(), dtype=torch.bfloat16):
                    z = scorer(pairs).float()
                if args.loss == "listwise":
                    z = z.view(-1, 1 + args.n_neg)
                    loss = F.cross_entropy(z, torch.zeros(len(z), dtype=torch.long, device=_dev()))
                else:
                    y = torch.tensor(labels, device=_dev())
                    w = torch.where(y > 0, float(args.n_neg), 1.0)
                    loss = F.binary_cross_entropy_with_logits(z, y, weight=w)
                loss = loss * len(groups[m0:m0 + args.micro]) / len(groups)
                loss.backward()
                run += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                print(f"epoch {ep} step {st + 1}/{steps_per_epoch} loss {run / (st + 1):.4f}",
                      flush=True)
            if args.eval_every and step % args.eval_every == 0 and st + 1 < steps_per_epoch:
                maybe_save(evaluate(f"step {step}"), f"step {step}")
        maybe_save(evaluate(f"epoch {ep}"), f"epoch {ep}")
    print(f"best MRR@10 = {best:.3f}" + ("" if log["saved"] else
          "  (never beat zero-shot -> nothing saved, use the base model)"))


if __name__ == "__main__":
    main()
