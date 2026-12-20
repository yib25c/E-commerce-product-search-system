#!/usr/bin/env python3
"""Fine-tune the first-stage bi-encoder with InfoNCE (in-batch + hard negatives).

    python scripts/train_biencoder.py --model bge-base --mined results/mined_train.jsonl \
        --out models/bienc-bge-base --epochs 3 --bs 64 --n-neg 3

Loss for a batch of B queries, each with 1 positive and n hard negatives:
    candidates = [p_1..p_B, n_1,1..n_B,n]   (B*(1+n) documents)
    L = mean_i  -log  exp(s(q_i,p_i)/t) / sum_c exp(s(q_i,c)/t)
s = cosine similarity, t = temperature. Every other query's positive and
negatives act as extra (in-batch) negatives.

After every epoch the model is evaluated on --eval-split (gold-only metrics,
dense and hybrid with BM25); the best checkpoint (by hybrid R@50) is saved.
Epoch 0 = zero-shot model, so you get the before/after numbers for the report.
"""

from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (_dev, BM25, DENSE_PRESETS, QUERY_FORMATS, Timer, bm25_doc, dense_search,
                    fmt_metrics, load_split, metrics, rrf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bge-base")
    ap.add_argument("--mined", default="results/mined_train.jsonl")
    ap.add_argument("--out", default="models/bienc")
    ap.add_argument("--train-products", default="data/train/products.jsonl")
    ap.add_argument("--qfmt", default="full")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--n-neg", type=int, default=3, help="hard negatives per query (0 = in-batch only)")
    ap.add_argument("--neg-range", type=int, nargs=2, default=[3, 60],
                    help="sample negatives whose first-stage rank is in [lo, hi)")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--q-len", type=int, default=256)
    ap.add_argument("--d-len", type=int, default=384)
    ap.add_argument("--eval-split", default="data/public")
    ap.add_argument("--eval-len", type=int, default=512)
    ap.add_argument("--use-holdout", action="store_true",
                    help="also train on the held-out train queries")
    ap.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false",
                    help="gradient checkpointing is ON by default (saves a lot of VRAM)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from transformers import get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = _dev()
    hf, qp, dp = DENSE_PRESETS.get(args.model, (args.model, "", ""))
    model = SentenceTransformer(hf, device=dev, trust_remote_code=True)  # fp32 master weights
    if args.grad_ckpt:
        model[0].auto_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})

    # ---------------- data ----------------
    from ecom_search.data import load_products

    train_products = load_products(args.train_products)
    rows = [json.loads(l) for l in open(args.mined, encoding="utf-8")]
    holdout = set(open(args.mined + ".holdout.txt").read().split())
    if not args.use_holdout:
        rows = [r for r in rows if r["qid"] not in holdout]
    lo, hi = args.neg_range
    for r in rows:
        r["pool"] = [n[0] for n in r["negs"] if lo <= n[1] < hi] or [n[0] for n in r["negs"]]
    print(f"training queries: {len(rows)}")

    # ---------------- eval ----------------
    e_queries, e_pids, e_texts, e_gold = load_split(args.eval_split)
    e_q = [QUERY_FORMATS[args.qfmt](q["query"]) for q in e_queries]
    with Timer("eval bm25"):
        e_bm, _ = BM25().fit([bm25_doc(t) for t in e_texts]).search(
            [q["query"] for q in e_queries], k=200)

    def evaluate(tag):
        model.eval()
        model.max_seq_length = args.eval_len
        with torch.autocast(_dev(), dtype=torch.bfloat16), torch.inference_mode():
            d = model.encode([dp + t for t in e_texts], batch_size=256, convert_to_tensor=True,
                             normalize_embeddings=True, show_progress_bar=False).half()
            q = model.encode([qp + t for t in e_q], batch_size=256, convert_to_tensor=True,
                             normalize_embeddings=True, show_progress_bar=False).half()
        idx, _ = dense_search(q, d, 200)
        md, mh = metrics(idx, e_gold), metrics(rrf([idx, e_bm], k=200), e_gold)
        print(f"[{tag}] dense : {fmt_metrics(md)}")
        print(f"[{tag}] hybrid: {fmt_metrics(mh)}", flush=True)
        model.train()
        return mh["R@50"], md, mh

    def embed(texts, max_len):
        model.max_seq_length = max_len
        feats = model.tokenize(texts)
        feats = {k: v.to(dev) for k, v in feats.items()}
        return F.normalize(model(feats)["sentence_embedding"], dim=-1)

    def save_prefixes():
        json.dump({"query": qp, "doc": dp},
                  open(os.path.join(args.out, "hw2_prefixes.json"), "w"))

    log = []
    best, md0, mh0 = evaluate("epoch 0 / zero-shot")
    log.append({"epoch": 0, "train_loss": None, "dense": md0, "hybrid": mh0})
    best_ep = 0
    os.makedirs(args.out, exist_ok=True)
    model.save(args.out)
    save_prefixes()

    steps_per_epoch = max(1, len(rows) // args.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps_per_epoch * args.epochs),
                                            steps_per_epoch * args.epochs)
    model.train()
    for ep in range(1, args.epochs + 1):
        random.shuffle(rows)
        tot = 0.0
        for st in range(steps_per_epoch):
            batch = rows[st * args.bs:(st + 1) * args.bs]
            qs = [qp + QUERY_FORMATS[args.qfmt](r["query"]) for r in batch]
            docs = [dp + train_products[r["pos"]] for r in batch]
            for r in batch:
                k = min(args.n_neg, len(r["pool"]))
                docs += [dp + train_products[p] for p in random.sample(r["pool"], k)]
            with torch.autocast(_dev(), dtype=torch.bfloat16):
                q_emb = embed(qs, args.q_len)
                d_emb = embed(docs, args.d_len)
                logits = (q_emb @ d_emb.T).float() / args.temp
                loss = F.cross_entropy(logits, torch.arange(len(batch), device=dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += loss.item()
            if (st + 1) % 20 == 0:
                print(f"epoch {ep} step {st + 1}/{steps_per_epoch} loss {tot / (st + 1):.4f}",
                      flush=True)
        score, md, mh = evaluate(f"epoch {ep}")
        log.append({"epoch": ep, "train_loss": tot / steps_per_epoch, "dense": md, "hybrid": mh})
        if score > best:
            best, best_ep = score, ep
            model.save(args.out)
            save_prefixes()
            print(f"  saved best -> {args.out}")
    json.dump({"args": vars(args), "log": log, "best_epoch": best_ep,
               "best": log[best_ep]}, open(os.path.join(args.out, "train_log.json"), "w"),
              indent=1)
    print(f"best hybrid R@50 = {best:.3f}")


if __name__ == "__main__":
    main()
