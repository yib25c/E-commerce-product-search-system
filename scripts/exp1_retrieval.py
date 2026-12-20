#!/usr/bin/env python3
"""Exp 1 – first-stage retrieval: BM25 vs zero-shot dense vs hybrid (RRF).

Run from the repository root (data/ must contain the split):

    python scripts/exp1_retrieval.py --split data/public \
        --models bge-base e5-base qwen3-emb-0.6b --qfmts full reverse user

Outputs (in --out):
    exp1_<split>.csv        one row per system, gold-only metrics + time
    cands_<split>.npz       top-200 candidate indices per system (input of exp2)
    emb_<model>_<split>.pt  cached product embeddings (re-runs are fast)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (BM25, QUERY_FORMATS, Timer, bm25_doc, dense_search, encode,
                    fmt_metrics, load_encoder, load_split, metrics, rrf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/public")
    ap.add_argument("--models", nargs="*", default=["bge-base", "e5-base", "qwen3-emb-0.6b"],
                    help="preset names from common.DENSE_PRESETS or a model path")
    ap.add_argument("--qfmts", nargs="*", default=["full", "reverse", "user"])
    ap.add_argument("--depth", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-queries", type=int, default=0, help="0 = all")
    ap.add_argument("--out", default="results/exp1")
    args = ap.parse_args()

    import torch

    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(args.split))
    queries, pids, texts, gold = load_split(args.split)
    if args.max_queries:
        queries, gold = queries[: args.max_queries], gold[: args.max_queries]
    print(f"{tag}: {len(queries)} queries, {len(texts)} products")

    rows, cands = [], {}

    def record(name, idx, sec):
        m = metrics(idx, gold)
        print(f"{name:40s} {fmt_metrics(m)}  ({sec:.0f}s)", flush=True)
        rows.append({"system": name, **m, "seconds": round(sec, 1)})
        cands[name] = idx.astype(np.int32)

    # ---------------- BM25 ----------------
    with Timer("bm25 index") as t_fit:
        bm = BM25().fit([bm25_doc(x) for x in texts])
    with Timer("bm25 search") as t:
        bm_idx, _ = bm.search([q["query"] for q in queries], k=args.depth)
    record("bm25", bm_idx, t_fit.sec + t.sec)

    # ---------------- Dense ----------------
    for model_name in args.models:
        short = os.path.basename(os.path.normpath(model_name))
        with Timer(f"load {short}"):
            model, qp, dp = load_encoder(model_name, args.max_len)
        cache = os.path.join(args.out, f"emb_{short}_{tag}_{args.max_len}.pt")
        if os.path.exists(cache):
            d_emb = torch.load(cache).to(model.device)
            doc_sec = float("nan")
            print(f"loaded cached embeddings {cache}")
        else:
            torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
            with Timer(f"encode {len(texts)} products with {short}") as t:
                d_emb = encode(model, texts, dp, args.batch_size)
            doc_sec = t.sec
            torch.save(d_emb.cpu(), cache)
            if torch.cuda.is_available():
                print(f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

        best = None
        for f in args.qfmts:
            with Timer(f"queries {f}") as t:
                q_emb = encode(model, [QUERY_FORMATS[f](q["query"]) for q in queries], qp,
                               args.batch_size)
                idx, _ = dense_search(q_emb, d_emb, args.depth)
            name = f"{short}|{f}"
            record(name, idx, t.sec + (doc_sec if f == args.qfmts[0] else 0))
            r10 = rows[-1]["R@100"]
            if best is None or r10 > best[0]:
                best = (r10, name, idx)

        # ---------------- Hybrid ----------------
        _, bname, bidx = best
        for w in (1.0, 0.5):
            h = rrf([bidx, bm_idx], k=args.depth, weights=[1.0, w])
            record(f"hybrid({bname} + {w}*bm25)", h, 0.0)

        del model, d_emb
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- Save ----------------
    csv_path = os.path.join(args.out, f"exp1_{tag}.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(args.out, f"cands_{tag}.npz"), **cands)
    print(f"\nSaved {csv_path} and candidates for {len(cands)} systems.")
    print("Systems available for exp2:", ", ".join(cands))


if __name__ == "__main__":
    main()
