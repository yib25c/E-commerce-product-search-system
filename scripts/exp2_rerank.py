#!/usr/bin/env python3
"""Exp 2 – zero-shot reranking of exp1 candidates.

    python scripts/exp2_rerank.py --split data/public \
        --system "hybrid(qwen3-emb-0.6b|full + 1.0*bm25)" \
        --rerankers bge-rr-base bge-rr-v2-m3 qwen3-rr-0.6b --depths 20 50 100

Each reranker scores the top max(depths) candidates once; smaller depths reuse
those scores, so you see the accuracy/time trade-off of rerank depth for free.
For every reranker it also writes a submission-format JSON (best depth) that
you can feed to evaluate.py to get the real judge score.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (QUERY_FORMATS, Timer, fmt_metrics, load_reranker, load_split,
                    metrics, save_json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/public")
    ap.add_argument("--cands", default="", help="default: results/exp1/cands_<split>.npz")
    ap.add_argument("--system", required=True, help="key printed at the end of exp1")
    ap.add_argument("--rerankers", nargs="*", default=["bge-rr-base", "bge-rr-v2-m3",
                                                       "qwen3-rr-0.6b"])
    ap.add_argument("--depths", nargs="*", type=int, default=[20, 50, 100])
    ap.add_argument("--qfmt", default="full", choices=list(QUERY_FORMATS))
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-queries", type=int, default=0)
    ap.add_argument("--instruct", default="", help="custom instruction for Qwen reranker")
    ap.add_argument("--out", default="results/exp2")
    args = ap.parse_args()

    import torch

    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(os.path.normpath(args.split))
    queries, pids, texts, gold = load_split(args.split)
    cands = np.load(args.cands or f"results/exp1/cands_{tag}.npz")
    if args.system not in cands:
        sys.exit(f"unknown system; choose from: {list(cands.keys())}")
    C = cands[args.system]
    if args.max_queries:
        queries, gold, C = queries[: args.max_queries], gold[: args.max_queries], C[: args.max_queries]
    D = max(args.depths)
    C = C[:, :D]
    print(f"first stage {args.system}: {fmt_metrics(metrics(C, gold))}")

    qtexts = [QUERY_FORMATS[args.qfmt](q["query"]) for q in queries]
    pairs = [(qtexts[i], texts[C[i, j]]) for i in range(len(queries)) for j in range(D)]

    rows = [{"reranker": "none", "depth": 0, **metrics(C, gold), "seconds": 0}]
    for name in args.rerankers:
        short = os.path.basename(os.path.normpath(name))
        with Timer(f"load {short}"):
            kw = {"batch_size": args.batch_size}
            if "qwen" not in name.lower():
                kw["max_len"] = args.max_len
            elif args.instruct:
                kw["instruct"] = args.instruct
            rr = load_reranker(name, **kw)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with Timer(f"{short} scoring {len(pairs)} pairs") as t:
            S = rr.score(pairs).reshape(len(queries), D)
        vram = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
        np.save(os.path.join(args.out, f"scores_{short}_{tag}.npy"), S)

        best = None
        for d in sorted(args.depths):
            order = np.argsort(-S[:, :d], axis=1)
            ranked = np.take_along_axis(C[:, :d], order, 1)
            m = metrics(ranked, gold, ks=(10,))
            sec = t.sec * d / D           # scoring time is linear in depth
            print(f"  {short:20s} depth={d:4d}  {fmt_metrics(m)}  (~{sec:.0f}s, "
                  f"peak {vram:.1f} GiB)")
            rows.append({"reranker": short, "depth": d, **m, "seconds": round(sec, 1)})
            if best is None or m["MRR@10"] > best[0]:
                best = (m["MRR@10"], d, ranked)

        _, d, ranked = best
        sub = {"top_k": 10, "results": [
            {"qid": q["qid"], "ranked_pids": [pids[k] for k in ranked[i, :10]]}
            for i, q in enumerate(queries)]}
        path = os.path.join(args.out, f"submission_{short}_d{d}_{tag}.json")
        save_json(path, sub)
        print(f"  -> {path}")
        del rr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    csv_path = os.path.join(args.out, f"exp2_{tag}.csv")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {csv_path}")


if __name__ == "__main__":
    main()
