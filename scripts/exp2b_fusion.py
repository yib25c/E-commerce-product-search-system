#!/usr/bin/env python3
"""Exp 2b – (CPU, seconds) combine reranker scores with first-stage ranks.

Reuses scores saved by exp2, so no GPU is needed:

    python scripts/exp2b_fusion.py --split data/public \
        --system "hybrid(qwen3-emb-0.6b|full + 1.0*bm25)" --scores results/exp2/scores_qwen3-rr-0.6b_public.npy

final(d) = 1/(c + rerank_rank) + w * 1/(c + first_stage_rank)
w = 0 is pure reranking. Small w often fixes reranker mistakes on near-ties.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import fmt_metrics, load_split, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/public")
    ap.add_argument("--cands", default="")
    ap.add_argument("--system", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--c", type=int, default=10)
    args = ap.parse_args()

    tag = os.path.basename(os.path.normpath(args.split))
    queries, pids, texts, gold = load_split(args.split)
    S = np.load(args.scores)
    C = np.load(args.cands or f"results/exp1/cands_{tag}.npz")[args.system]
    nq, D = S.shape
    C, gold = C[:nq, :D], gold[:nq]

    for depth in sorted({d for d in (20, 30, 50, 100) if d <= D} | {D}):
        if depth > D:
            continue
        s, c = S[:, :depth], C[:, :depth]
        rr_rank = np.argsort(np.argsort(-s, 1), 1) + 1          # 1 = best
        ret_rank = np.arange(1, depth + 1)[None, :]
        for w in (0.0, 0.1, 0.2, 0.3, 0.5, 1.0):
            f = 1.0 / (args.c + rr_rank) + w / (args.c + ret_rank)
            ranked = np.take_along_axis(c, np.argsort(-f, 1), 1)
            print(f"depth={depth:3d} w={w:.1f}  {fmt_metrics(metrics(ranked, gold, ks=(10,)))}")


if __name__ == "__main__":
    main()
