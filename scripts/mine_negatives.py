#!/usr/bin/env python3
"""Mine hard negatives on the TRAIN split, with false-negative filtering.

    python scripts/mine_negatives.py --split data/train --encoder bge-base \
        --teacher qwen3-rr-0.6b --teacher-depth 30 --out results/mined_train.jsonl

1. Candidates: RRF(BM25, zero-shot dense) top --depth over the train pool.
2. Teacher (Qwen3-Reranker) scores gold + top --teacher-depth candidates.
3. A candidate is a *suspected false negative* (probably also acceptable to
   the judge) when  P_teacher(yes) >= --fn-abs  or  >= --fn-rel * P(gold).
   Those are written to "fn" and never used as negatives (RocketQA-style
   denoising). Candidates below --teacher-depth are kept unscored.

Output: one JSON line per dialogue
  {"qid","query","pos","negs":[[pid, rank, p_yes|null, judge|null], ...],
   "fn":[same format], "p_gold"}
plus a held-out list (--holdout) written to <out>.holdout.txt that the
trainers skip, so you also have an in-distribution train dev set.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from common import (_dev, BM25, QUERY_FORMATS, Timer, bm25_doc, dense_search, encode,
                    fmt_metrics, load_encoder, load_reranker, load_split, metrics, rrf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="data/train")
    ap.add_argument("--encoder", default="bge-base")
    ap.add_argument("--qfmt", default="full")
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--teacher", default="qwen3-rr-0.6b", help="'none' to skip filtering")
    ap.add_argument("--teacher-depth", type=int, default=30)
    ap.add_argument("--teacher-bs", type=int, default=32)
    ap.add_argument("--fn-abs", type=float, default=0.5)
    ap.add_argument("--fn-rel", type=float, default=0.8)
    ap.add_argument("--judge-depth", type=int, default=0,
                    help="label the top-K candidates with the benchmark LLM judge (evaluate.py, not bundled); "
                         "when >0 the judge decides false negatives instead of the teacher")
    ap.add_argument("--judge-bs", type=int, default=32)
    ap.add_argument("--holdout", type=int, default=300)
    ap.add_argument("--out", default="results/mined_train.jsonl")
    args = ap.parse_args()

    import torch

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    queries, pids, texts, gold = load_split(args.split)
    qtexts = [QUERY_FORMATS[args.qfmt](q["query"]) for q in queries]

    with Timer("bm25"):
        bm_idx, _ = BM25().fit([bm25_doc(t) for t in texts]).search(
            [q["query"] for q in queries], k=args.depth)
    with Timer("dense"):
        model, qp, dp = load_encoder(args.encoder)
        d_emb = encode(model, texts, dp)
        q_emb = encode(model, qtexts, qp)
        de_idx, _ = dense_search(q_emb, d_emb, args.depth)
        del model, d_emb, q_emb
        torch.cuda.empty_cache()
    cand = rrf([de_idx, bm_idx], k=args.depth)
    print("candidate pool:", fmt_metrics(metrics(cand, gold)))

    T = min(args.teacher_depth, args.depth)
    p_cand = np.full((len(queries), T), np.nan, dtype=np.float32)
    p_gold = np.full(len(queries), np.nan, dtype=np.float32)
    if args.teacher.lower() != "none":
        rr = load_reranker(args.teacher, batch_size=args.teacher_bs)
        pairs = [(qtexts[i], texts[cand[i, j]]) for i in range(len(queries)) for j in range(T)]
        pairs += [(qtexts[i], texts[gold[i]]) for i in range(len(queries))]
        with Timer(f"teacher on {len(pairs)} pairs"):
            s = rr.score(pairs)
        p_cand = s[: len(queries) * T].reshape(len(queries), T)
        p_gold = s[len(queries) * T:]
        del rr
        torch.cuda.empty_cache()

    J = min(args.judge_depth, args.depth)
    judge_lab: dict[tuple[int, int], bool] = {}
    if J > 0:
        try:   # LLM judge = evaluate.py of the original benchmark kit (not bundled)
            from evaluate import DEFAULT_MODEL, JudgeItem, LLMJudge
        except ImportError as e:
            raise SystemExit(
                "--judge-depth needs the benchmark's evaluate.py (LLMJudge) on PYTHONPATH. "
                "Without it, use --judge-depth 0 --teacher qwen3-rr-0.6b "
                "(Qwen3-Reranker false-negative filter).") from e
        from tqdm import tqdm

        items = []
        for i, q in enumerate(queries):
            for r in range(J):
                d = int(cand[i, r])
                if d < 0 or d == gold[i]:
                    continue
                items.append(JudgeItem(qid=str(i), rank=r, gold_pid=pids[gold[i]],
                                       candidate_pid=pids[d], conversation=q["query"],
                                       gold_product=texts[gold[i]],
                                       candidate_product=texts[d]))
        items.sort(key=lambda it: len(it.conversation) + len(it.gold_product)
                   + len(it.candidate_product))
        judge = LLMJudge(os.environ.get("ESS_JUDGE_MODEL", DEFAULT_MODEL), _dev())
        with Timer(f"LLM judge on {len(items)} pairs"):
            for s in tqdm(range(0, len(items), args.judge_bs), desc="judge"):
                for row in judge.judge_batch(items[s:s + args.judge_bs]):
                    judge_lab[(int(row["qid"]), row["rank"])] = bool(row["relevant"])
        del judge
        torch.cuda.empty_cache()
        acc = np.mean(list(judge_lab.values()))
        print(f"judge accepted {acc:.1%} of non-gold top-{J} candidates "
              f"({acc * len(judge_lab) / len(queries):.2f} per query)")

    random.seed(0)
    holdout = set(random.sample([q["qid"] for q in queries], min(args.holdout, len(queries) // 10)))
    n_fn, n_neg = 0, 0
    with open(args.out, "w", encoding="utf-8") as f:
        for i, q in enumerate(queries):
            negs, fns = [], []
            for r in range(args.depth):
                d = int(cand[i, r])
                if d < 0 or d == gold[i]:
                    continue
                p = float(p_cand[i, r]) if r < T and not np.isnan(p_cand[i, r]) else None
                j = judge_lab.get((i, r))
                if j is not None:
                    is_fn = j
                elif J > 0:
                    is_fn = False       # below judge depth: treat as negative
                else:
                    is_fn = p is not None and (p >= args.fn_abs or p >= args.fn_rel * p_gold[i])
                (fns if is_fn else negs).append([pids[d], r, p, j])
            n_fn += len(fns)
            n_neg += len(negs)
            f.write(json.dumps({
                "qid": q["qid"], "query": q["query"], "pos": pids[gold[i]],
                "negs": negs, "fn": fns,
                "p_gold": None if np.isnan(p_gold[i]) else float(p_gold[i]),
            }, ensure_ascii=False) + "\n")
    with open(args.out + ".holdout.txt", "w") as f:
        f.write("\n".join(sorted(holdout)))

    print(f"wrote {args.out}: {len(queries)} queries, avg {n_neg / len(queries):.1f} negatives, "
          f"avg {n_fn / len(queries):.2f} suspected false negatives removed")
    if not np.isnan(p_gold).all():
        print(f"teacher P(yes) on gold: mean {np.nanmean(p_gold):.3f}, "
              f"<0.5 for {np.mean(p_gold < 0.5):.1%} of queries")


if __name__ == "__main__":
    main()
