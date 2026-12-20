#!/usr/bin/env python3
"""Gold-only Recall@k and MRR@k for a retrieve.py output file.

    python evaluate_recall.py --retrieval-results results/retrieval_results.json \
        --dialogues data/public/dialogues.jsonl --output results/eval_gold.json

Only the annotated target product counts as correct, so these numbers are a
lower bound: other products in the top-k may also satisfy the customer. The
README reports both these numbers and LLM-judge scores, which also accept
such alternatives.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecom_search.data import load_eval_queries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrieval-results", default="results/retrieval_results.json")
    ap.add_argument("--dialogues", default="data/public/dialogues.jsonl")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    gold = {q["qid"]: q["gold_pid"] for q in load_eval_queries(args.dialogues)}
    ranked = {r["qid"]: r["ranked_pids"]
              for r in json.loads(Path(args.retrieval_results).read_text())["results"]}
    missing = set(gold) - set(ranked)
    if missing:
        raise SystemExit(f"{len(missing)} dialogues have no ranking, e.g. {next(iter(missing))}")

    k, records = args.top_k, []
    for qid, g in gold.items():
        top = ranked[qid][:k]
        rank = top.index(g) + 1 if g in top else None
        records.append({"qid": qid, "gold_pid": g, "rank": rank})
    n = len(records)
    metrics = {f"recall@{k}": sum(r["rank"] is not None for r in records) / n,
               f"mrr@{k}": sum(1 / r["rank"] for r in records if r["rank"]) / n,
               "queries": n}
    print(json.dumps(metrics, indent=2))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"metrics": metrics, "records": records}, indent=2))


if __name__ == "__main__":
    main()
