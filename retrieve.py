#!/usr/bin/env python3
"""Rank products for every dialogue and write the top-k product IDs as JSON.

    python retrieve.py --dialogues data/public/dialogues.jsonl \
        --products data/public/products.jsonl --output results/retrieval_results.json

Output: {"top_k": k, "results": [{"qid": ..., "ranked_pids": [...]}, ...]}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ecom_search import DEFAULT_TOP_K, load_products, load_queries, retrieve_and_rerank


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dialogues", default="data/public/dialogues.jsonl")
    ap.add_argument("--products", default="data/public/products.jsonl")
    ap.add_argument("--output", default="results/retrieval_results.json")
    ap.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    queries = load_queries(args.dialogues)
    products = load_products(args.products)
    results = retrieve_and_rerank(queries, products, top_k=args.top_k)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps({"top_k": args.top_k, "results": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(out)
    print(f"Saved {len(results)} ranked lists -> {out}")


if __name__ == "__main__":
    main()
