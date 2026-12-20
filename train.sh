#!/usr/bin/env bash
# Train the two released models from scratch (~2 h on one RTX 5090).
# Run from the repository root with the dataset in data/train and data/public
# (each split has dialogues.jsonl and products.jsonl).
#
# Hard-negative false-negative filtering uses the benchmark's LLM judge
# (Qwen2.5-1.5B-Instruct, evaluate.py from the original benchmark kit) when
# evaluate.py is present in the repository root. That file is not bundled; without it the
# script falls back to filtering with zero-shot Qwen3-Reranker-0.6B.
#
# The full model sweep used for the experiments is:  python scripts/run_all.py
set -euo pipefail
cd "$(dirname "$0")"

if [ -f evaluate.py ]; then
    FILTER=(--teacher none --judge-depth 20)
    echo "False-negative filter: LLM judge (evaluate.py)"
else
    FILTER=(--teacher qwen3-rr-0.6b --judge-depth 0)
    echo "False-negative filter: zero-shot Qwen3-Reranker (evaluate.py not found)"
fi

# 1. Hard negatives on TRAIN: RRF(BM25, zero-shot bge-base) top-100 candidates;
#    suspected false negatives (other acceptable products) are never negatives.
python scripts/mine_negatives.py --split data/train --encoder bge-base \
    "${FILTER[@]}" --out results/mined_judge.jsonl

# 2. Bi-encoder: gte-modernbert-base, InfoNCE with in-batch + 3 hard negatives.
python scripts/train_biencoder.py --model gte-modernbert --mined results/mined_judge.jsonl \
    --out models/bienc-gte-modernbert --epochs 3 --bs 64 --n-neg 3 --lr 2e-5

# 3. First-stage candidates on public (only used to monitor reranker training).
python scripts/exp1_retrieval.py --split data/public --models models/bienc-gte-modernbert \
    --qfmts full --out results/exp1_best

# 4. Reranker: Qwen3-Reranker-0.6B, listwise loss (1 positive + 7 negatives).
python scripts/train_reranker.py --model Qwen/Qwen3-Reranker-0.6B \
    --mined results/mined_judge.jsonl --out models/qwen3-reranker-listwise \
    --loss listwise --lr 1e-5 --epochs 1 --n-neg 7 \
    --eval-cands results/exp1_best/cands_public.npz \
    --eval-system "hybrid(bienc-gte-modernbert|full + 1.0*bm25)" --eval-depth 30 --eval-every 200

# 5. Export in bf16 to the layout ecom_search/pipeline.py loads (models/encoder, models/qwen3-reranker).
python scripts/export_models.py --encoder models/bienc-gte-modernbert \
    --reranker models/qwen3-reranker-listwise --out models --zip models.zip

# 6. Inference + gold-only evaluation.
python retrieve.py --dialogues data/public/dialogues.jsonl \
    --products data/public/products.jsonl --output results/retrieval_results.json
python evaluate_recall.py --retrieval-results results/retrieval_results.json \
    --dialogues data/public/dialogues.jsonl --output results/eval_gold.json
