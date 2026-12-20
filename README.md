# E-commerce Product Search System

[English](README.md) | [繁體中文](README.zh-TW.md)

This project finds products for a shopping assistant. It reads a **multi-turn shopping conversation** and returns the products that best fit what the customer asked for. The search runs in two stages:

**BM25 + fine-tuned bi-encoder (gte-modernbert-base) → Reciprocal Rank Fusion → fine-tuned Qwen3-Reranker-0.6B**

The top-ranked products can then be passed to a small LLM (Qwen2.5-1.5B-Instruct) to write a grounded salesbot reply.

| Public set, judged by an LLM | Recall@10 | MRR@10 |
|---|---|---|
| Final system | **0.980** | **0.911** |

A full run on the public set takes about **5 minutes on one RTX 5090** with **1.35 GB** peak VRAM. It also fits on an 8 GB GPU: an RTX 3070 is estimated at about 21 minutes.

![System architecture](docs/architecture.png)

## How it works

### Stage 1: candidate retrieval (recall)
- **BM25** over `title title description`. The title is repeated so it counts more. Uses light stemming, k1 = 1.2, b = 0.75, and is built with scikit-learn.
- **Dense bi-encoder**: `Alibaba-NLP/gte-modernbert-base`, fine-tuned with InfoNCE on in-batch negatives plus 3 mined hard negatives per query (τ = 0.05).
- Each retriever returns its top 200. **RRF** (k = 60, equal weights) merges the two lists, and the **top 50** go to the reranker.

### Stage 2: precision reranking
- **Qwen3-Reranker-0.6B** scores each (conversation, product) pair as `z = logit("yes") − logit("no")`.
- It is fine-tuned with a **listwise loss**: softmax cross-entropy over 1 positive and 7 hard negatives. This directly trains the model to put the right product first.
- **Memory saving**: only the last hidden state is multiplied by the two `lm_head` rows for "yes" and "no". The full `batch × seq × 151k` logits are never computed, which cuts peak VRAM from 14.9 GB to 1.35 GB.

### Training data: removing false negatives
A conversation often has several acceptable products besides the annotated one. Using those as negatives would teach the model to push correct answers down. Negatives are mined from the RRF(BM25, zero-shot bge-base) top-100 on the **train** split. The top 20 are labelled by an LLM judge (Qwen2.5-1.5B-Instruct), and any product it accepts is never used as a negative. The same mined file trains both the bi-encoder and the reranker.

### Stage 3: grounded response generation (offline experiment)
`scripts/generate_q2.py` compares four prompts on 8 sampled conversations: no retrieval, top-1, top-3, and top-3 with grounding rules. It is an analysis experiment, not part of the retrieval pipeline. Main findings:
- Without retrieval, the LLM made up products that do not exist in 6 of 8 cases.
- When given 3 candidates, the model almost always picked the first one. This makes ranking quality (MRR) matter most.

## Results

All numbers are on the public set. *Gold-only* counts only the annotated product as correct, so it is a lower bound. *Judge* also accepts other products that an LLM judge considers a valid answer.

**First stage, zero-shot (gold only)**

| Method | R@10 | R@50 | MRR@10 |
|---|---|---|---|
| BM25 | 0.785 | 0.891 | 0.609 |
| bge-base (dense) | 0.566 | 0.763 | 0.336 |
| Qwen3-Embedding-0.6B (dense) | 0.605 | 0.797 | 0.375 |
| BM25 + Qwen3-Embedding (RRF) | 0.776 | 0.922 | 0.538 |

**Fine-tuned bi-encoders, hybrid with BM25 (gold only)**

| Bi-encoder | Hybrid R@10 | Hybrid R@50 | Hybrid MRR@10 |
|---|---|---|---|
| bge-base | 0.915 | 0.977 | 0.757 |
| e5-base | 0.901 | 0.969 | 0.726 |
| **gte-modernbert-base** | **0.922** | **0.981** | 0.759 |
| bge-large | 0.918 | 0.977 | 0.766 |
| bge-base, in-batch negatives only (ablation) | 0.880 | 0.967 | 0.701 |

**End-to-end (judge, 8 GB VRAM cap)**

| Setup | Rerank depth | R@10 | MRR@10 |
|---|---|---|---|
| All zero-shot (BM25 + Qwen3-Embedding, Qwen3-Reranker) | — | 0.939 | 0.799 |
| Fine-tuned bi-encoder + zero-shot Qwen3-Reranker | 30 | 0.966 | 0.822 |
| + fine-tuned bge-reranker-v2-m3 | 30 | 0.979 | 0.903 |
| + fine-tuned Qwen3-Reranker (listwise) | 30 | 0.977 | 0.909 |
| **+ fine-tuned Qwen3-Reranker (listwise)** | **50** | **0.980** | **0.911** |

## Project structure

```
retrieve.py             CLI: dialogues + products -> ranked product IDs (JSON)
evaluate_recall.py      CLI: gold-only Recall@k / MRR@k
ecom_search/
  pipeline.py           the full retrieval + reranking pipeline
  data.py               JSONL loaders for dialogues and products
scripts/
  common.py             shared helpers: query formats, BM25, encoders, rerankers, metrics
  mine_negatives.py     hard-negative mining with false-negative filtering
  train_biencoder.py    bi-encoder fine-tuning (InfoNCE)
  train_reranker.py     reranker fine-tuning (listwise or BCE)
  export_models.py      export both models in bf16 to models/
  exp1_retrieval.py     first-stage experiments (BM25 / dense / hybrid)
  exp2_rerank.py        reranker and rerank-depth experiments
  exp2b_fusion.py       RRF weight experiments
  sim3070.py            run retrieve.py under an 8 GB VRAM cap
  run_all.py            full model sweep with ablations -> results/SUMMARY.md
  generate_q2.py        grounded response generation experiment
train.sh                train both released models end to end
download.sh             download the fine-tuned models
docs/architecture.png
```

## Quick start

### 1. Environment
```bash
conda create -n ecom-search python=3.12 -y && conda activate ecom-search
pip install -r requirements.txt
```

### 2. Data
The dataset is not included in this repository. Put each split under `data/<split>/` with two files:

```jsonc
// dialogues.jsonl, one per line
{"dialogue_id": "...", "conversation": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "target": "<parent_asin>"}
// products.jsonl, one per line
{"parent_asin": "...", "title": "...", "description": "..."}
```
`target` is needed only for training and evaluation.

### 3. Download the models and run
```bash
bash download.sh        # fine-tuned bi-encoder + reranker (bf16, ~1.5 GB) -> models/
```
```bash
python retrieve.py --dialogues data/public/dialogues.jsonl \
    --products data/public/products.jsonl --output results/retrieval_results.json
```
```bash
python evaluate_recall.py --retrieval-results results/retrieval_results.json \
    --dialogues data/public/dialogues.jsonl
```

You can also call the pipeline from Python:
```python
from ecom_search import load_products, load_queries, retrieve_and_rerank

results = retrieve_and_rerank(load_queries("dialogues.jsonl"),
                              load_products("products.jsonl"), top_k=10)
```

Every setting can be overridden with an environment variable, for example `ESS_RERANK_DEPTH=30`, `ESS_BM25_WEIGHT=0` (dense only) or `ESS_RERANKER=none` (no reranking). See the top of [`ecom_search/pipeline.py`](ecom_search/pipeline.py) for the full list.

## Training from scratch
```bash
bash train.sh           # about 2 h on one RTX 5090
```
For the full sweep (4 bi-encoders, 3 rerankers and the ablations, about 5 h):
```bash
nohup python scripts/run_all.py > run_all.out 2>&1 &
```

> **About the LLM judge.** The judge-based scores above and the judge-labelled negatives come from the benchmark's own evaluator, `evaluate.py`, which is not redistributed here. If you have it, put it in the repository root: `train.sh` and `run_all.py` will use it. Without it, the scripts filter false negatives with zero-shot Qwen3-Reranker instead and report gold-only metrics. In our experiments, the two filters gave the bi-encoder almost the same results (hybrid R@10 0.915 vs 0.915).

## Background
This started as a course assignment for Applied Deep Learning (2026) and was then cleaned up into a standalone project. Only the train split was used for training. The public split was used only for evaluation and model selection.
