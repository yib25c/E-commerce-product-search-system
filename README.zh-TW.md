# 電商商品搜尋系統

[English](README.md) | [繁體中文](README.zh-TW.md)

這個專案替購物助理找商品：讀進一段**多輪購物對話**，回傳最符合顧客需求的商品。搜尋分成兩個階段：

**BM25 + 微調的 bi-encoder（gte-modernbert-base）→ Reciprocal Rank Fusion → 微調的 Qwen3-Reranker-0.6B**

排名最前面的商品可以再交給小型 LLM（Qwen2.5-1.5B-Instruct），產生有根據的銷售回覆。

| Public set（LLM judge 評分） | Recall@10 | MRR@10 |
|---|---|---|
| 最終系統 | **0.980** | **0.911** |

完整跑一次 public set，在**一張 RTX 5090 上約 5 分鐘**，VRAM 峰值 **1.35 GB**。8 GB 顯示卡也跑得動，RTX 3070 估計約 21 分鐘。

![系統架構](docs/architecture.png)

## 運作方式

### 第一階段：候選召回
- **BM25**：對 `title title description` 建索引，標題重複兩次以提高權重。使用輕量 stemming，k1 = 1.2、b = 0.75，用 scikit-learn 實作。
- **Dense bi-encoder**：`Alibaba-NLP/gte-modernbert-base`，用 InfoNCE 微調，負例包含 in-batch negatives，以及每個 query 3 個挖掘出來的 hard negatives（τ = 0.05）。
- 兩個檢索器各取前 200 名，用 **RRF**（k = 60、權重相同）合併，**前 50 名**送進 reranker。

### 第二階段：精排
- **Qwen3-Reranker-0.6B** 對每組（對話, 商品）打分：`z = logit("yes") − logit("no")`。
- 用 **listwise loss** 微調：對 1 個正例和 7 個 hard negatives 做 softmax cross-entropy，直接訓練模型把正確商品排在第一。
- **節省記憶體**：只把最後一個 hidden state 乘上 `lm_head` 中「yes」和「no」兩列，不計算完整的 `batch × seq × 151k` logits，VRAM 峰值從 14.9 GB 降到 1.35 GB。

### 訓練資料：排除 false negatives
一段對話除了標註的商品，常常還有其他可接受的商品。如果把它們當成負例，會讓模型學著把正確答案往後推。負例是從 **train** split 上 RRF(BM25, zero-shot bge-base) 的前 100 名挖出來的。前 20 名再交給 LLM judge（Qwen2.5-1.5B-Instruct）判斷，被判為可接受的商品一律不當負例。這份挖好的資料同時用來訓練 bi-encoder 和 reranker。

### 第三階段：有根據的回覆生成（離線實驗）
`scripts/generate_q2.py` 在 8 段抽樣對話上比較四種 prompt：不給檢索結果、top-1、top-3、top-3 加 grounding 規則。這是分析用的實驗，不在檢索流程裡。主要發現：
- 沒有檢索時，8 個樣本中有 6 個推薦了不存在的商品。
- 給 3 個候選時，模型幾乎都選第 1 個，所以排序品質（MRR）最關鍵。

## 實驗結果

所有數字都在 public set 上。*Gold-only* 只把標註的商品算對，是分數的下限；*Judge* 則會把 LLM judge 認可的其他商品也算對。

**第一階段 zero-shot（gold-only）**

| 方法 | R@10 | R@50 | MRR@10 |
|---|---|---|---|
| BM25 | 0.785 | 0.891 | 0.609 |
| bge-base（dense） | 0.566 | 0.763 | 0.336 |
| Qwen3-Embedding-0.6B（dense） | 0.605 | 0.797 | 0.375 |
| BM25 + Qwen3-Embedding（RRF） | 0.776 | 0.922 | 0.538 |

**微調後的 bi-encoder，與 BM25 混合（gold-only）**

| Bi-encoder | Hybrid R@10 | Hybrid R@50 | Hybrid MRR@10 |
|---|---|---|---|
| bge-base | 0.915 | 0.977 | 0.757 |
| e5-base | 0.901 | 0.969 | 0.726 |
| **gte-modernbert-base** | **0.922** | **0.981** | 0.759 |
| bge-large | 0.918 | 0.977 | 0.766 |
| bge-base，只用 in-batch negatives（消融） | 0.880 | 0.967 | 0.701 |

**End-to-end（judge，VRAM 限制 8 GB）**

| 設定 | 重排深度 | R@10 | MRR@10 |
|---|---|---|---|
| 全部 zero-shot（BM25 + Qwen3-Embedding，Qwen3-Reranker） | — | 0.939 | 0.799 |
| 微調 bi-encoder + zero-shot Qwen3-Reranker | 30 | 0.966 | 0.822 |
| + 微調 bge-reranker-v2-m3 | 30 | 0.979 | 0.903 |
| + 微調 Qwen3-Reranker（listwise） | 30 | 0.977 | 0.909 |
| **+ 微調 Qwen3-Reranker（listwise）** | **50** | **0.980** | **0.911** |

## 專案結構

```
retrieve.py             CLI：對話 + 商品 -> 排序後的商品 ID（JSON）
evaluate_recall.py      CLI：gold-only Recall@k / MRR@k
ecom_search/
  pipeline.py           完整的檢索 + 重排流程
  data.py               對話與商品的 JSONL 讀取
scripts/
  common.py             共用工具：query 格式、BM25、encoder、reranker、指標
  mine_negatives.py     挖掘 hard negatives 並過濾 false negatives
  train_biencoder.py    微調 bi-encoder（InfoNCE）
  train_reranker.py     微調 reranker（listwise 或 BCE）
  export_models.py      以 bf16 匯出兩個模型到 models/
  exp1_retrieval.py     第一階段實驗（BM25 / dense / hybrid）
  exp2_rerank.py        reranker 與重排深度實驗
  exp2b_fusion.py       RRF 權重實驗
  sim3070.py            在 8 GB VRAM 限制下執行 retrieve.py
  run_all.py            完整模型比較與消融實驗 -> results/SUMMARY.md
  generate_q2.py        回覆生成實驗
train.sh                從頭訓練兩個發布的模型
download.sh             下載微調好的模型
docs/architecture.png
```

## 快速開始

### 1. 環境
```bash
conda create -n ecom-search python=3.12 -y && conda activate ecom-search
pip install -r requirements.txt
```

### 2. 資料
資料集不在這個 repo 裡。每個 split 放在 `data/<split>/`，包含兩個檔案：

```jsonc
// dialogues.jsonl，每行一筆
{"dialogue_id": "...", "conversation": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}], "target": "<parent_asin>"}
// products.jsonl，每行一筆
{"parent_asin": "...", "title": "...", "description": "..."}
```
`target` 只有訓練和評估時需要。

### 3. 下載模型並執行
```bash
bash download.sh        # 微調好的 bi-encoder + reranker（bf16，約 1.5 GB）-> models/
```
```bash
python retrieve.py --dialogues data/public/dialogues.jsonl \
    --products data/public/products.jsonl --output results/retrieval_results.json
```
```bash
python evaluate_recall.py --retrieval-results results/retrieval_results.json \
    --dialogues data/public/dialogues.jsonl
```

也可以在 Python 裡直接呼叫：
```python
from ecom_search import load_products, load_queries, retrieve_and_rerank

results = retrieve_and_rerank(load_queries("dialogues.jsonl"),
                              load_products("products.jsonl"), top_k=10)
```

每個設定都能用環境變數覆蓋，例如 `ESS_RERANK_DEPTH=30`、`ESS_BM25_WEIGHT=0`（只用 dense）、`ESS_RERANKER=none`（不重排）。完整清單在 [`ecom_search/pipeline.py`](ecom_search/pipeline.py) 開頭。

## 從頭訓練
```bash
bash train.sh           # 一張 RTX 5090 約 2 小時
```
完整的模型比較（4 個 bi-encoder、3 個 reranker 加消融實驗，約 5 小時）：
```bash
nohup python scripts/run_all.py > run_all.out 2>&1 &
```

> **關於 LLM judge。** 上面的 judge 分數，以及 judge 標記的負例，都來自 benchmark 自己的評估程式 `evaluate.py`，這個 repo 沒有附上。如果你有這個檔案，放在 repo 根目錄即可，`train.sh` 和 `run_all.py` 會自動使用。沒有的話，腳本改用 zero-shot Qwen3-Reranker 過濾 false negatives，並回報 gold-only 指標。實驗中兩種過濾方式對 bi-encoder 的結果幾乎相同（hybrid R@10 都是 0.915）。

## 背景
這個專案最初是 Applied Deep Learning（2026）課程作業，之後整理成可以獨立執行的專案。訓練只用 train split；public split 只用來評估和選模型。
