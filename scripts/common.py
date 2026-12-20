"""Shared helpers for the training and experiment scripts.

Only depends on packages in requirements.txt
(numpy / scipy / scikit-learn come with sentence-transformers).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Callable

import numpy as np

def _dev() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_split(split_dir: str):
    """Return (queries, pids, texts, gold_idx).

    queries: list of {"qid", "query"} exactly as retrieve.py gives them
             (query = "user: ...\\nassistant: ..." string from ecom_search.data).
    gold_idx: np.array of the gold product index per query (for metrics only).
    """
    from ecom_search.data import load_eval_queries, load_products

    q = load_eval_queries(f"{split_dir}/dialogues.jsonl")
    passages = load_products(f"{split_dir}/products.jsonl")
    pids = list(passages.keys())
    texts = [passages[p] for p in pids]
    idx = {p: i for i, p in enumerate(pids)}
    gold = np.array([idx[x["gold_pid"]] for x in q])
    queries = [{"qid": x["qid"], "query": x["query"]} for x in q]
    return queries, pids, texts, gold


# --------------------------------------------------------------------------
# Query construction  (input = the "role: content" string from ecom_search.data)
# --------------------------------------------------------------------------

_TURN_RE = re.compile(r"^(user|assistant): ", re.M)


def parse_turns(query: str) -> list[tuple[str, str]]:
    parts = _TURN_RE.split(query)
    # parts = ["", role, content, role, content, ...]
    turns = []
    for i in range(1, len(parts) - 1, 2):
        turns.append((parts[i], parts[i + 1].strip()))
    return turns or [("user", query)]


def fmt_full(query: str) -> str:
    """Whole conversation with role tags (same as the judge sees)."""
    return query


def fmt_full_plain(query: str) -> str:
    return " ".join(c for _, c in parse_turns(query))


def fmt_user(query: str) -> str:
    return " ".join(c for r, c in parse_turns(query) if r == "user")


def fmt_reverse(query: str) -> str:
    """Latest turns first -> survives truncation, emphasises final need."""
    return "\n".join(f"{r}: {c}" for r, c in reversed(parse_turns(query)))


QUERY_FORMATS: dict[str, Callable[[str], str]] = {
    "full": fmt_full,
    "plain": fmt_full_plain,
    "user": fmt_user,
    "reverse": fmt_reverse,
}


# --------------------------------------------------------------------------
# Metrics (gold only -> lower bound of the judge score)
# --------------------------------------------------------------------------

def gold_ranks(ranked_idx: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """1-based rank of gold in each row, or a huge number if absent."""
    hit = ranked_idx == gold[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 10**9)


def metrics(ranked_idx: np.ndarray, gold: np.ndarray, ks=(10, 50, 100, 200)) -> dict:
    r = gold_ranks(ranked_idx, gold)
    out = {f"R@{k}": float(np.mean(r <= k)) for k in ks if k <= ranked_idx.shape[1]}
    out["MRR@10"] = float(np.mean(np.where(r <= 10, 1.0 / r, 0.0)))
    return out


def fmt_metrics(m: dict) -> str:
    return "  ".join(f"{k}={v:.3f}" for k, v in m.items())


# --------------------------------------------------------------------------
# BM25 (self-contained, sparse-matrix implementation)
# --------------------------------------------------------------------------

_TOK = re.compile(r"[a-z0-9][a-z0-9]+")
_SUFFIXES = (("ies", "y"), ("sses", "ss"), ("ing", ""), ("edly", ""), ("ed", ""),
             ("es", ""), ("ly", ""), ("s", ""))


def _light_stem(w: str) -> str:
    for suf, rep in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)] + rep
    return w


def _bm25_analyzer(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return [_light_stem(w) for w in _TOK.findall(text.lower())
            if w not in ENGLISH_STOP_WORDS and w not in ("user", "assistant")]


class BM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[str]):
        from sklearn.feature_extraction.text import CountVectorizer

        self.vec = CountVectorizer(analyzer=_bm25_analyzer, dtype=np.float32)
        tf = self.vec.fit_transform(docs).tocsr()          # (D, V)
        n_docs = tf.shape[0]
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        norm = self.k1 * (1 - self.b + self.b * dl / dl.mean())
        # saturate term frequencies row by row
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        data = tf.data * (self.k1 + 1) / (tf.data + norm[rows])
        data *= idf[tf.indices]
        tf.data = data.astype(np.float32)
        self.W = tf.T.tocsr()                               # (V, D)
        return self

    def search(self, queries: list[str], k: int = 200, chunk: int = 256):
        q = self.vec.transform(queries)
        q.data[:] = 1.0                                     # binary query terms
        q = q.tocsr()
        idx_all, sc_all = [], []
        for s in range(0, q.shape[0], chunk):
            scores = (q[s : s + chunk] @ self.W).toarray()  # (c, D)
            idx = np.argpartition(-scores, k, axis=1)[:, :k]
            sc = np.take_along_axis(scores, idx, 1)
            order = np.argsort(-sc, axis=1)
            idx_all.append(np.take_along_axis(idx, order, 1))
            sc_all.append(np.take_along_axis(sc, order, 1))
        return np.vstack(idx_all), np.vstack(sc_all)


def bm25_doc(text: str) -> str:
    """Repeat the title (first line) so it is weighted more."""
    title = text.split("\n", 1)[0]
    return f"{title} {title} {text}"


# --------------------------------------------------------------------------
# Dense bi-encoder
# --------------------------------------------------------------------------

def half_dtype():
    """bf16 on Ampere+ (RTX 30xx) – safer than fp16 for Qwen models."""
    import torch

    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


# name -> (hf id, query prefix/prompt, doc prefix)
QWEN_TASK = "Given a shopping conversation, retrieve the product that best satisfies the customer's needs"
DENSE_PRESETS = {
    "bge-base": ("BAAI/bge-base-en-v1.5",
                 "Represent this sentence for searching relevant passages: ", ""),
    "bge-large": ("BAAI/bge-large-en-v1.5",
                  "Represent this sentence for searching relevant passages: ", ""),
    "e5-base": ("intfloat/e5-base-v2", "query: ", "passage: "),
    "e5-large": ("intfloat/e5-large-v2", "query: ", "passage: "),
    "gte-modernbert": ("Alibaba-NLP/gte-modernbert-base", "", ""),
    "qwen3-emb-0.6b": ("Qwen/Qwen3-Embedding-0.6B",
                       f"Instruct: {QWEN_TASK}\nQuery:", ""),
}


def load_encoder(name_or_path: str, max_len: int = 512):
    """Load a preset by short name, or any local/HF path (fine-tuned model)."""
    import torch
    from sentence_transformers import SentenceTransformer

    hf, qp, dp = DENSE_PRESETS.get(name_or_path, (name_or_path, "", ""))
    pfile = os.path.join(hf, "hw2_prefixes.json")   # written by train_biencoder.py
    if os.path.exists(pfile):
        p = json.load(open(pfile))
        qp, dp = p["query"], p["doc"]
    kw = {"dtype": half_dtype()} if torch.cuda.is_available() else {}
    model = SentenceTransformer(hf, device=_dev() if torch.cuda.is_available() else "cpu",
                                model_kwargs=kw, trust_remote_code=True)
    model.max_seq_length = max_len
    return model, qp, dp


def encode(model, texts: list[str], prefix: str = "", batch_size: int = 128):
    """L2-normalised fp16 embeddings (torch tensor on the model device).

    Texts are length-sorted internally by sentence-transformers, so padding
    waste is small.
    """
    return model.encode(
        [prefix + t for t in texts],
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).half()


def dense_search(q_emb, d_emb, k: int = 200, chunk: int = 512):
    """Exact inner-product search on GPU (cosine since embeddings are normalised)."""
    import torch

    idx_all, sc_all = [], []
    for s in range(0, q_emb.shape[0], chunk):
        sc = q_emb[s : s + chunk] @ d_emb.T
        v, i = torch.topk(sc.float(), k, dim=1)
        idx_all.append(i.cpu().numpy())
        sc_all.append(v.cpu().numpy())
    return np.vstack(idx_all), np.vstack(sc_all)


# --------------------------------------------------------------------------
# Fusion
# --------------------------------------------------------------------------

def rrf(lists: list[np.ndarray], k: int = 200, c: int = 60, weights=None) -> np.ndarray:
    """Reciprocal Rank Fusion of several (nq, depth) index arrays."""
    weights = weights or [1.0] * len(lists)
    out = np.zeros((lists[0].shape[0], k), dtype=np.int64)
    for qi in range(lists[0].shape[0]):
        score: dict[int, float] = {}
        for w, L in zip(weights, lists):
            for r, d in enumerate(L[qi]):
                score[int(d)] = score.get(int(d), 0.0) + w / (c + r + 1)
        top = sorted(score, key=score.get, reverse=True)[:k]
        top += [-1] * (k - len(top))
        out[qi] = top
    return out


# --------------------------------------------------------------------------
# Rerankers
# --------------------------------------------------------------------------

RERANK_INSTRUCT = ("Given a shopping conversation, judge whether the product performs the "
                   "core function the customer needs and meets their firm constraints")


class CrossEncoderReranker:
    """Wraps sentence-transformers CrossEncoder (bge-reranker, ms-marco, fine-tuned)."""

    def __init__(self, name: str, max_len: int = 512, batch_size: int = 64):
        import torch
        from sentence_transformers import CrossEncoder

        kw = {"dtype": half_dtype()} if torch.cuda.is_available() else {}
        self.m = CrossEncoder(name, max_length=max_len, model_kwargs=kw,
                              trust_remote_code=True)
        self.bs = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        # sort by length to cut padding, then restore order
        order = np.argsort([len(q) + len(d) for q, d in pairs])
        s = self.m.predict([pairs[i] for i in order], batch_size=self.bs,
                           show_progress_bar=True, convert_to_numpy=True)
        s = s[:, -1] if s.ndim == 2 else s     # 2-logit heads: take 'relevant'
        out = np.empty(len(pairs), dtype=np.float32)
        out[order] = s
        return out


QWEN_RR_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements "
                  "based on the Query and the Instruct provided. Note that the answer can "
                  "only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
QWEN_RR_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class QwenFormatter:
    """Builds Qwen3-Reranker inputs; shared by inference and training."""

    def __init__(self, tok, max_len: int = 640, instruct: str = RERANK_INSTRUCT):
        self.tok, self.max_len, self.instruct = tok, max_len, instruct
        self.pre = tok.encode(QWEN_RR_PREFIX, add_special_tokens=False)
        self.suf = tok.encode(QWEN_RR_SUFFIX, add_special_tokens=False)
        self.yes = tok.convert_tokens_to_ids("yes")
        self.no = tok.convert_tokens_to_ids("no")

    def ids(self, q: str, d: str) -> list[int]:
        body = self.tok.encode(f"<Instruct>: {self.instruct}\n<Query>: {q}\n<Document>: {d}",
                               add_special_tokens=False)
        return self.pre + body[: self.max_len - len(self.pre) - len(self.suf)] + self.suf


def qwen_yes_minus_no(model, enc, yes: int, no: int):
    """logit(yes) - logit(no) at the last position (inputs are LEFT padded).

    Only the last hidden state goes through the two needed rows of lm_head,
    instead of materialising (batch x seq x 151k) logits -> far less VRAM.
    """
    h = model.model(**enc).last_hidden_state[:, -1]
    w = model.lm_head.weight[[yes, no]]
    two = (h @ w.T).float()
    return two[:, 0] - two[:, 1]


class QwenReranker:
    """Qwen3-Reranker (or a fine-tuned copy). score = P('yes')."""

    def __init__(self, name: str = "Qwen/Qwen3-Reranker-0.6B", max_len: int = 640,
                 batch_size: int = 16, instruct: str = RERANK_INSTRUCT):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=half_dtype()).to(_dev()).eval()
        self.fmt = QwenFormatter(self.tok, max_len, instruct)
        self.bs = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        from tqdm import tqdm

        torch = self.torch
        all_ids = [self.fmt.ids(q, d) for q, d in pairs]
        order = np.argsort([len(x) for x in all_ids])
        out = np.empty(len(pairs), dtype=np.float32)
        for s in tqdm(range(0, len(order), self.bs), desc="qwen-rerank"):
            bi = order[s : s + self.bs]
            enc = self.tok.pad({"input_ids": [all_ids[i] for i in bi]},
                               return_tensors="pt").to(_dev())
            with torch.inference_mode():
                diff = qwen_yes_minus_no(self.m, enc, self.fmt.yes, self.fmt.no)
            out[bi] = torch.sigmoid(diff).cpu().numpy()
        return out


RERANK_PRESETS = {
    "minilm": ("cross-encoder/ms-marco-MiniLM-L12-v2", "ce"),
    "bge-rr-base": ("BAAI/bge-reranker-base", "ce"),
    "bge-rr-v2-m3": ("BAAI/bge-reranker-v2-m3", "ce"),
    "qwen3-rr-0.6b": ("Qwen/Qwen3-Reranker-0.6B", "qwen"),
}


def load_reranker(name_or_path: str, **kw):
    default_kind = "qwen" if "qwen3-reranker" in name_or_path.lower() else "ce"
    hf, kind = RERANK_PRESETS.get(name_or_path, (name_or_path, default_kind))
    return QwenReranker(hf, **kw) if kind == "qwen" else CrossEncoderReranker(hf, **kw)


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.sec = time.perf_counter() - self.t
        print(f"[time] {self.label}: {self.sec:.1f}s", flush=True)


def save_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
