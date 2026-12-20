#!/usr/bin/env python3
"""Two-stage product retrieval: BM25 + bi-encoder -> RRF -> Qwen3 reranker."""

from __future__ import annotations

from typing import Any


DEFAULT_TOP_K = 10


def retrieve_and_rerank(
    queries: list[dict[str, Any]],
    passages: dict[str, str],
    *,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:
    """Return one final ranked PID list per query."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if len(passages) < top_k:
        raise ValueError(
            f"product collection has {len(passages)} items, fewer than top_k={top_k}"
        )

    # Final pipeline (public judge: Recall@10 0.980 / MRR@10 0.911):
    #   1. BM25 over "title title description"                (lexical recall)
    #   2. Fine-tuned bi-encoder gte-modernbert-base           (semantic recall)
    #   3. Reciprocal Rank Fusion of 1+2 -> top-50 candidates
    #   4. Fine-tuned Qwen3-Reranker-0.6B, score = logit(yes) - logit(no)
    #      -> final top_k
    # Models are downloaded by download.sh into ./models at the repository root.
    # Every knob can be overridden with an ESS_* environment variable (used
    # for the experiments); the defaults below are the released setting.
    import gc
    import os
    import re
    import time

    import numpy as np
    import torch

    _here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
    if not os.path.isdir(os.path.join(_here, "models")) and os.path.isdir("models"):
        _here = os.getcwd()                  # models/ downloaded into the working dir
    ENCODER = os.environ.get("ESS_ENCODER", os.path.join(_here, "models", "encoder"))
    ENC_QPREFIX = os.environ.get("ESS_ENC_QPREFIX", "")
    ENC_DPREFIX = os.environ.get("ESS_ENC_DPREFIX", "")
    _pfile = os.path.join(ENCODER, "hw2_prefixes.json")  # saved with fine-tuned models
    if os.path.exists(_pfile):
        import json

        _p = json.load(open(_pfile))
        ENC_QPREFIX, ENC_DPREFIX = _p["query"], _p["doc"]
    RERANKER = os.environ.get("ESS_RERANKER",                      # "none" = skip
                              os.path.join(_here, "models", "qwen3-reranker"))
    RR_INSTRUCT = os.environ.get(
        "ESS_RR_INSTRUCT",
        "Given a shopping conversation, judge whether the product performs the core "
        "function the customer needs and meets their firm constraints")
    QWEN_MAX_LEN = int(os.environ.get("ESS_QWEN_MAX_LEN", "512"))
    RETRIEVE_DEPTH = int(os.environ.get("ESS_RETRIEVE_DEPTH", "200"))
    RERANK_DEPTH = int(os.environ.get("ESS_RERANK_DEPTH", "50"))
    BM25_WEIGHT = float(os.environ.get("ESS_BM25_WEIGHT", "1.0"))  # 0 = dense only
    MAX_LEN = int(os.environ.get("ESS_MAX_LEN", "512"))
    ENC_BS = int(os.environ.get("ESS_ENC_BS", "64"))
    RR_BS = int(os.environ.get("ESS_RR_BS", "16"))

    t_start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    half = (torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float16 if device == "cuda" else torch.float32)

    def log(msg: str) -> None:
        print(f"[{time.perf_counter() - t_start:7.1f}s] {msg}", flush=True)

    pids = list(passages.keys())
    texts = [passages[p] for p in pids]
    qtexts = [q["query"] for q in queries]
    nq = len(queries)
    depth = min(RETRIEVE_DEPTH, len(pids))

    # ---------- 1. BM25 ----------
    from scipy import sparse  # noqa: F401  (ships with sentence-transformers)
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    tok_re = re.compile(r"[a-z0-9][a-z0-9]+")
    sufs = (("ies", "y"), ("sses", "ss"), ("ing", ""), ("edly", ""), ("ed", ""),
            ("es", ""), ("ly", ""), ("s", ""))

    def stem(w):
        for s, r in sufs:
            if w.endswith(s) and len(w) - len(s) >= 3:
                return w[: -len(s)] + r
        return w

    def analyzer(t):
        return [stem(w) for w in tok_re.findall(t.lower())
                if w not in ENGLISH_STOP_WORDS and w not in ("user", "assistant")]

    def topk_rows(scores, k):
        idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        sc = np.take_along_axis(scores, idx, 1)
        return np.take_along_axis(idx, np.argsort(-sc, axis=1), 1)

    bm_idx = None
    if BM25_WEIGHT > 0:
        k1, b = 1.2, 0.75
        vec = CountVectorizer(analyzer=analyzer, dtype=np.float32)
        tf = vec.fit_transform([f"{t.split(chr(10), 1)[0]} {t}" for t in texts]).tocsr()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log1p((len(pids) - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(1)).ravel()
        norm = k1 * (1 - b + b * dl / dl.mean())
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        tf.data = (tf.data * (k1 + 1) / (tf.data + norm[rows]) * idf[tf.indices]).astype(np.float32)
        W = tf.T.tocsr()
        qv = vec.transform(qtexts).tocsr()
        qv.data[:] = 1.0
        bm_idx = np.vstack([topk_rows((qv[s:s + 256] @ W).toarray(), depth)
                            for s in range(0, nq, 256)])
        del tf, W, qv
        log("BM25 done")

    # ---------- 2. Dense ----------
    from sentence_transformers import SentenceTransformer

    enc = SentenceTransformer(ENCODER, device=device, trust_remote_code=True,
                              model_kwargs={"dtype": half})
    enc.max_seq_length = MAX_LEN
    d_emb = enc.encode([ENC_DPREFIX + t for t in texts], batch_size=ENC_BS,
                       convert_to_tensor=True, normalize_embeddings=True,
                       show_progress_bar=True).half()
    log(f"encoded {len(texts)} products")
    q_emb = enc.encode([ENC_QPREFIX + t for t in qtexts], batch_size=ENC_BS,
                       convert_to_tensor=True, normalize_embeddings=True).half()
    dense_idx = np.vstack([torch.topk((q_emb[s:s + 256] @ d_emb.T).float(), depth, 1)
                           .indices.cpu().numpy() for s in range(0, nq, 256)])
    del enc, d_emb, q_emb
    gc.collect()
    torch.cuda.empty_cache() if device == "cuda" else None
    log("dense retrieval done")

    # ---------- 3. RRF fusion ----------
    def rrf(lists, weights, k, c=60):
        out = []
        for qi in range(nq):
            score = {}
            for w, L in zip(weights, lists):
                for r, d in enumerate(L[qi]):
                    score[int(d)] = score.get(int(d), 0.0) + w / (c + r + 1)
            out.append(sorted(score, key=score.get, reverse=True)[:k])
        return out

    if bm_idx is not None:
        cand = rrf([dense_idx, bm_idx], [1.0, BM25_WEIGHT], depth)
    else:
        cand = [list(map(int, r)) for r in dense_idx]

    # ---------- 4. Rerank ----------
    if RERANKER.lower() != "none":
        rd = min(RERANK_DEPTH, depth)
        pairs = [(qtexts[i], texts[d]) for i in range(nq) for d in cand[i][:rd]]
        scores = np.empty(len(pairs), dtype=np.float32)

        if "qwen3-reranker" in RERANKER.lower() or os.environ.get("ESS_RR_KIND") == "qwen":
            # Causal-LM reranker: score = P("yes") at the last position.
            from tqdm import tqdm
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(RERANKER, padding_side="left")
            rr = AutoModelForCausalLM.from_pretrained(RERANKER, dtype=half).to(device).eval()
            yes_id = tok.convert_tokens_to_ids("yes")
            no_id = tok.convert_tokens_to_ids("no")
            pre = tok.encode(
                "<|im_start|>system\nJudge whether the Document meets the requirements "
                "based on the Query and the Instruct provided. Note that the answer can "
                "only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n",
                add_special_tokens=False)
            suf = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             add_special_tokens=False)
            body_max = QWEN_MAX_LEN - len(pre) - len(suf)
            ids = [pre + tok.encode(f"<Instruct>: {RR_INSTRUCT}\n<Query>: {q}\n<Document>: {d}",
                                    add_special_tokens=False)[:body_max] + suf
                   for q, d in pairs]
            order = np.argsort([len(x) for x in ids])
            for s in tqdm(range(0, len(order), RR_BS), desc="rerank"):
                bi = order[s:s + RR_BS]
                enc_b = tok.pad({"input_ids": [ids[i] for i in bi]},
                                return_tensors="pt").to(device)
                with torch.inference_mode():
                    # last hidden state x (yes, no) rows of lm_head only:
                    # avoids materialising batch x seq x 151k logits (VRAM!)
                    h = rr.model(**enc_b).last_hidden_state[:, -1]
                    two = (h @ rr.lm_head.weight[[yes_id, no_id]].T).float()
                scores[bi] = (two[:, 0] - two[:, 1]).cpu().numpy()
        else:
            from sentence_transformers import CrossEncoder

            rr = CrossEncoder(RERANKER, max_length=MAX_LEN, device=device,
                              trust_remote_code=True, model_kwargs={"dtype": half})
            order = np.argsort([len(a) + len(b) for a, b in pairs])
            s = rr.predict([pairs[i] for i in order], batch_size=RR_BS,
                           show_progress_bar=True, convert_to_numpy=True)
            s = s[:, -1] if s.ndim == 2 else s
            scores[order] = s
        pos = 0
        for i in range(nq):
            n = len(cand[i][:rd])
            sc = scores[pos:pos + n]
            pos += n
            head = [cand[i][j] for j in np.argsort(-sc)]
            cand[i] = head + cand[i][rd:]
        del rr
        log(f"reranked top-{rd}")

    # ---------- output ----------
    results: list[dict[str, Any]] = []
    for i, q in enumerate(queries):
        seen, ranked = set(), []
        for d in cand[i]:
            if d not in seen:
                seen.add(d)
                ranked.append(pids[d])
            if len(ranked) == top_k:
                break
        j = 0
        while len(ranked) < top_k:          # safety net, practically unused
            if j not in seen:
                ranked.append(pids[j])
            j += 1
        results.append({"qid": q["qid"], "ranked_pids": ranked})
    log("done")

    return results
