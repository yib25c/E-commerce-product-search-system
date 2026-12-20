#!/usr/bin/env python3
"""Report Q2: generate salesbot replies with Qwen2.5-1.5B-Instruct from retrieved specs.

    python scripts/generate_q2.py --retrieval results/retrieval_results.json \
        --eval results/evaluation.json --n 8 --out results/q2

Compares four prompts on the same samples:
  P0 no-retrieval  conversation only (reference: what the LLM does without RAG)
  P1 top-1         the single best retrieved product, "recommend it"
  P2 top-3         three retrieved products, pick the best one and justify it
  P3 grounded      three products + explicit rules: check the customer's
                   constraints one by one, never invent facts, say so if
                   nothing fits

Samples are chosen to cover different retrieval outcomes when --eval (the
evaluate.py output) is given: rank-1 = gold, rank-1 = judge-accepted
alternative, rank-1 wrong but hit lower, and complete miss.
Outputs <out>/q2_samples.md (for the report) and <out>/q2_samples.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

SYSTEM = ("You are a helpful salesbot for a beauty and personal-care store. "
          "Reply to the customer in a friendly, concise way (at most 120 words).")

PROMPTS = {
    "P0_no_retrieval": (
        "[CONVERSATION]\n{conv}\n\n"
        "Write the salesbot's next reply recommending a product."),
    "P1_top1": (
        "[CONVERSATION]\n{conv}\n\n[PRODUCT]\n{p1}\n\n"
        "Write the salesbot's next reply recommending this product."),
    "P2_top3": (
        "[CONVERSATION]\n{conv}\n\n[CANDIDATE PRODUCTS]\n{p3}\n\n"
        "Pick the ONE candidate that best fits the customer and write the salesbot's "
        "next reply recommending it, briefly explaining why it fits."),
    "P3_grounded": (
        "[CONVERSATION]\n{conv}\n\n[CANDIDATE PRODUCTS]\n{p3}\n\n"
        "Instructions:\n"
        "1. List to yourself the customer's firm requirements from the conversation.\n"
        "2. Choose the candidate that satisfies the most of them.\n"
        "3. Reply to the customer: name the product exactly as written, mention which "
        "requirements it meets, using ONLY facts stated in its description.\n"
        "4. If no candidate fits, say so honestly and ask one clarifying question.\n"
        "Output only the reply to the customer."),
}

STOP = set("the a an and or for with of to in on by is are this that your you it its".split())


def short(text: str, n: int = 700) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


def title_hit(reply: str, title: str) -> bool:
    """Does the reply clearly refer to this product? (>=60% of its key title words)"""
    words = [w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in STOP][:6]
    if not words:
        return False
    r = reply.lower()
    return sum(w in r for w in words) / len(words) >= 0.6


def pick_samples(ranked, gold, evalrec, n, seed):
    rng = random.Random(seed)
    qids = sorted(ranked)
    if not evalrec:
        return rng.sample(qids, min(n, len(qids))), {}
    buckets = {"rank1_gold": [], "rank1_alternative": [], "hit_below_rank1": [], "miss": []}
    for q in qids:
        c = evalrec[q]["candidates"]
        if c[0]["source"] == "gold":
            buckets["rank1_gold"].append(q)
        elif c[0]["gain"] > 0:
            buckets["rank1_alternative"].append(q)
        elif any(x["gain"] > 0 for x in c):
            buckets["hit_below_rank1"].append(q)
        else:
            buckets["miss"].append(q)
    quota = {"rank1_gold": max(2, n - 6), "rank1_alternative": 2, "hit_below_rank1": 2, "miss": 2}
    chosen, why = [], {}
    for b, k in quota.items():
        for q in rng.sample(buckets[b], min(k, len(buckets[b]))):
            chosen.append(q)
            why[q] = b
    print("bucket sizes:", {b: len(v) for b, v in buckets.items()})
    return chosen, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", default="results/retrieval_results.json")
    ap.add_argument("--eval", default="", help="evaluate.py output (optional, for sample choice)")
    ap.add_argument("--dialogues", default="data/public/dialogues.jsonl")
    ap.add_argument("--products", default="data/public/products.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/q2")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ecom_search.data import load_eval_queries, load_products

    queries = {q["qid"]: q for q in load_eval_queries(args.dialogues)}
    passages = load_products(args.products)
    ranked = {r["qid"]: r["ranked_pids"] for r in json.load(open(args.retrieval))["results"]}
    evalrec = ({r["qid"]: r for r in json.load(open(args.eval))["records"]}
               if args.eval else {})
    sample_qids, why = pick_samples(ranked, queries, evalrec, args.n, args.seed)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()

    rows = []
    for qid in sample_qids:
        q, pids = queries[qid], ranked[qid]
        p1 = short(passages[pids[0]])
        p3 = "\n\n".join(f"({i + 1}) {short(passages[p], 500)}" for i, p in enumerate(pids[:3]))
        row = {"qid": qid, "case": why.get(qid, "random"), "conversation": q["query"],
               "gold_title": passages[q["gold_pid"]].split("\n", 1)[0],
               "retrieved_titles": [passages[p].split("\n", 1)[0] for p in pids[:3]],
               "rank1_is_gold": pids[0] == q["gold_pid"], "replies": {}}
        if evalrec:
            row["top3_judge"] = [c["gain"] > 0 for c in evalrec[qid]["candidates"][:3]]
        prompts = []
        for name, tmpl in PROMPTS.items():
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": tmpl.format(conv=q["query"], p1=p1, p3=p3)}]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True).to(dev)
        with torch.inference_mode():
            out = model.generate(**enc, do_sample=False, max_new_tokens=args.max_new_tokens,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for name, text in zip(PROMPTS, texts):
            text = text.strip()
            row["replies"][name] = {
                "text": text,
                "words": len(text.split()),
                "names_rank1": title_hit(text, row["retrieved_titles"][0]),
                "names_any_top3": any(title_hit(text, t) for t in row["retrieved_titles"]),
            }
        rows.append(row)
        print(f"done {qid} ({row['case']})", flush=True)

    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/q2_samples.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    L = ["# Q2 generation samples", "",
         f"Model: {args.model}, greedy decoding, max {args.max_new_tokens} new tokens.", "",
         "## Prompt templates", ""]
    for name, tmpl in PROMPTS.items():
        L += [f"**{name}**", "```", tmpl, "```", ""]
    L += ["## Aggregate (automatic, rough)", "",
          "| prompt | avg words | names rank-1 product | names one of top-3 |", "|---|---|---|---|"]
    for name in PROMPTS:
        rs = [r["replies"][name] for r in rows]
        L.append(f"| {name} | {sum(x['words'] for x in rs) / len(rs):.0f} | "
                 f"{sum(x['names_rank1'] for x in rs)}/{len(rs)} | "
                 f"{sum(x['names_any_top3'] for x in rs)}/{len(rs)} |")
    L += ["", "## Samples", ""]
    for i, r in enumerate(rows, 1):
        L += [f"### Sample {i}: `{r['qid']}` — case: {r['case']}", "", "**Conversation**", "```",
              r["conversation"], "```",
              f"**Gold product:** {r['gold_title']}  ",
              "**Retrieved top-3:** " + "; ".join(
                  f"({j + 1}) {t}" + (f" [judge: {'ok' if r.get('top3_judge', [None] * 3)[j] else 'no'}]"
                                      if "top3_judge" in r else "")
                  for j, t in enumerate(r["retrieved_titles"])), ""]
        for name in PROMPTS:
            x = r["replies"][name]
            L += [f"**{name}** ({x['words']} words, names rank-1: {x['names_rank1']})", "",
                  "> " + x["text"].replace("\n", "\n> "), ""]
    open(f"{args.out}/q2_samples.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"wrote {args.out}/q2_samples.md")


if __name__ == "__main__":
    main()
