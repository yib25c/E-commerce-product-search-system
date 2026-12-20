"""Load dialogues and products from the JSONL data format.

dialogues.jsonl, one object per line:
    {"dialogue_id": str,
     "conversation": [{"role": "user" | "assistant", "content": str}, ...],
     "target": str}            # gold product id (parent_asin), for evaluation

products.jsonl, one object per line:
    {"parent_asin": str, "title": str, "description": str}
"""

from __future__ import annotations

import json
from typing import Iterator


def _read_jsonl(path: str) -> Iterator[tuple[int, dict]]:
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if line:
                yield n, json.loads(line)


def conversation_to_query(conversation: list[dict]) -> str:
    """Flatten the turns before the recommendation into "role: content" lines."""
    lines = []
    for turn in conversation or []:
        content = (turn.get("content") or "").strip()
        if content:
            lines.append(f"{turn.get('role')}: {content}")
    return "\n".join(lines)


def _load_queries(path: str, with_gold: bool) -> list[dict[str, str]]:
    out, seen = [], set()
    for n, row in _read_jsonl(path):
        qid = row.get("dialogue_id")
        if not isinstance(qid, str) or not qid:
            raise ValueError(f"{path}:{n}: missing dialogue_id")
        if qid in seen:
            raise ValueError(f"{path}:{n}: duplicate dialogue_id {qid}")
        seen.add(qid)
        query = conversation_to_query(row.get("conversation", []))
        if not query:
            raise ValueError(f"{path}:{n}: empty conversation")
        item = {"qid": qid, "query": query}
        if with_gold:
            target = row.get("target")
            if not isinstance(target, str) or not target:
                raise ValueError(f"{path}:{n}: missing target")
            item["gold_pid"] = target
        out.append(item)
    return out


def load_queries(dialogues_path: str) -> list[dict[str, str]]:
    """[{"qid", "query"}] without the gold product (what the retriever sees)."""
    return _load_queries(dialogues_path, with_gold=False)


def load_eval_queries(dialogues_path: str) -> list[dict[str, str]]:
    """[{"qid", "query", "gold_pid"}] for training and evaluation."""
    return _load_queries(dialogues_path, with_gold=True)


def load_products(products_path: str, field: str = "text") -> dict[str, str]:
    """{parent_asin: text}; text = title + "\\n" + description by default."""
    if field not in {"text", "title", "description"}:
        raise ValueError("field must be 'text', 'title' or 'description'")
    products: dict[str, str] = {}
    for n, row in _read_jsonl(products_path):
        pid = row.get("parent_asin")
        if not isinstance(pid, str) or not pid:
            raise ValueError(f"{products_path}:{n}: missing parent_asin")
        if pid in products:
            raise ValueError(f"{products_path}:{n}: duplicate parent_asin {pid}")
        title = (row.get("title") or "").strip()
        desc = (row.get("description") or "").strip()
        value = {"text": "\n".join(x for x in (title, desc) if x),
                 "title": title, "description": desc}[field]
        if not value:
            raise ValueError(f"{products_path}:{n}: product {pid!r} has no {field}")
        products[pid] = value
    return products
