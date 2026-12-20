#!/usr/bin/env python3
"""Export the two fine-tuned models in bf16 and zip them for Google Drive.

    python scripts/export_models.py --encoder models/bienc-gte-modernbert \
        --reranker models/qwen3-reranker-listwise --out models

Produces (exactly the layout ecom_search/pipeline.py loads):
    models/encoder/           SentenceTransformer, bf16 (+ hw2_prefixes.json)
    models/qwen3-reranker/    causal LM + tokenizer, bf16
    models.zip                           -> upload this to Google Drive

Inference already loads both models in bf16, so the exported weights are
bit-identical to what was evaluated (fp32 -> bf16 cast happens either way).
"""

import argparse
import os
import shutil
import sys
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="models/bienc-gte-modernbert")
    ap.add_argument("--reranker", default="models/qwen3-reranker-listwise")
    ap.add_argument("--out", default="models")
    ap.add_argument("--zip", default="models.zip")
    args = ap.parse_args()

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    enc_out = os.path.join(args.out, "encoder")
    rr_out = os.path.join(args.out, "qwen3-reranker")
    for d in (enc_out, rr_out):              # only these two; --out may be ./models
        shutil.rmtree(d, ignore_errors=True)

    enc = SentenceTransformer(args.encoder, device="cpu", trust_remote_code=True)
    enc.to(torch.bfloat16)
    enc.save(enc_out)
    pf = os.path.join(args.encoder, "hw2_prefixes.json")
    if os.path.exists(pf):
        shutil.copy(pf, enc_out)
    else:
        sys.exit(f"missing {pf} - the query/doc prefixes must travel with the encoder")

    tok = AutoTokenizer.from_pretrained(args.reranker)
    rr = AutoModelForCausalLM.from_pretrained(args.reranker, dtype=torch.bfloat16)
    rr.save_pretrained(rr_out)
    tok.save_pretrained(rr_out)
    for junk in ("train_log.json",):
        p = os.path.join(rr_out, junk)
        if os.path.exists(p):
            os.remove(p)

    with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_STORED) as z:   # weights don't compress
        for top in (enc_out, rr_out):
            for root, _, files in os.walk(top):
                for f in files:
                    full = os.path.join(root, f)
                    z.write(full, os.path.relpath(full, args.out))
    size = os.path.getsize(args.zip) / 2**20
    print(f"wrote {args.zip} ({size:.0f} MiB, ~{size / 10 / 60:.1f} min at 10 MB/s)")
    print("exported:", enc_out, rr_out)


if __name__ == "__main__":
    main()
