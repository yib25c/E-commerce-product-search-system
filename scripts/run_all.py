#!/usr/bin/env python3
"""Run the whole experiment plan unattended, then write results/SUMMARY.md.

    nohup python scripts/run_all.py > run_all.out 2>&1 &
    tail -f run_all.out              # progress (one line per stage)
    tail -f logs/<stage>.log         # full output of the running stage

Stages (each one is skipped if its output already exists -> safe to re-run
after a crash / Ctrl-C, it continues where it stopped):

  1  mine      train hard negatives labelled by the LLM judge
  2  bienc     fine-tune every bi-encoder in BIENCODERS (+ ablations)
  3  cands     first-stage candidates of the best bi-encoder on public
  4  rerank    fine-tune every reranker in RERANKERS (+ ablations)
  5  final     full retrieve.py pipeline under an 8 GB VRAM cap for each
               combination, then evaluate.py (LLM judge) or evaluate_recall.py
  6  summary   results/SUMMARY.md + results/best_config.json

Options:  --only bienc rerank   run just these stages
          --dry-run             print the plan and exit
          --config my.json      override CONFIG variables (e.g. a shorter model list)
Edit the CONFIG block below to add/remove models.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.basename(os.path.dirname(os.path.abspath(__file__)))   # 'exp' or 'code'
os.chdir(ROOT)
PY = sys.executable
# The LLM judge (evaluate.py from the original benchmark kit) is not bundled.
# Without it, mining falls back to Qwen3-Reranker filtering and the final
# stage reports gold-only metrics from evaluate_recall.py.
JUDGE = os.path.exists("evaluate.py")
R_KEY, M_KEY = ("graded_recall@10", "graded_mrr@10") if JUDGE else ("recall@10", "mrr@10")

# =============================== CONFIG ===================================
JUDGE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"   # same as evaluate.py
EVAL_DEVICE = "cuda"
MINE_ENCODER = "bge-base"
MINE_JUDGE_DEPTH = 20
MINED = "results/mined_judge.jsonl"
MINED_TEACHER = "results/mined_train.jsonl"        # old teacher-filtered file (ablation)

BIENCODERS = [   # main sweep: the best one (hybrid R@50 on public) is used downstream
    dict(name="bge-base", model="bge-base", lr=2e-5, bs=64, epochs=3, n_neg=3),
    dict(name="e5-base", model="e5-base", lr=2e-5, bs=64, epochs=3, n_neg=3),
    dict(name="gte-modernbert", model="gte-modernbert", lr=2e-5, bs=64, epochs=3, n_neg=3),
    dict(name="bge-large", model="bge-large", lr=1e-5, bs=64, epochs=3, n_neg=3),
]
BIENC_ABLATIONS = [  # for the report only, never selected
    dict(name="bge-base_inbatch-only", model="bge-base", lr=2e-5, bs=64, epochs=3, n_neg=0),
    dict(name="bge-base_teacher-negs", model="bge-base", lr=2e-5, bs=64, epochs=3, n_neg=3,
         mined=MINED_TEACHER),
]
# out dir of Qwen rerankers must contain "qwen3-reranker" (ecom_search.pipeline detects the kind by name)
RERANKERS = [
    dict(name="qwen3-reranker-listwise", model="Qwen/Qwen3-Reranker-0.6B", loss="listwise",
         lr=1e-5, epochs=1),
    dict(name="rr-bge-base-listwise", model="BAAI/bge-reranker-base", loss="listwise",
         lr=2e-5, epochs=2),
    dict(name="rr-bge-v2-m3-listwise", model="BAAI/bge-reranker-v2-m3", loss="listwise",
         lr=1e-5, epochs=1),
]
RR_ABLATIONS = [
    dict(name="qwen3-reranker-bce", model="Qwen/Qwen3-Reranker-0.6B", loss="bce",
         lr=1e-5, epochs=1),
]
RR_EVAL_DEPTH = 30
FINAL_DEPTHS = [30]          # every reranker is tested end-to-end at these depths
BEST_EXTRA_DEPTH = 50        # the winner is additionally tested at this depth
ZERO_SHOT_RR = "Qwen/Qwen3-Reranker-0.6B"   # end-to-end baseline (no reranker fine-tune)
TIME_FACTOR = 4.0            # pessimistic 5090 -> 3070 slowdown
TIME_LIMIT_MIN = 55.0        # keep a margin under the 60-min rule
# ==========================================================================


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(stage, cmd, env=None):
    """Run a command, stream into logs/<stage>.log. Returns True on success."""
    os.makedirs("logs", exist_ok=True)
    log = f"logs/{stage}.log"
    say(f"START {stage}  (log: {log})")
    t = time.time()
    with open(log, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT,
                           env={**os.environ, **(env or {})})
    ok = p.returncode == 0
    say(f"{'DONE ' if ok else 'FAIL '} {stage}  ({(time.time() - t) / 60:.1f} min)"
        + ("" if ok else f"  -> see {log}"))
    return ok


def jload(path, default=None):
    try:
        return json.load(open(path))
    except Exception:
        return default


# ------------------------------- stages -----------------------------------

def stage_mine():
    if os.path.exists(MINED):
        return say(f"skip mine ({MINED} exists)")
    filt = (["--teacher", "none", "--judge-depth", str(MINE_JUDGE_DEPTH)] if JUDGE
            else ["--teacher", "qwen3-rr-0.6b", "--judge-depth", "0"])
    run("1_mine", [PY, f"{D}/mine_negatives.py", "--split", "data/train", "--encoder", MINE_ENCODER,
                   *filt, "--out", MINED],
        {"ESS_JUDGE_MODEL": JUDGE_MODEL})


def bienc_dir(cfg):
    return f"models/bienc-{cfg['name']}"


def stage_bienc():
    for cfg in BIENCODERS + BIENC_ABLATIONS:
        out, mined = bienc_dir(cfg), cfg.get("mined", MINED)
        if os.path.exists(f"{out}/train_log.json"):
            say(f"skip bienc {cfg['name']} (done)")
            continue
        if not os.path.exists(mined):
            say(f"skip bienc {cfg['name']} ({mined} missing)")
            continue
        run(f"2_bienc_{cfg['name']}",
            [PY, f"{D}/train_biencoder.py", "--model", cfg["model"], "--mined", mined,
             "--out", out, "--epochs", str(cfg["epochs"]), "--bs", str(cfg["bs"]),
             "--n-neg", str(cfg["n_neg"]), "--lr", str(cfg["lr"])])


def best_biencoder():
    best = None
    for cfg in BIENCODERS:
        log = jload(f"{bienc_dir(cfg)}/train_log.json")
        if not log:
            continue
        h = log["best"]["hybrid"]
        key = (h["R@50"], h["R@10"])
        if best is None or key > best[0]:
            best = (key, cfg)
    return best[1] if best else None


def cands_key(cfg):
    return f"hybrid(bienc-{cfg['name']}|full + 1.0*bm25)"


CANDS = "results/exp1_best/cands_public.npz"


def stage_cands():
    cfg = best_biencoder()
    if cfg is None:
        return say("cands: no trained bi-encoder yet")
    marker = "results/exp1_best/which.txt"
    if os.path.exists(CANDS) and open(marker).read().strip() == cfg["name"]:
        return say(f"skip cands (already for {cfg['name']})")
    if run("3_cands", [PY, f"{D}/exp1_retrieval.py", "--split", "data/public",
                       "--models", bienc_dir(cfg), "--qfmts", "full", "--out", "results/exp1_best"]):
        open(marker, "w").write(cfg["name"])


def stage_rerank():
    cfg = best_biencoder()
    if cfg is None or not os.path.exists(CANDS):
        return say("rerank: run stages bienc + cands first")
    for r in RERANKERS + RR_ABLATIONS:
        out = f"models/{r['name']}"
        if os.path.exists(f"{out}/train_log.json"):
            say(f"skip rerank {r['name']} (done)")
            continue
        run(f"4_rerank_{r['name']}",
            [PY, f"{D}/train_reranker.py", "--model", r["model"], "--mined", MINED, "--out", out,
             "--loss", r["loss"], "--lr", str(r["lr"]), "--epochs", str(r["epochs"]),
             "--eval-cands", CANDS, "--eval-system", cands_key(cfg),
             "--eval-depth", str(RR_EVAL_DEPTH), "--eval-every", "200"])


def reranker_path(r):
    out = f"models/{r['name']}"
    log = jload(f"{out}/train_log.json", {})
    return out if log.get("saved") else r["model"]


def final_one(tag, encoder, reranker, depth):
    os.makedirs("results/final", exist_ok=True)
    sub, ev = f"results/final/{tag}.json", f"results/final/eval_{tag}.json"
    info = jload(f"results/final/info_{tag}.json")
    if info and os.path.exists(ev):
        return say(f"skip final {tag} (done)")
    env = {"ESS_ENCODER": encoder, "ESS_RERANKER": reranker, "ESS_RERANK_DEPTH": str(depth)}
    ok = run(f"5_final_{tag}", [PY, f"{D}/sim3070.py", "--output", sub], env)
    log = open(f"logs/5_final_{tag}.log").read()
    m = re.search(r"wall ([\d.]+) min here, peak VRAM ([\d.]+) GiB", log)
    info = {"tag": tag, "encoder": encoder, "reranker": reranker, "depth": depth, "ok": ok,
            "wall_min": float(m.group(1)) if m else None,
            "peak_gib": float(m.group(2)) if m else None,
            "oom": "OutOfMemoryError" in log}
    json.dump(info, open(f"results/final/info_{tag}.json", "w"), indent=1)
    if ok:
        if JUDGE:   # benchmark LLM judge (evaluate.py), not bundled
            run(f"5_judge_{tag}", [PY, "evaluate.py", "--retrieval-results", sub, "--model",
                                   JUDGE_MODEL, "--device", EVAL_DEVICE, "--output", ev,
                                   "--batch-size", "8"])
        else:                               # gold-only fallback
            run(f"5_eval_{tag}", [PY, "evaluate_recall.py", "--retrieval-results", sub,
                                  "--output", ev])


def final_rows():
    rows = []
    for f in sorted(os.listdir("results/final")) if os.path.isdir("results/final") else []:
        if f.startswith("info_"):
            info = jload(f"results/final/{f}")
            ev = jload(f"results/final/eval_{info['tag']}.json", {})
            info.update(ev.get("metrics", {}))
            rows.append(info)
    return rows


def fits(row):
    return row.get("ok") and row.get("wall_min") is not None \
        and row["wall_min"] * TIME_FACTOR <= TIME_LIMIT_MIN


def stage_final():
    cfg = best_biencoder()
    if cfg is None:
        return say("final: no bi-encoder")
    enc = bienc_dir(cfg)
    for d in FINAL_DEPTHS:
        final_one(f"zs-qwen_d{d}", enc, ZERO_SHOT_RR, d)
        for r in RERANKERS:
            final_one(f"{r['name']}_d{d}", enc, reranker_path(r), d)
    ok_rows = [r for r in final_rows() if fits(r) and M_KEY in r]
    if ok_rows:
        top = max(ok_rows, key=lambda r: (r[M_KEY], r[R_KEY]))
        tag = re.sub(r"_d\d+$", "", top["tag"]) + f"_d{BEST_EXTRA_DEPTH}"
        final_one(tag, enc, top["reranker"], BEST_EXTRA_DEPTH)


def fmt(v, nd=3):
    return "—" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def stage_summary():
    L = ["# Experiment summary", "",
         f"_generated {time.strftime('%Y-%m-%d %H:%M')}; gold-only metrics on public unless "
         f"noted (lower bound of the judge score)_", ""]
    mined = []
    if os.path.exists("logs/1_mine.log"):
        mined = [l.strip() for l in open("logs/1_mine.log")
                 if l.startswith(("judge accepted", "wrote ", "candidate pool"))]
    if mined:
        L += ["## 1. Hard-negative mining (train)", ""] + [f"- {m}" for m in mined] + [""]

    L += ["## 2. Bi-encoder fine-tuning (first stage)", "",
          "| run | zero-shot hybrid R@50 | best epoch | dense R@10 | dense MRR | hybrid R@10 | "
          "hybrid R@50 | hybrid R@100 | hybrid MRR |", "|---|---|---|---|---|---|---|---|---|"]
    for cfg in BIENCODERS + BIENC_ABLATIONS:
        log = jload(f"{bienc_dir(cfg)}/train_log.json")
        if not log:
            continue
        b, z = log["best"], log["log"][0]
        mark = " (ablation)" if cfg in BIENC_ABLATIONS else ""
        L.append(f"| {cfg['name']}{mark} | {fmt(z['hybrid']['R@50'])} | {log['best_epoch']} | "
                 f"{fmt(b['dense']['R@10'])} | {fmt(b['dense']['MRR@10'])} | "
                 f"{fmt(b['hybrid']['R@10'])} | {fmt(b['hybrid']['R@50'])} | "
                 f"{fmt(b['hybrid']['R@100'])} | {fmt(b['hybrid']['MRR@10'])} |")
    bc = best_biencoder()
    L += ["", f"**Selected bi-encoder:** {bc['name'] if bc else '—'}", ""]

    L += [f"## 3. Reranker fine-tuning (rerank top-{RR_EVAL_DEPTH} of the selected first stage)",
          "", "| run | kind | loss | first stage MRR | zero-shot R@10 | zero-shot MRR | "
          "best R@10 | best MRR | best at |", "|---|---|---|---|---|---|---|---|---|"]
    for r in RERANKERS + RR_ABLATIONS:
        log = jload(f"models/{r['name']}/train_log.json")
        if not log:
            continue
        b = log["best"] or {"R@10": None, "MRR@10": None, "tag": "zero-shot (not saved)"}
        L.append(f"| {r['name']} | {log['kind']} | {r['loss']} | "
                 f"{fmt(log['first_stage']['MRR@10'])} | {fmt(log['zero_shot']['R@10'])} | "
                 f"{fmt(log['zero_shot']['MRR@10'])} | {fmt(b['R@10'])} | {fmt(b['MRR@10'])} | "
                 f"{b['tag']} |")

    rows = final_rows()
    L += ["", "## 4. End-to-end (retrieve.py under 8 GB cap, then LLM judge)", "",
          f"3070 estimate = 5090 wall x {TIME_FACTOR}; limit {TIME_LIMIT_MIN} min.", "",
          "| combo | depth | judge R@10 | judge MRR@10 | wall 5090 (min) | est. 3070 (min) | "
          "peak VRAM | status |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -(r.get(M_KEY) or 0)):
        est = r["wall_min"] * TIME_FACTOR if r.get("wall_min") else None
        status = ("OOM" if r.get("oom") else "FAIL" if not r.get("ok")
                  else "ok" if fits(r) else "TOO SLOW")
        L.append(f"| {r['tag']} | {r['depth']} | {fmt(r.get(R_KEY))} | "
                 f"{fmt(r.get(M_KEY))} | {fmt(r.get('wall_min'), 1)} | "
                 f"{fmt(est, 0)} | {fmt(r.get('peak_gib'), 2)} | {status} |")
    ok_rows = [r for r in rows if fits(r) and M_KEY in r]
    if ok_rows:
        top = max(ok_rows, key=lambda r: (r[M_KEY], r[R_KEY]))
        cfg = {"ESS_ENCODER": top["encoder"], "ESS_RERANKER": top["reranker"],
               "ESS_RERANK_DEPTH": top["depth"],
               "judge": {k: top[k] for k in (R_KEY, M_KEY)},
               "wall_min_5090": top["wall_min"]}
        json.dump(cfg, open("results/best_config.json", "w"), indent=1)
        L += ["", f"**Best submission config:** `{top['tag']}`  ->  results/best_config.json"]
    L += ["", "Baselines (judge): simple 0.860/0.650, strong 0.885/0.680, boss 0.950/0.800 "
          "(public R@10 / MRR@10)."]
    os.makedirs("results", exist_ok=True)
    open("results/SUMMARY.md", "w").write("\n".join(L) + "\n")
    say("wrote results/SUMMARY.md")


STAGES = {"mine": stage_mine, "bienc": stage_bienc, "cands": stage_cands,
          "rerank": stage_rerank, "final": stage_final, "summary": stage_summary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(STAGES))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", help="JSON file overriding any CONFIG variable by name")
    args = ap.parse_args()
    if args.config:
        for k, v in json.load(open(args.config)).items():
            if k not in globals():
                sys.exit(f"unknown config key {k}")
            globals()[k] = v
    todo = args.only or list(STAGES)
    if args.dry_run:
        print("stages:", todo)
        print("bi-encoders:", [c["name"] for c in BIENCODERS + BIENC_ABLATIONS])
        print("rerankers:", [r["name"] for r in RERANKERS + RR_ABLATIONS])
        return
    t = time.time()
    for name in todo:
        try:
            STAGES[name]()
        except Exception as e:                      # keep going, report at the end
            say(f"ERROR in stage {name}: {e!r}")
        stage_summary() if name != "summary" else None
    say(f"ALL DONE in {(time.time() - t) / 3600:.1f} h -> results/SUMMARY.md")


if __name__ == "__main__":
    main()
