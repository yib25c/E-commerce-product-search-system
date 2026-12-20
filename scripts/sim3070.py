#!/usr/bin/env python3
"""Run retrieve.py under an 8 GB VRAM cap to mimic an RTX 3070.

    python scripts/sim3070.py --dialogues data/public/dialogues.jsonl \
        --products data/public/products.jsonl --output results/sim.json

Same arguments as retrieve.py. Any allocation above the cap raises CUDA OOM,
exactly like on an 8 GB card. Speed is NOT simulated: a 3070 is roughly
3-4x slower than an RTX 5090 for bf16 transformer inference, so keep the
printed wall time below ~12-15 min here to stay safely under 1 h there.
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

CAP_GB = float(os.environ.get("SIM_VRAM_GB", "7.6"))  # 8 GB card minus CUDA context

if torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, CAP_GB / total), 0)
    print(f"VRAM capped to {CAP_GB:.1f} GiB of {total:.1f} GiB")

import retrieve  # noqa: E402

t = time.perf_counter()
retrieve.main()
sec = time.perf_counter() - t
peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
print(f"\n[sim3070] wall {sec / 60:.1f} min here, peak VRAM {peak:.2f} GiB")
print(f"[sim3070] rough 3070 estimate: {3 * sec / 60:.0f}-{4 * sec / 60:.0f} min (limit 60)")
