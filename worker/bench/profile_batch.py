"""Where a batch's time goes, compiled as the worker runs: wall time per stage over corpus batches,
and the top CUDA kernels from torch.profiler.

    python bench/profile_batch.py MODELS [--batch 8] [--n 40]
"""

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from equiv_kernels import load  # noqa: E402
from kokoro_worker.model import Request, Synth  # noqa: E402
from kokoro_worker.server import warmup  # noqa: E402


def timed(fn, totals, name):
    def wrapper(*args, **kwargs):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*args, **kwargs)
        torch.cuda.synchronize()
        totals[name] = totals.get(name, 0.0) + time.perf_counter() - t
        return out

    return wrapper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--top", type=int, default=25, help="kernels to list")
    args = ap.parse_args()

    synth = Synth(args.models)
    t = time.monotonic()
    warmup(synth, args.batch)
    print(f"torch {torch.__version__}: warmup {time.monotonic() - t:.0f} s", flush=True)
    vocab = json.load(open(os.path.join(args.models, "config.json")))["vocab"]
    chunks = load(vocab)
    random.seed(0)
    voice = synth.voice_names.index("af_heart")
    batches = [[Request(ids, synth.style(voice, len(ids)), 100) for _, ids in random.sample(chunks, args.batch)]
               for _ in range(args.n)]
    totals = {}
    synth._durations = timed(synth._durations, totals, "text side")
    fns = synth._batched if args.batch > 1 else synth._single
    for k in list(fns):
        fns[k] = timed(fns[k], totals, k)

    def go():
        for reqs in batches:
            for _ in synth.run(reqs):
                pass

    go()
    totals.clear()
    torch.cuda.synchronize()
    t = time.perf_counter()
    go()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t
    print(f"{args.n} batches of {args.batch}: {wall:.2f} s; " +
          ", ".join(f"{k} {v:.2f} s" for k, v in totals.items()), flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        go()
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=args.top, max_name_column_width=70))


if __name__ == "__main__":
    main()
