"""Renders every English corpus chunk with the worker's model (fp16, compiled), for comparing two
environments (bench/compare_audio.py), such as two torch versions.

    python bench/dump_audio.py MODELS OUT.npz [--seed 2] [--batch 1] [--n 0]

--batch B sends the chunks in consecutive batches of B, as the worker would batch them.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from check_equivalence import run  # noqa: E402
from equiv_kernels import load  # noqa: E402
from kokoro_worker.model import Request, Synth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--n", type=int, default=0)
    args = ap.parse_args()

    synth = Synth(args.models)
    vocab = json.load(open(os.path.join(args.models, "config.json")))["vocab"]
    chunks = load(vocab)[: args.n or None]
    voice = synth.voice_names.index("af_heart")
    results = []
    for i in range(0, len(chunks), args.batch):
        reqs = [Request(ids, synth.style(voice, len(ids)), 100) for _, ids in chunks[i : i + args.batch]]
        results += run(synth, reqs, args.seed)
    failed = [(r.index, r.error) for r in results if r.pcm is None]
    if failed:
        sys.exit(f"failed renders: {failed[:10]}")
    np.savez_compressed(
        args.out,
        texts=np.array([t for t, _ in chunks]),
        **{f"pcm{i}": np.frombuffer(r.pcm, dtype="<i2") for i, r in enumerate(results)},
        **{f"dur{i}": np.array(r.durations) for i, r in enumerate(results)},
    )
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}: {len(results)} chunks at batch {args.batch}, "
          f"seed {args.seed} -> {args.out}")


if __name__ == "__main__":
    main()
