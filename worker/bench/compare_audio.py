"""Compares renders from bench/dump_audio.py against a baseline: durations, log-spectrogram
correlation, loudness and, with --whisper N, Whisper small.en word error rates on the first N chunks.

    python bench/compare_audio.py BASE.npz OTHER.npz [OTHER.npz ...] [--whisper 200]
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from check_equivalence import spec_corr  # noqa: E402
from equiv_kernels import wer, words  # noqa: E402


def load(path):
    z = np.load(path)
    n = len(z["texts"])
    pcm = [z[f"pcm{i}"].astype(np.float32) / 32767 for i in range(n)]
    return list(z["texts"]), pcm, [z[f"dur{i}"] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--whisper", type=int, default=0)
    args = ap.parse_args()

    texts, base, base_dur = load(args.base)
    others = {p: load(p) for p in args.others}
    rms = lambda x: float(np.sqrt(np.mean(x**2)))  # noqa: E731
    print(f"against {os.path.basename(args.base)}, {len(texts)} chunks")
    for path, (_, pcm, dur) in others.items():
        n_dur = sum(int((a != b).sum()) if len(a) == len(b) else len(a) for a, b in zip(base_dur, dur))
        corr = np.array([spec_corr(a, b) for a, b in zip(base, pcm)])
        loud = np.array([rms(b) / rms(a) for a, b in zip(base, pcm)])
        print(f"  {os.path.basename(path):24s} durations differing {n_dur} of {sum(len(d) for d in base_dur)}; "
              f"spectrogram corr mean {corr.mean():.4f} min {corr.min():.4f} p1 {np.percentile(corr, 1):.4f}; "
              f"RMS ratio {loud.mean():.3f} ({loud.min():.3f}..{loud.max():.3f})", flush=True)

    if args.whisper:
        from transformers import pipeline

        asr = pipeline("automatic-speech-recognition", model="openai/whisper-small.en", device=0,
                       dtype=torch.float16)

        def transcribe(pcm):
            out = []
            for x in pcm[: args.whisper]:
                at_16k = np.interp(np.arange(0, len(x), 1.5), np.arange(len(x)), x).astype(np.float32)
                out.append(asr({"raw": at_16k, "sampling_rate": 16000})["text"])
            return out

        refs = texts[: args.whisper]
        base_hyp = transcribe(base)
        e, n = map(sum, zip(*(wer(t, h) for t, h in zip(refs, base_hyp))))
        print(f"Whisper small.en, {len(refs)} chunks ({n} words): {os.path.basename(args.base)} WER {100 * e / n:.2f}%")
        for path, (_, pcm, _) in others.items():
            hyp = transcribe(pcm)
            e, n = map(sum, zip(*(wer(t, h) for t, h in zip(refs, hyp))))
            diff = sum(words(x) != words(h) for x, h in zip(base_hyp, hyp))
            print(f"  {os.path.basename(path):24s} WER {100 * e / n:.2f}% ({diff} of {len(refs)} transcripts differ "
                  f"from the baseline's)", flush=True)


if __name__ == "__main__":
    main()
