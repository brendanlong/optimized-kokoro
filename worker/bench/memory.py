"""GPU memory of the worker as it runs (fp16, eager): the weights alone, then the peak for one chunk
of FRAMES frames and for ROWS chunks of FRAMES / ROWS frames each (a batch at the worker's frame
budget, which is the chunk cap in frames). Durations are forced to those counts.

    python bench/memory.py MODELS [FRAMES] [ROWS]     # 2,400 frames (60 s, the default cap), 8 rows
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kokoro_worker.model import Request, Synth  # noqa: E402

models = sys.argv[1]
frames = int(sys.argv[2]) if len(sys.argv) > 2 else 2400
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 8
MIB = 2**20
synth = Synth(models)
torch.cuda.synchronize()
params = sum(p.numel() for p in synth.model.parameters())
print(f"parameters {params / 1e6:.1f}M; allocated after loading {torch.cuda.memory_allocated() / MIB:.0f} MiB "
      f"(weights and voice packs)", flush=True)

durations = synth._durations
target = {}


def forced(ids, mask, s, speed, max_dur):
    pred, d, t_en = durations(ids, mask, s, speed, max_dur)
    lengths = (~mask).sum(1).tolist()
    for i, n in enumerate(lengths):
        each, extra = divmod(target["frames"], n)
        row = torch.full((n,), each, dtype=pred.dtype, device=pred.device)
        row[:extra] += 1
        pred[i, :n] = row
    return pred, d, t_en


synth._durations = forced
ids = sorted(synth.vocab_ids)
for n_rows, per in ((1, frames), (rows, frames // rows)):
    target["frames"] = per
    reqs = [Request([ids[(i * 7 + r) % len(ids)] for i in range(120)], synth.style(0, 120), 100) for r in range(n_rows)]
    for attempt in range(2):  # the first run also tunes the conv1d's tiles
        torch.cuda.reset_peak_memory_stats()
        results = [x for g in synth.run(reqs) for x in g]
        torch.cuda.synchronize()
    errors = [r.error for r in results if r.error]
    print(f"{n_rows} x {per} frames ({n_rows * per / 40:.0f} s of audio): peak allocated "
          f"{torch.cuda.max_memory_allocated() / MIB:.0f} MiB, reserved {torch.cuda.max_memory_reserved() / MIB:.0f} MiB"
          + (f", errors {errors}" if errors else ""), flush=True)
