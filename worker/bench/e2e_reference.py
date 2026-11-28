"""The real worker against the reference implementation of Órë TTS, end to end.

The worker (Synth.run: fp16 on CUDA, padded batches, Triton and matmul kernels) renders N held-out
sentences per language, once as one batch and once one at a time; the reference path renders them
in fp32 with the experiment's own modules (brendanlong/kokoro, branch brendanlong/batch-first-decoder:
lstm_swap's students and seqfwd, batch_first's AdaLN predictor, vocos's VocosDecoder), loaded from the
same Órë TTS checkpoints (convert.py's pinned revision). Both get the same harmonic source noise
(a function of sample position), so differences are numerics, not randomness.

Reports per language: whether durations match, the log-spectrogram correlation with the reference,
the speech-level difference (dB) and, for the worker, batched against alone.

    python bench/e2e_reference.py MODELS_DIR KOKORO_EXPERIMENTS_DIR TEXT_JSONL OUT_JSON [N]

MODELS_DIR is convert.py's output; KOKORO_EXPERIMENTS_DIR that branch's experiments/; TEXT_JSONL lines
of {"lang", "ids"} (multilingual-val.jsonl from experiments/vocos/phonemize_text.py).
"""

import functools
import json
import os
import sys

import numpy as np
import torch

MODELS, EXP, TEXT, OUT = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 3
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [os.path.join(EXP, d) for d in ("vocos", "batch_first", "lstm_swap")]
dev = "cuda" if torch.cuda.is_available() else "cpu"


def noise(t, **kwargs):
    pos = torch.arange(t.shape[1], dtype=torch.float64, device=t.device)[None, :, None]
    dim = torch.arange(t.shape[2], dtype=torch.float64, device=t.device)[None, None, :]
    return (torch.frac(torch.sin(pos * 12.9898 + dim * 78.233) * 43758.5453) - 0.5).to(t.dtype).expand_as(t)


torch.randn_like = noise
_load = torch.load
torch.load = functools.partial(_load, map_location="cpu")

from kokoro_worker import convert  # noqa: E402
from kokoro_worker.model import Request, Synth, _import_kokoro  # noqa: E402

kmod = _import_kokoro()
import adaln  # noqa: E402
import model as vm  # noqa: E402
import seqfwd  # noqa: E402
import students as st  # noqa: E402

synth = Synth(MODELS, device=dev)
ore = convert.fetch_ore(None)
kokoro = convert.fetch(None)  # Kokoro at convert.py's pinned revision, as the worker's weights
with open(os.path.join(kokoro, "config.json"), encoding="utf-8") as f:
    ref = kmod.KModel(repo_id=convert.REPO_ID, config=json.load(f), model=os.path.join(kokoro, "kokoro-v1_0.pth")).eval()
st.install(ref, st.load_students(ref, ore["students"]))
ref = adaln.make_student(ref)
adaln.load_frame_side(ref, convert._fold_weight_norm(torch.load(ore["frame_side"], weights_only=True)["state"]))
ref = ref.to(dev).eval()
ck = torch.load(ore["decoder"], weights_only=True)
dec = vm.VocosDecoder(torch.nn.Identity(), **ck["config"]).to(dev).eval()
dec.load_state_dict({k: v for k, v in ck["state"].items() if not k.startswith("source.")}, strict=False)


def reference(ids, s):
    with torch.no_grad():
        t = torch.LongTensor([[0, *ids, 0]]).to(dev)
        d, _, pred_dur = seqfwd.text_half(ref, t, s)
        aln = seqfwd.alignment(pred_dur)
        f0, n = seqfwd.prosody(ref.predictor, d.transpose(-1, -2) @ aln, s[:, 128:])
        asr = seqfwd.text_encoder(ref.text_encoder, t) @ aln
        frames = asr.shape[-1]
        src = synth.model.decoder.harmonic_sources(f0, torch.tensor([frames], device=dev))[0]
        audio = dec(asr, f0, n, s[:, :128], source=src)[0, 0]
    return audio.float().cpu().numpy(), pred_dur.tolist()


def logspec(a):
    a = torch.tensor(a)
    return torch.stft(a, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs().add(1e-4).log().flatten()


def corr(a, b):
    return float(torch.corrcoef(torch.stack([logspec(a), logspec(b)]))[0, 1])


def level_db(a):
    fr = a[: len(a) // 1200 * 1200].reshape(-1, 1200)
    e = 10 * np.log10((fr**2).mean(1) + 1e-12)
    return float(10 * np.log10(np.mean(10 ** (e[e > e.max() - 30] / 10))))


def pcm(result):
    return np.frombuffer(result.pcm, dtype="<i2").astype(np.float32) / 32767


per_lang = {}
for line in open(TEXT):
    r = json.loads(line)
    if len(per_lang.setdefault(r["lang"], [])) < N and 20 <= len(r["ids"]) <= 200:
        per_lang[r["lang"]].append(r["ids"])
items = [(lang, ids) for lang in sorted(per_lang) for ids in per_lang[lang]]
reqs = []
for lang, ids in items:
    vi = next(i for i, v in enumerate(synth.voice_names) if v[0] == lang)
    reqs.append(Request(ids, synth.style(vi, len(ids)), 100))
batched = {r.index: r for rows in synth.run(reqs) for r in rows}
rows = {}
for i, ((lang, ids), req) in enumerate(zip(items, reqs)):
    alone = [r for rows_ in synth.run([req]) for r in rows_][0]
    want, want_dur = reference(ids, req.ref_s[None].to(dev))
    w, b = pcm(alone), pcm(batched[i])
    row = {"durations_equal": alone.durations == want_dur, "batched_durations_equal": batched[i].durations == alone.durations}
    if len(w) == len(want):
        row.update(corr=corr(w, want), level_db=level_db(w) - level_db(want))
    row["batched_vs_alone_corr"] = corr(b, w) if len(b) == len(w) else None
    rows.setdefault(lang, []).append(row)
summary = {}
for lang, rs in rows.items():
    summary[lang] = {k: (sum(r[k] for r in rs) / len(rs) if all(isinstance(r.get(k), float) for r in rs)
                         else [r.get(k) for r in rs]) for k in rs[0]}
    print(lang, json.dumps(summary[lang]), flush=True)
with open(OUT, "w") as f:
    json.dump({"device": dev, "half": synth.half, "summary": summary, "rows": rows}, f, indent=1)
