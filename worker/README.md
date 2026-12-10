# GPU worker

Loads Kokoro-82M, listens on a Unix socket, speaks [the worker protocol](../docs/worker-protocol.md), and batches whatever is queued. It runs in gVisor (`runsc`, GPU through nvproxy) with no network and a read-only root. It never sees text, only phoneme ids, and re-validates every frame; any violation closes the connection.

```sh
uv sync
uv run python -m kokoro_worker.convert models/          # once: .pth/.pt -> safetensors (outside the sandbox)
podman build -t localhost/kokoro-worker -f Containerfile .
./run.sh serve /run/user/$UID/kokoro models/           # socket at /run/user/$UID/kokoro/worker.sock
uv run python -m kokoro_worker.client /run/user/$UID/kokoro/worker.sock \
    --config models/config.json --phonemes "həlˈO wˈɜɹld." --out hello.wav
uv run pytest                                             # protocol and connection tests, no GPU
./run.sh probe /tmp/probe models/                         # what the sandbox can reach (tools/sandbox_probe.py)
```

Startup compiles the model (torch.compile, Triton) into a tmpfs; the worker listens only once it's warm, so the front gets its Hello at once. In gVisor that takes 4-6 minutes at `--max-batch 1` and about 10 at `--max-batch 8`, including compiling and autotuning the Triton kernels. To restart faster, seed the caches: `./run.sh export-cache DIR models/ [same flags]` warms up, writes the caches to DIR and exits without ever listening; then `KOKORO_CACHE_SEED=DIR ./run.sh serve ...` mounts them read-only and copies them in (about 1 minute at batch 1). The cache holds pickles and shared objects the worker loads, which is why only a run that never accepts a connection may write it. A seed is only valid for the same image, GPU and driver.

## Sandbox

`run.sh` runs rootless podman with `/usr/bin/runsc`, and needs no root and no podman or docker config:
- one GPU (`KOKORO_GPU`, an index or UUID from `nvidia-smi -L`, default 0), through podman's CDI spec;
- no network, a read-only root, no capabilities, `no-new-privileges`; writable only the socket directory and a 2 GB tmpfs at `/tmp` (mounted `exec`, for Triton);
- runs as the calling user's uid (`--userns=keep-id --user $(id -u):$(id -g)`), so the socket belongs to that user whatever the uid. Checked with uid 2000 inside: the venv, models and socket all work;
- bounded RAM, CPU and host threads through a `systemd-run --user --scope` around podman (`KOKORO_MEMORY_MAX` default 12G, `KOKORO_CPU_QUOTA` 400%, `KOKORO_TASKS_MAX` 1024; in gVisor a batch-8 worker peaked at 5.2 GB of host RAM, and a batch-1 worker under the hostile front at 6.4 GB). runsc runs with `ignore-cgroups` (it can't manage cgroups rootless) and podman refuses runsc with `--cgroups=disabled`, so `--cgroups=split` keeps podman, conmon and the sandbox inside the scope. Checked: a 1 GB allocation under `MemoryMax=300M` kills the sandbox, and 4 busy processes do 4x less work at `CPUQuota=100%` than at 400%. `TasksMax` bounds host threads; gVisor runs guest threads on a few of those, so it doesn't cap guest thread count. GPU memory isn't covered by any of these. `KOKORO_NO_LIMITS=1` skips the scope.

`--max-chunk-seconds` (default 60) is the most audio one request may produce, at any speed, and the most frames in one packed decoder row. It is announced in Hello (protocol v4; under v3 it was scaled by 1/speed). It is the knob for the worker's GPU memory: set it per host (`KOKORO_MAX_CHUNK_SECONDS` in `deploy/settings.env`). A request whose predicted audio is longer gets `Failed` code 3 (too long) before the decoder runs, and the server maps that to an error for the whole request (HTTP 500 `processing_error`, "a chunk is outside the model worker's limits"). To keep that rare, the server splits a chunk whose audio could exceed the cap into overlapping pieces before sending it. It allows `4 × n + 120` frames at speed 1 for a request of n ids, so a request gets at most `(cap frames × speed − 120) / 4` ids, and at most 510 (`crates/server/src/stitch.rs`). The 120 is the boundary ids and edge pauses, which make short requests longer per id. `bench/frames_per_id.py` measured 146,762 cases at speeds 0.25 and 1, all under `3.8 × n + 116`:
- every corpus chunk, with its own style row;
- windows of 8 to 510 ids of the corpus, with their own style row and longer ones up to 510, as the server renders stitched pieces (the whole chunk's row);
- the reference fixtures' other-language chunks, in their languages' voices: mostly Chinese (12,096 points), some Japanese (280), a few Spanish, French, Hindi, Italian and Portuguese, and mixed-script English. The non-English coverage is thin outside Chinese.

At the default 60 s and speed 1 the limit is 510, so nothing is split that Kokoro-FastAPI wouldn't split; at 30 s it is 270 ids at speed 1, 120 at 0.5 and 45 at 0.25. Real 510-phoneme chunks reach about 44 s at speed 1 (`bench/max_duration.py`).

Peak memory reserved is about 200 MB plus 0.5 MB per frame (40 frames are one second of audio), and the CUDA context adds about 175 MB on the card. A packed row of several sentences peaked 1-6% above one request of the same total frames (the load runs below against this table). Measured peaks for one request with `bench/chunk_memory.py` on the 3060 Ti (fp16, compiled):

| frames (seconds of audio) | 200 (5) | 800 (20) | 1,200 (30) | 1,600 (40) | 2,400 (60) | 4,800 (120) | 9,600 (240) | 14,400 (360) |
|---|---|---|---|---|---|---|---|---|
| peak GPU memory reserved | 300 MB | 558 MB | 806 MB | 1.0 GB | 1.4 GB | 2.1 GB | 3.9 GB | out of memory |

(The 4,800- and 9,600-frame runs are older, from before packing; the 14,400-frame run had about 5 GB free next to the desktop and another worker.) Under v3 the default 60 s allowed 9,600 frames at speed 0.25. The default stays 60 s, which needs about 1.4 GB; 30 s keeps the worker near 1 GB on the card.

Measured on the 3060 Ti at `--max-batch 8`, in process, two rounds alternating (`bench/job_max_frames.sh`): real corpus chunks closed-loop at 16 and 64 streams (`bench/load.py`), then the longest requests the server sends for the cap at speeds 0.25, 0.5 and 1, 16 streams (`bench/cap_load.py`: windows of `max_render_ids` ids inside long corpus chunks, with the whole chunk's style row as the server sends stitched pieces, in af_nicole, the voice with the longest durations):

| `--max-chunk-seconds` | peak GPU reserved (torch) | corpus, 16 streams | corpus, 64 streams | decoder rows for 3,400 requests | longest requests: refused, longest audio |
|---|---|---|---|---|---|
| 30 | 816 MiB | 202-203x | 199-201x | 897-902 | none of 1,200; 28.1 s |
| 60 | 1,336 MiB | 218-220x | 215-219x | 468-469 | none of 1,200; 56.1 s |

The peak came from the corpus's packed rows both times; the longest requests run one per row. So 30 s keeps the worker at about 1 GB on the card with the CUDA context, for about 8% less throughput, from twice as many decoder rows.

## Files

- `kokoro_worker/protocol.py`: framing and validation, no torch.
- `kokoro_worker/scheduler.py`: the queue, most urgent first (priority, higher first; then waiting before prefetch; then arrival), with its slots and cancellation.
- `kokoro_worker/server.py`: the socket, a reader thread per connection, and the GPU loop.
- `kokoro_worker/model.py`: loads the weights and runs a batch. The modules are the kokoro fork's (`brendanlong/kokoro@66c8ed5`, imported without its G2P); the forward pass is ours.
- `kokoro_worker/masked.py`: the decoder's forward pass with padding masked out.
- `kokoro_worker/kernels.py`: the convolutions and STFT, without per-shape plans (see [Kernels](#kernels)).
- `kokoro_worker/convert.py`, `kokoro_worker/client.py`: one-time converter and a test client.
- `bench/`: equivalence checks, load generator, listening pairs, and the gpuc jobs that ran them; `e2e.sh` runs the Rust server against the sandboxed worker.
- `tools/`: `hostile.py`, a hostile front (malformed, extreme and stalled frames, slot misuse, 300 mutations), and `sandbox_probe.py`, both from the PR #11 review; `fuzz_front.py`, coverage-guided fuzzing of the frame decoder and slot table with atheris (`uv run --with atheris python tools/fuzz_front.py CORPUS -max_total_time=600`).


## Batching

`--max-batch` defaults to 1. On the RTX 3060 Ti (2026-11-10, outside gVisor, `bench/job_ab.sh`: closed-loop streams shaped like the server's lookahead, `bench/lookahead_load.py`), batch 8 gives more throughput under load, and the chunks a listener is waiting for take longer, since a batch isn't preempted:

| streams | throughput, batch 1 | throughput, batch 8 | waiting p50 / p95, batch 1 | waiting p50 / p95, batch 8 |
|---|---|---|---|---|
| 1 | 150x | 153-156x | 35 / 66 ms | 34 / 62-64 ms |
| 16 | 153x | 200-216x | 69 / 284 ms | 282-305 / 436-451 ms |
| 64 | 154x | 188-211x | 73 / 947 ms | 325-368 / 769-946 ms |

Use 8 when many listeners share the worker and throughput matters more than first audio.

When the GPU is free the worker takes up to `--max-batch` queued requests, most urgent first, and never waits for more. The text side (ALBERT, text encoder, duration predictor) runs on the whole batch with attention masks, zeroed padding and packed LSTMs, so durations match a batch of one (exactly in fp32; in fp16 about one sentence in 16 gets one duration a frame off). Then the decoder runs on the batch's sentences packed end to end into one row, with two frames of zeros between them (`masked.py`), in rows of at most the frame budget, most urgent first; each row's audio goes out as soon as it's done. A row that holds a chunk a listener is waiting for ends before the next prefetch chunk, so waiting chunks (from any number of streams) share rows with each other but not with the prefetches behind them, and come back without waiting for those to decode. At mixed priorities a row of more urgent prefetches may still take a less urgent waiting chunk after them, and the frame budget may still split waiting chunks across rows.

Measured on the 3060 Ti at `--max-batch 8`, main's worker and this one up at once with load alternating between them, three rounds (`bench/job_waiting_rows.sh`). The load is `bench/lookahead_load.py`, which does what the server does: closed-loop streams reading requests of 8 corpus chunks with a lookahead of 3, a chunk sent waiting when nothing of its request is ahead of the listener (13% of chunks, nearly all first chunks), prefetch otherwise. Time from sending a waiting chunk to its audio:

| streams | waiting p50, main | waiting p50, own rows | waiting p90, main | waiting p90, own rows | throughput, main | throughput, own rows |
|---|---|---|---|---|---|---|
| 16 | 342-348 ms | 286-317 ms | 456-484 ms | 391-475 ms | 212-220x | 193-214x |
| 64 | 377-396 ms | 307-330 ms | 506-521 ms | 465-504 ms | 213-220x | 203-215x |

Waiting chunks came back 9-19% sooner at the median. Decoder rows went from about 1.08 to 1.31 per batch. Throughput was within 2% in rounds 2 and 3; in round 1 it was 12% lower at 16 streams and 5% lower at 64, with prefetch slower too, so probably other load on the shared GPU, but a small cost from the extra rows can't be ruled out. With exactly one waiting and two prefetch chunks out per stream (`--model fixed`), every batch is all waiting chunks and both workers matched within 2%, an A/A check.

The GPU thread also copies each row's audio to the host, builds its Result frames and writes them before it starts the next row. Handing the frames and writes to a sender thread (2026-11-10, `bench/job_ab.sh`, three rounds against main at `--max-batch 8`) gave no more throughput (187-216x against 188-216x at 16 and 64 streams), and waiting chunks took longer: p50 353-411 ms against 282-305 at 16 streams, 406-420 against 325-368 at 64. So the worker writes from the GPU thread.

Packing replaces grouping by length, which split a batch of real sentences into 4-6 decoder runs on the H100. The convolutions run once over the row, and none reaches across a gap, which is zeroed again before each one. What isn't local is done per sentence: the instance norm statistics and the style, the harmonic source's phase (summed in float64, restarting at each sentence, and upsampled in the sentence's own positions). At a sentence's edges the STFTs see the gap's zeros instead of a row's reflect padding, which the generator spreads over a few hundred samples of mostly near-silence; the spectrograms were the same with and without per-sentence edge handling (0.99772 mean, 0.99455 worst, against 0.99772 and 0.99457). With the noise off, a packed sentence's spectrogram correlates 0.998 with the sentence alone (0.995 worst, fp32; `bench/check_packing.py`). Samples still differ: the generator magnifies rounding in the harmonic phase, the same rounding batch 1 has. In fp16 any batch differs from batch 1 a little more than seed noise (0.99 vs 0.996), as it did with grouping; that's fp16 numerics depending on batch size, and copies of one sentence show the same.

On the 3060 Ti, with main's worker and this one up at once and load alternating between them (`bench/job_packing_ab.sh`, `--max-batch 8`), packing gave 209-234x at 16 and 64 streams over three rounds against 189-213x for main (232-234x against 210-213x in the last two), and 377 vs 418 ms median latency at 16 streams. (That was before the segment sums moved to float64; with them, one more A/B gave 207-218x against 191-211x, on a GPU busier with other work.) In process, on the same batches, it is 7-10% faster at batches of 8-16, about the same or faster at 32, and 4% slower at 2. Building a row's masks and indexes costs about 4 ms per batch. Since torch 2.15 (#109), the per-sentence sums and their broadcast back to frames are matmuls with a one-hot sentence matrix: as gathers from a float64 prefix sum, Inductor recomputed them for every sample that read them. That gave 204-218x against 156-180x at 16 and 64 streams (`bench/job_compare.sh` against main, four rounds), with the same durations and Whisper transcripts and 0.998 spectrogram correlation at batch 8.

Batch 1 and batches above 1 compile into separate graphs, because a graph compiled for a dynamic batch also accepts batch 1 (no measured speed difference either way).

### Large batches (H100)

Measured on an H100 SXM 80 GB (RunPod, no gVisor) with `bench/job_scale.sh`; the in-process numbers are `bench/batch_scale.py`, seconds of audio per wall second:

| Batch | 1 | 8 | 32 | 64 | 128 | 512 |
|---|---|---|---|---|---|---|
| B copies of a 100-phoneme chunk | 206x | 1,010x | 1,667x | 1,878x | 1,891x | 1,884x |
| B corpus chunks, grouped by length (frame budget 75,000) | 205x | 603x | 937x | 1,120x | 1,257x | 1,342x |
| The worker over its socket, `--max-batch` B, 64-128 streams | | 450x | 730-770x | 970x | | |

- **The model's ceiling is about 1,850-1,900x** (measured before packing, when equal-length batches skipped the masks), at least 6x the 3060 Ti's (300x at B=16, the largest tried there). It's reached by batch 64 for 100- and 250-phoneme chunks, and by 128 for 30-phoneme ones (1,834x). 512 copies of a 100-phoneme chunk peak at 43 GiB allocated.
- **Below the ceiling, the GPU waits on the host.** In profiles of corpus batches, GPU busy time was 20% of wall time at batch 1, 50% at 8, 72% at 64 and 90% at 256. Those runs had CPU tracing on, which slows the host, so the shares are low by an unknown amount; the script now measures against unprofiled time. The text side takes 8-28 ms per batch for equal lengths, about the same at any batch size up to 128. For corpus batches it grows: 13 ms at 1, 35 ms at 64, 176 ms at 512.
- **Mixed lengths cost the most in practice**, with the length groups that packing has since replaced (see above; packing is not yet measured on the H100). At 25% padding, a batch of corpus chunks splits into 4-6 decoder groups, which run one after another. That holds batch 64 to 60% of the equal-length rate. (The masked and unmasked runs here used different chunks, so this job doesn't measure what the masks cost; `batch_scale.py` now reuses the chunks.)
- **The worker over its socket gets less again**, 970x at `--max-batch 64`. Not measured, but plausible causes:
  - Closed-loop streams fill batches only partly.
  - The worker's 9,600-frame group budget (2,400 since protocol v4, the chunk cap at any speed) is smaller than the 75,000 used in process.
  - The next batch's text side waits for this batch's decoder.
- **The Triton conv1d (`_conv1d_kernel`) is about half of GPU time at large batches**: 48% at batch 64, 52% at 256.
  - Against cuDNN at batch 64 (`bench/conv_peak.py`, one call of each decoder layer shape), it's 19% slower in total, 25.8 vs 21.7 ms. On the two 1024-channel layers it's 3x slower (111 vs 330-350 TFLOP/s). On the 128-channel k3 and k7 layers at 48,000 steps it's faster, but slower on k11.
  - Even matching cuDNN everywhere would save at most about 8% at saturation.
  - At 1,878x the model does about 100 TFLOP/s: 1,878 × 27.6 GMAC (the per-layer count of multiply-adds per second of audio) × 2 FLOP per multiply-add. That is about a tenth of the card's dense fp16 peak.
- **One call is limited to 2^31 elements**, by the kernel's int32 offsets. That's about 75,000 frames in one group: 128 copies of a 250-phoneme chunk (74,880 frames) ran, 256 failed. The worker's own frame budget is the chunk cap in frames, 2,400 by default.

## Kernels

cuDNN builds an execution plan the first time it sees each convolution shape (about 90 convolutions per request, ~200 µs each to plan), and cuFFT a plan per STFT size. Since a request's frame count depends on its predicted durations, most requests were the first of their size: 71 ms median to the result over the socket against 33 ms for the same request repeated. On a busy host, plan building, which is CPU work, made it worse. `kernels.py` replaces them:

- Conv1d is a Triton implicit-GEMM kernel, compiled once per layer configuration with the length as a runtime argument. The tile is autotuned per layer, not per length, during warmup, and the timings go to the Triton cache. Lengths, the strides that scale with them and the input's alignment are passed unspecialized, because Triton otherwise compiles a variant per integer divisible by 16 or pointer alignment, a 2 s stall. After warmup, 300 random requests (batch 1 and 8, any length and speed) built no new variants (`bench/recompile.py`).
- ConvTranspose1d is one cuBLAS matmul plus overlap-add.
- The STFT and iSTFT are matmuls with a DFT matrix.

The image sets `TRITON_DEFAULT_FP_FUSION=0`, which silences Triton 3.9's warning that its default changes in 3.10. It only applies to kernels that don't say whether to fuse multiplies and adds into FMAs. Here that is just the conv1d, whose arithmetic is a `tl.dot`, so it compiles to the same thing (`kernels_correct.py` gives identical errors). Inductor asks for fusion explicitly in every kernel it generates, so in 3.9 those still fuse. From 3.10, fusion is off everywhere unless `TRITON_ALLOW_FP_FUSION=1`.

Measured that ahead of time on triton 3.9 with `TRITON_FORCE_DISABLE_FP_FUSION=1` against fusion on (2026-12-10, `bench/job_compare.sh` with `OLD_VARS`/`NEW_VARS`, torch 2.15):
- Speed: no cost. 234-236x against 231-233x at `--max-batch 8`, the same at batch 1, and the same GPU time.
- Audio over the 650-chunk corpus: 45 (batch 1) and 51 (batch 8) of 57,731 durations a frame different, against 23 and 0 for the same run repeated. Spectrogram correlation 0.988 at batch 8. Whisper WER unchanged at 2.13%.
- Batched against alone matched better: 16 of 16 durations, correlation 0.993, against 15 of 16 and 0.986.

So 3.10's default needs no opt-in.

Layer by layer, the Triton conv1d matches cuDNN's repeat time (4.1 ms summed over 12 decoder layers) and costs the same on a fresh length (cuDNN: 31 ms). Nothing in the model builds per-shape plans now: the profile shows no cuDNN convolution or FFT calls, and cuBLAS and the cuDNN LSTMs showed no first-time cost. Torch's own Triton convolution templates couldn't do this in torch 2.8 (not rechecked since): they have no conv1d, no dilation and no transposed convolutions. Doing the convolutions as cuBLAS GEMMs (im2col or shift-and-add) was 2-2.6x slower.

Measured in gVisor (`bench/job_kernels.sh`), against main's worker in the same job:
- Latency, 200 fresh real chunks each sent twice at batch 1: the first send went from 71 to 30 ms median, the repeat from 33 to 30 ms. Through the HTTP server, time to first byte went from 47 to 29 ms on first sends and from 34 to 29 ms on repeats.
- Throughput at batch 1, with both workers up and load alternating between them over 3 rounds: 159-169x against 122-134x at 1 stream, and 156-161x against 122-129x at 16.
- Audio over 650 sentences: durations identical. Spectrogram correlation with cuDNN is 0.993 mean, 0.985 min, against a seed-to-seed floor of 0.996 and 0.993. Whisper small.en on 200 sentences: 2.10% WER against 2.13%. Batched vs alone is as before (0.99, one sentence in 16 with a duration a frame off).
- Memory: GPU reserved 590-594 MiB at batch 1 (cuDNN 468-552), about 765 MiB on the card with the CUDA context; RSS 6.2 GB (6.5-6.8 GB). Warmup peak is the same as steady state.
- Startup: compiling and autotuning the Triton kernels adds to warmup. Cold, at batch 1, it takes 4-6 minutes against 3; at batch 8, 10 against 7. From a seeded cache it takes 63 s against 51 s, with the seed at 154 MB against 57 MB. The autotune timings are cached in the seed too.

`bench/reference.py` swaps cuDNN and cuFFT back in, for comparisons only. `bench/kernels_correct.py` checks the conv1d against `F.conv1d` for every layer and tile configuration at edge lengths, with guard bands; `tests/test_kernels.py` checks the transposed convolution and STFT on CPU.

