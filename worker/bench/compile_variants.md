# Compile variants (job 20261129-014450-7bf9b7, 2026-11-29; bench/job_compile_variants.sh)

bench/job_compile_variants.sh on the RTX 3060 Ti in the gpuc box, --max-batch 8, Órë TTS v0.2. "base" is
PR #93's worker (Triton conv1d, unpadded); the others are this branch (cuDNN, lengths padded 20% apart),
"p10" with 10% steps. The card was busier than in earlier runs; compare within this job.

- Eager, 1 / 16 / 64 streams: base 265-267 / 425-428 / 428-430x; p10 269-274 / 406-412 / 411-412x
  (-4% under load; 20% steps measured -8% in the previous job). Cold startup p10 12.0 s, warm 10.8 s.
- Compiled: base-c 467-471 / 724-763 / 727-737x; new-c 479-506 / 693-704 / 700-703x (+4% at 1 stream,
  -4% under load). Startup cold 433 / 414 s, warm 138 / 145 s: padding didn't make compiling faster.
- Compiled with CUDA graphs (mode="reduce-overhead"): every batch failed in cudagraph_trees'
  checkpoint-pool code ("Expected curr_block->next == nullptr", "Any stale tensors which are being
  manually freed must be passed to set checkpoint"); not measured.
- Compile profile (this branch, cold, 381 s): 12 graphs, the six functions once for batches and once
  for batch 1. Batched: decoder 84 s (831 nodes), ALBERT 52 s (422), duration predictor 40 s (461),
  F0/N 27 s (437), text encoder 18 s (157), shared ConvSeq 17 s (114); batch 1 about half of each. Most
  of each is the backend (AOTAutograd + Inductor), not tracing. The text side is two thirds of the
  compile time and a few % of the compute.
- Per-worker GPU memory: nvidia-smi lists no processes inside gVisor, so not measured here.
