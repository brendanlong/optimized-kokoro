#!/bin/bash
# gpuc job (bench/job_compare.yaml): this checkout ("new") against "old", in the gpuc box (a gVisor sandbox with the GPU). Old is
# another environment, another worker's code, or both:
#   OLD_ENV   uv project dir for old's environment (default bench/bin/old, e.g. main's pyproject.toml,
#             uv.lock and .python-version, for a torch upgrade); "." uses this checkout's
#   OLD_CODE  dir with old's kokoro_worker/ and bench/ (default this checkout), e.g. from
#             git archive origin/main kokoro_worker bench | tar -x -C bench/bin/main
#   OLD_VARS, NEW_VARS  environment variables for each side's Python, e.g. OLD_VARS="A=1" NEW_VARS="A=0";
#             /bin/sh reads them, so quote values with spaces. They override job_compare.yaml's env.
# Steps:
#   versions  torch, triton and CUDA in each environment
#   tests     pytest
#   correct   the Triton conv1d against F.conv1d (bench/kernels_correct.py)
#   audio     every English corpus chunk, fp16 compiled, at batch 1 and 8: new against old with the same
#             seed, next to old against old with another seed and old again with the same seed;
#             Whisper WER (bench/compare_audio.py)
#   batched   batched against alone, and the NaN scan (bench/check_equivalence.py)
#   recompile new kernel variants or recompiles after warmup, max batch 1 and 8
#   ab        cold startup of each worker, then throughput with both up and load alternating,
#             with a CPU-contention probe and the GPU's utilization for each run
#   profile   in-process time per stage and total GPU kernel time, batch 8, twice each, interleaved
#   memory    peak GPU memory of the longest chunks (bench/chunk_memory.py)
# STEPS="versions tests correct audio batched recompile ab profile memory" (default all).
set -uo pipefail
cd "$(dirname "$0")/.." || exit
mkdir -p results
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MODULE_LOADING=LAZY
MODELS=${GPUC_DATA_DIR:-$HOME/.cache}/kokoro-worker-models
if [ ! -f "$MODELS/voices.safetensors" ]; then
    uv run --no-sync python -m kokoro_worker.convert "$MODELS" || exit 1
fi
STEPS=${STEPS:-versions tests correct audio batched recompile ab profile memory}
OLD_ENV=$(cd "${OLD_ENV:-bench/bin/old}" && pwd) || exit 1
[ "$OLD_ENV" = "$PWD" ] || uv sync --frozen -q --project "$OLD_ENV" || exit 1
declare -A PY=([old]=$OLD_ENV/.venv/bin/python [new]=$PWD/.venv/bin/python)
declare -A VARS=([old]=${OLD_VARS:-} [new]=${NEW_VARS:-})
for v in old new; do  # a wrapper, so every step and the worker get the side's variables
    printf '#!/bin/sh\nexec env %s %q "$@"\n' "${VARS[$v]}" "${PY[$v]}" > "/tmp/python-$v"
    chmod +x "/tmp/python-$v"
    PY[$v]=/tmp/python-$v
done
OLD_CODE=$(cd "${OLD_CODE:-.}" && pwd) || exit 1
declare -A DIR=([old]=$OLD_CODE [new]=$PWD)
uname -r | tee results/uname.txt
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv | tee results/gpu.txt
echo "host load: $(cat /proc/loadavg)"
fresh_cache() {
    rm -rf /tmp/kc
    export TRITON_CACHE_DIR=/tmp/kc/triton TORCHINDUCTOR_CACHE_DIR=/tmp/kc/inductor
}
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; }

if [[ " $STEPS " == *" versions "* ]]; then
    for v in old new; do
        "${PY[$v]}" -c "import sys, torch, triton; print(sys.argv[1], 'torch', torch.__version__, 'triton', triton.__version__,
'CUDA', torch.version.cuda, 'cuDNN', torch.backends.cudnn.version(), torch.cuda.get_device_name())" "$v" | tee -a results/versions.txt
    done
fi

if [[ " $STEPS " == *" tests "* ]]; then
    TMPDIR=/tmp "${PY[new]}" -m pytest -q 2>&1 | tail -3 | tee results/tests.txt
fi

if [[ " $STEPS " == *" correct "* ]]; then
    for v in old new; do
        echo "== conv1d correctness, $v"
        fresh_cache
        "${PY[$v]}" "${DIR[$v]}/bench/kernels_correct.py" "$MODELS" 2>&1 | grep -E "^(BAD|worst|noncontig|[0-9]+ distinct)|Error" \
            | tee "results/correct-$v.txt"
    done
fi

if [[ " $STEPS " == *" audio "* ]]; then
    for b in 1 8; do
        # old-again: old's seed 2 rendered again from a fresh cache, so autotuning picks anew: what
        # differs between two runs of the same thing.
        for run in "old 2 old" "old 3 old" "old 2 old-again" "new 2 new"; do
            read -r v seed name <<< "$run"
            echo "== render $name, seed $seed, batch $b"
            fresh_cache
            "${PY[$v]}" "${DIR[$v]}/bench/dump_audio.py" "$MODELS" "/tmp/audio-$name-s$seed-b$b.npz" --seed "$seed" --batch "$b" 2>&1 \
                | grep -E "^torch|Error|Traceback"
        done
        echo "== compare, batch $b"
        "${PY[new]}" "${DIR[new]}/bench/compare_audio.py" "/tmp/audio-old-s2-b$b.npz" "/tmp/audio-old-s3-b$b.npz" \
            "/tmp/audio-old-again-s2-b$b.npz" "/tmp/audio-new-s2-b$b.npz" --whisper "$([ "$b" = 1 ] && echo 200 || echo 0)" 2>&1 \
            | grep -E "^(against|  |Whisper)|Error" | tee "results/audio-b$b.txt"
    done
fi

if [[ " $STEPS " == *" batched "* ]]; then
    for v in old new; do
        echo "== batched vs alone, NaN scan, $v"
        fresh_cache
        "${PY[$v]}" "${DIR[$v]}/bench/check_equivalence.py" "$MODELS" --device cuda --half --compile --n 16 --nan-lengths 300 2>&1 \
            | grep -E "^(B=|vs|non|NaN|nan)|Error" | tee "results/batched-$v.txt"
    done
fi

if [[ " $STEPS " == *" recompile "* ]]; then
    for v in old new; do
        for b in 1 8; do
            echo "== recompiles, $v, max batch $b"
            fresh_cache
            "${PY[$v]}" "${DIR[$v]}/bench/recompile.py" "$MODELS" "$b" 300 2>&1 \
                | grep -E "^(warmup|after|req|n=|final|peak|aligned|misaligned|errors)|Error" | tee "results/recompile-$v-$b.txt"
        done
    done
fi

start_worker() {  # version max_batch -> sets WORKER_PID; logs to results/ab-$1-b$2.worker.log
    local label=ab-$1-b$2
    rm -rf "/tmp/sock-$label" "/tmp/kc-$label"
    mkdir -p "/tmp/sock-$label"
    local before t0=$SECONDS
    before=$(gpu_used)
    (cd "${DIR[$1]}" && TRITON_CACHE_DIR=/tmp/kc-$label/triton TORCHINDUCTOR_CACHE_DIR=/tmp/kc-$label/inductor \
        exec "${PY[$1]}" -m kokoro_worker.server --socket "/tmp/sock-$label/worker.sock" --models "$MODELS" --max-batch "$2") \
        > "results/$label.worker.log" 2>&1 &
    WORKER_PID=$!
    until grep -q "listening on" "results/$label.worker.log"; do
        sleep 1
        kill -0 $WORKER_PID 2> /dev/null || { echo "$label died"; tail -5 "results/$label.worker.log"; return 1; }
    done
    echo "$label: cold start to listening $((SECONDS - t0)) s; GPU memory $(($(gpu_used) - before)) MiB" | tee -a results/startup.txt
}

if [[ " $STEPS " == *" ab "* ]]; then
    for b in 1 8; do
        echo "== A/B throughput, max batch $b"
        start_worker old "$b" || exit 1
        old_pid=$WORKER_PID
        start_worker new "$b" || { kill "$old_pid"; exit 1; }
        for round in $(seq "${AB_ROUNDS:-4}"); do
            for v in old new; do
                # The box's /proc/loadavg is gVisor's own, not the host's, so CPU contention is
                # measured: seconds for a fixed CPU loop, before the run (about 0.05 s when idle).
                spin=$("${PY[new]}" -c "import time; t = time.perf_counter(); sum(range(5_000_000)); print(f'{time.perf_counter() - t:.3f}')")
                nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms 500 > "/tmp/util-$v" &
                util_pid=$!
                "${PY[new]}" "${DIR[new]}/bench/load.py" "/tmp/sock-ab-$v-b$b/worker.sock" "$MODELS/config.json" --concurrency 1 16 64 \
                    --requests 400 --warmup "$([ "$round" = 1 ] && echo 200 || echo 0)" \
                    --json "results/ab-$v-b$b-$round.json" > "results/ab-$v-b$b-$round.log" 2>&1 \
                    || { echo "b$b $v $round: load failed"; tail -3 "results/ab-$v-b$b-$round.log"; kill "$util_pid"; continue; }
                kill "$util_pid"
                wait "$util_pid" 2> /dev/null
                "${PY[new]}" -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(*sys.argv[2:], ' '.join(f\"c{r['concurrency']}: {r['x_realtime']}x p50 {r['latency_ms']['p50']} ms\" for r in d['runs']))
" "results/ab-$v-b$b-$round.json" "b$b" "$v" "$round" "$(date +%T)" "cpu-probe ${spin}s" \
                    "GPU util mean $(awk '{s += $1} END {if (NR) printf "%.0f", s / NR; else printf "n/a"}' "/tmp/util-$v")%" | tee -a results/ab.txt
            done
        done
        kill "$old_pid" "$WORKER_PID"
        wait
    done
fi

if [[ " $STEPS " == *" profile "* ]]; then
    for run in "old 1" "new 1" "old 2" "new 2"; do
        read -r v i <<< "$run"
        echo "== in-process profile, $v, batch 8, pass $i"
        fresh_cache
        "${PY[$v]}" "${DIR[$v]}/bench/profile_batch.py" "$MODELS" --batch 8 > "results/profile-$v-$i.txt" 2>&1
        grep -E "^torch|batches of|Self CUDA time total|Error|Traceback" "results/profile-$v-$i.txt" | tee -a results/profile.txt
    done
fi

if [[ " $STEPS " == *" memory "* ]]; then
    for v in old new; do
        echo "== chunk memory, $v"
        fresh_cache
        "${PY[$v]}" "${DIR[$v]}/bench/chunk_memory.py" "$MODELS" 1 800 2400 4800 2>&1 | grep -E "^rows|Error" | tee "results/memory-$v.txt"
    done
fi
echo "host load: $(cat /proc/loadavg)"
echo "done"
