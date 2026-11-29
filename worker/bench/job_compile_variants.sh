#!/bin/bash
# gpuc job: what padding to a few lengths (this branch) does for compiling, against BASE
# (bench/bin/base/worker: the Triton conv1d on unpadded batches). Workers, all --max-batch 8:
#   base, base-c   BASE eager and --compile
#   p10            this checkout with lengths 10% apart instead of 20% (padded_length's 1.2 -> 1.1), eager
#   new-c          this checkout, --compile
#   new-cg         this checkout, --compile with torch.compile's mode="reduce-overhead" (CUDA graphs,
#                  recorded per padded shape)
# Steps: profile (bench/compile_profile.py on this checkout, cold), startup (cold and warm caches,
# each in turn), ab-eager (base vs p10), ab-compiled (base-c vs new-c vs new-cg), each ROUNDS rounds of
# lookahead-shaped load at 1, 16 and 64 streams, then each worker's GPU memory (nvidia-smi).
# Untracked input: bench/bin/base/worker. Órë TTS's weights from the hub (convert.py's pin).
set -uo pipefail
cd "$(dirname "$0")/.." || exit
RUN=$(mktemp -d "$HOME/.cache/kw-cv-XXXX")
trap 'kill $(jobs -p) 2> /dev/null; rm -rf "$RUN"' EXIT
mkdir -p results
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_MODULE_LOADING=LAZY
PY=$PWD/.venv/bin/python
MODELS=$RUN/models
STEPS=${STEPS:-profile startup ab-eager ab-compiled}
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv | tee results/gpu.txt
"$PY" -m kokoro_worker.convert "$MODELS" || exit 1

variant() { # name: a copy of this checkout's worker code, changed by sed expression $2
    mkdir -p "$RUN/src/$1"
    cp -a kokoro_worker "$RUN/src/$1/"
    sed -i "$2" "$RUN/src/$1/kokoro_worker/model.py"
}
variant p10 's/b = math.ceil(b \* 1.2)/b = math.ceil(b * 1.1)/'
variant cg 's/torch.compile(_fresh(f, k), dynamic=True)/torch.compile(_fresh(f, k), dynamic=True, mode="reduce-overhead")/'
grep -q "1.1)" "$RUN/src/p10/kokoro_worker/model.py" && grep -q reduce-overhead "$RUN/src/cg/kokoro_worker/model.py" || {
    echo "variant edits didn't apply"
    exit 1
}
declare -A DIR=([base]=bench/bin/base/worker [base-c]=bench/bin/base/worker [p10]=$RUN/src/p10 [new-c]=$PWD [new-cg]=$RUN/src/cg)
declare -A FLAGS=([base]="" [base-c]="--compile" [p10]="" [new-c]="--compile" [new-cg]="--compile")
declare -A PID=()

start_worker() { # label log -> PID[label], START_S
    local label=$1 log=$2 t0=$EPOCHREALTIME dir
    dir=$(cd "${DIR[$label]}" && pwd)
    mkdir -p "$RUN/$label"
    (cd "$dir" && TRITON_CACHE_DIR=$RUN/$label/triton TORCHINDUCTOR_CACHE_DIR=$RUN/$label/inductor \
        exec "$PY" -m kokoro_worker.server --socket "$RUN/$label/worker.sock" --models "$MODELS" --max-batch 8 \
        ${FLAGS[$label]:+"${FLAGS[$label]}"}) > "$log" 2>&1 &
    PID[$label]=$!
    until grep -q "listening on" "$log"; do
        sleep 0.5
        kill -0 "${PID[$label]}" 2> /dev/null || { echo "$label died"; tail -5 "$log"; return 1; }
    done
    local us=$((${EPOCHREALTIME/./} - ${t0/./}))
    START_S=$((us / 1000000)).$(((us / 100000) % 10))
}
stop_worker() { kill "${PID[$1]}"; wait "${PID[$1]}" 2> /dev/null; }

if [[ " $STEPS " == *" profile "* ]]; then
    TRITON_CACHE_DIR=$RUN/profile/triton TORCHINDUCTOR_CACHE_DIR=$RUN/profile/inductor \
        "$PY" bench/compile_profile.py "$MODELS" 8 results/profile.json > results/profile.log 2>&1
    grep -E '^\[|^total' results/profile.log
fi

if [[ " $STEPS " == *" startup "* ]]; then
    for kind in cold warm; do
        for label in base-c p10 new-c new-cg; do
            [ "$kind" = warm ] || rm -rf "${RUN:?}/$label"
            start_worker "$label" "results/startup-$kind-$label.log" || exit 1
            stop_worker "$label"
            echo "startup $kind $label: $START_S s" | tee -a results/startup.txt
        done
    done
fi

ab() { # name label...
    local name=$1 label round out
    shift
    for label in "$@"; do start_worker "$label" "results/$name-$label.worker.log" || exit 1; done
    for round in $(seq "${ROUNDS:-3}"); do
        for label in "$@"; do
            out=results/$name-$label-$round.json
            "$PY" bench/lookahead_load.py "$RUN/$label/worker.sock" "$MODELS/config.json" --concurrency 1 16 64 \
                --warmup "$([ "$round" = 1 ] && echo 400 || echo 0)" --json "$out" > "${out%.json}.log" 2>&1
            "$PY" bench/summarize_load.py "$out" "$label" "$round" | tee -a "results/$name.txt"
        done
    done
    for label in "$@"; do
        echo "memory $label: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader \
            | awk -F', ' -v p="${PID[$label]}" '$1 == p {print $2}')" | tee -a results/memory.txt
    done
    for label in "$@"; do stop_worker "$label"; done
    grep -hiE "non-finite|out of memory|error|Traceback" results/$name-*.worker.log | sort | uniq -c | head
}
[[ " $STEPS " == *" ab-eager "* ]] && ab ab-eager base p10
[[ " $STEPS " == *" ab-compiled "* ]] && ab ab-compiled base-c new-c new-cg
echo done
