#!/bin/bash
# Qwen4-35B-A3B decode checks on the Orion O6N (see QWEN4_35B_A3B_OPTIMIZATION_LOG.md §0.1).
# Stages (default: all):
#   sys     read-only board snapshot (qwen4_sys_check.sh)
#   stats   standalone probe with FTT_BARRIER_STATS=1: grid/cta/group wait counts and time
#           (team_barrier between events is a pure spin and is not counted)
#   spin    standalone probe A/B of FTT_CPU_PARK_SPIN_US (0 = default, park on futex at once)
#           and FTT_CPU_GATE_WAKE; ABAB order, ROUNDS rounds; only waits change, not numerics
#   n8      in-process: pp512 (PLE_WILLNEED=1) then tg128 (PLE_WILLNEED=0), ROUNDS rounds,
#           with qwen4_pagecache_watch.py sampling GGUF/PLE/rdata residency + major faults
# Usage: qwen4_decode_checks.sh [STAGE...]   Results under $OUT (default ~/qwen4-checks/<time>).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROUNDS=${ROUNDS:-2}
CORES=0,1,6-11
PY=$HOME/venv-fm/bin/python
K=${K:-$HOME/qwen4-work/ggml4k9}
ART=$K/decode/artifact
GGUF=$HOME/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf
RDATA=${RDATA:-$ART/assets/rdata.bin}
B=$HOME/clean/llama.cpp-qwen4/build-kai/bin
TG=/tmp/qwen4_tg2.py
OUT=${OUT:-$HOME/qwen4-checks/$(date +%m%d-%H%M)}
mkdir -p "$OUT"; R=$OUT/result.txt
log() { echo "$(date +%T) $*" | tee -a "$R"; }

export PYTHONPATH=$HOME/fmport/src:$HOME/flagmega-arm-q4/pydeps:$HOME/llama.cpp-src/gguf-py
export FTT_MOE_SCHEDULE=slot FLAGOS_CPU_AARCH64_POOL=file

probe() {  # $1 = tag, rest = env assignments
  local tag=$1; shift
  env "$@" taskset -c $CORES "$PY" "$TG" "$ART" > "$OUT/probe_$tag.log" 2>&1
  log "probe $tag [$*]: $(grep -E '^TG' "$OUT/probe_$tag.log" | tail -1)"
}

sys_stage() {
  log "== sys -> $OUT/sys.txt"
  bash "$HERE/qwen4_sys_check.sh" "$RDATA" "$GGUF" > "$OUT/sys.txt" 2>&1
  grep -A8 '^== devfreq' "$OUT/sys.txt" | tee -a "$R"
}

stats_stage() {
  log "== stats (FTT_BARRIER_STATS=1)"
  probe stats FTT_BARRIER_STATS=1
  grep '\[ftt-stats\]' "$OUT/probe_stats.log" | tee -a "$R"
}

spin_stage() {
  log "== spin A/B, $ROUNDS rounds"
  for r in $(seq 1 "$ROUNDS"); do
    probe "r${r}_spin0"   FTT_CPU_PARK_SPIN_US=0
    probe "r${r}_spin20"  FTT_CPU_PARK_SPIN_US=20
    probe "r${r}_spin100" FTT_CPU_PARK_SPIN_US=100
    probe "r${r}_gate"    FTT_CPU_PARK_SPIN_US=0 FTT_CPU_GATE_WAKE=1
  done
}

bench() {  # $1 = tag, $2 = WILLNEED, rest = llama-bench test args
  local tag=$1 willneed=$2; shift 2
  "$PY" "$HERE/qwen4_pagecache_watch.py" --gguf "$GGUF" --file rdata="$RDATA" \
      --wait-comm llama-bench --interval 2 > "$OUT/watch_$tag.txt" 2>&1 &
  local watcher=$!
  env GGML_BACKEND_PATH=$HOME/clean/ggml-flagos-fm/build/bin/libggml-flagos.so \
      FLAGMEGA_RT_LIBRARY=$K/libflagmega_rt.so \
      FLAGOS_CPU_AARCH64_FM_MANIFEST=$K/ggml-cpu.manifest \
      FLAGOS_CPU_AARCH64_SHARE_MAP=$K/share.map \
      FTT_PREFILL_RELAXED=1 OMP_WAIT_POLICY=passive \
      FLAGOS_CPU_AARCH64_PLE_WILLNEED=$willneed \
    taskset -c $CORES "$B/llama-bench" -m "$GGUF" -ngl 99 -ot ".*=FlagOS:CPU-AArch64:0" \
      -fa on -ctk bf16 -ctv bf16 -t 8 -r 3 -o md "$@" > "$OUT/bench_$tag.log" 2>&1
  wait $watcher
  if grep -q "FM_MANIFEST is set but unusable" "$OUT/bench_$tag.log"; then
    log "bench $tag: provider fell back to llama.cpp kernels (P1), result invalid"
  fi
  log "bench $tag (WILLNEED=$willneed): $(grep -E '^\|.*(pp|tg)[0-9]+' "$OUT/bench_$tag.log" | awk -F'|' '{print $(NF-2), $(NF-1)}' | paste -sd' ')"
  # columns: t ple gguf_head gguf_tail rdata MemAvail Cached d_majflt d_steal d_scan d_pid_majflt
  log "   residency GiB max/last: $(awk '!/^#/ && NF>=11 {n++; for (i=2;i<=5;i++) {if ($i>m[i]) m[i]=$i; l[i]=$i}; f+=$11}
      END {if (!n) {print "no samples"; exit}
           printf "ple %s/%s gguf_rest %.2f/%.2f rdata %s/%s, bench majflt %d", m[2], l[2], m[3]+m[4], l[3]+l[4], m[5], l[5], f}' \
      "$OUT/watch_$tag.txt")"
}

n8_stage() {
  log "== n8 protocol, $ROUNDS rounds"
  for r in $(seq 1 "$ROUNDS"); do
    bench "r${r}_pp512" 1 -p 512 -n 0
    bench "r${r}_tg128" 0 -p 0 -n 128
  done
}

STAGES=${*:-sys stats spin n8}
log "stages: $STAGES; artifact $K; rounds $ROUNDS"
for s in $STAGES; do "${s}_stage"; done
log "done -> $OUT"
