#!/bin/bash
# Board verification of the Qwen3.5-35B-A3B Q4_0 cpu-worker line, after the Hexagon method
# (hexagon_v81_verification_report.md, ggml-provider/flagmega/hexagon/REPORT.md):
#   V1 kernels   pytest tests/codegen/cpp natively on the board (NEON / i8mm paths)
#   V2 self      prefill-128 x 4 chunks vs 512 decode steps: logits, conv/recurrent state, KV (bitwise in exact mode)
#   V3 accuracy  KLD / top-1 / PPL against the F32 dequantization of the same Q4_0 GGUF on llama.cpp's CPU backend
#                (wikitext-2, n_ctx 4096, 2 chunks, second half of each chunk scored, as llama-perplexity scores):
#                FlagMega decode, prefill exact, prefill relaxed, and llama.cpp CPU on the Q4_0 file for scale
#   V4 perf      ROUNDS alternating rounds: FlagMega decode + prefill (exact, relaxed) and llama-bench pp128/tg20,
#                same cores, page cache dropped before every FlagMega run
# Usage: verify_board.sh STAGE...   (stages: env unit build ref kld perf; default: all). Results under $V.
set -u
V=${V:-$HOME/fmverify}; SRC=${SRC:-$HOME/fmport}; ROUNDS=${ROUNDS:-3}
GGUF=$HOME/models/qwen35-35b-a3b-gguf/Qwen3.5-35B-A3B-Q4_0.gguf
F32=$HOME/kld/Qwen3.5-35B-A3B-Q4_0-as-F32.gguf
TEXT=$HOME/flagmega-llama/eval-data/wikitext2_test.txt
LB=$HOME/clean/ggml-flagos-cpu/build/bin          # llama-perplexity / llama-quantize
BENCH=$HOME/llama.cpp-src/build/bin/llama-bench   # the doc's llama.cpp baseline build
PY=$HOME/venv-fm/bin/python; CORES=0,1,6-11
RUN=$V/run; mkdir -p $V $RUN; R=$V/result.txt
export PYTHONPATH=$SRC/src:$HOME/flagmega-arm-q4_0/pydeps FLAGMEGA_CPU_INT8_ACTIVATIONS=1
settle() { echo "${SUDOPW:-radxa}" | sudo -S -p "" sh -c "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory"; }
log() { echo "$(date +%T) $*" | tee -a $R; }
S=$SRC/scripts/arm_cpu

env_stage() {
  log "== env: $(uname -r), governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor), $(free -g | awk '/Mem/{print $2}') GiB"
  log "   source md5 $(cd $SRC && find src scripts -type f ! -path '*__pycache__*' -print0 | sort -z | xargs -0 md5sum | md5sum | cut -c1-12)"
  log "   gguf $(ls -l $GGUF | awk '{print $5}') bytes; llama.cpp $(git -C $HOME/llama.cpp-src rev-parse --short HEAD 2>/dev/null)"
}

unit_stage() {
  log "== V1 kernels: pytest tests/codegen/cpp"
  (cd $SRC && env -u FLAGMEGA_CPU_INT8_ACTIVATIONS PYTHONPATH=.:src:$PYTHONPATH timeout 3600 $PY -m pytest -q -p no:cacheprovider -rfE tests/codegen/cpp \
     > $V/unit.log 2>&1); log "   rc $? $(grep -E '[0-9]+ (passed|failed)' $V/unit.log | tail -1)"
  grep -E '^(FAILED|ERROR)' $V/unit.log | head -20 | tee -a $R
}

build_stage() {  # decode, prefill-128, prefill-128 with every row's logits (V3)
  log "== build decode + prefill128"
  (cd $S && timeout 3000 $PY prefill_probe.py compile $RUN --layer -1 --tokens 128 2>&1 | grep -E "^==|artifact in|FAILED" | tee -a $R)
  log "== build prefill128 all_logits"
  (cd $S && PROBE_ALL_LOGITS=1 PROBE_ONLY_PREFILL=1 timeout 3000 $PY prefill_probe.py compile $V/al --layer -1 --tokens 128 \
     2>&1 | grep -E "^==|artifact in|FAILED" | tee -a $R)
}

ref_stage() {  # the accuracy reference: same Q4_0 weights dequantized to F32, llama.cpp CPU, no activation quantization
  [ -f $F32 ] || $LB/llama-quantize --allow-requantize $GGUF $F32 F32 > $V/quantize.log 2>&1
  settle
  log "== V3 reference: F32 base file"
  taskset -c $CORES $LB/llama-perplexity -m $F32 -f $TEXT -c 4096 -b 1024 -ub 1024 -t 8 --chunks 2 -fa on \
    --kl-divergence-base $V/f32.kld > $V/ref_f32.log 2>&1
  log "   rc $? $(grep -a 'Final estimate' $V/ref_f32.log)"
}

kld_stage() {
  K=$V/f32.kld
  settle; log "== V3 FlagMega decode (one token per call)"
  (cd $S && taskset -c $CORES $PY kld_fm.py decode $K --artifact $RUN/full/decode --out $V/kld_decode.json \
     --rows $V/kld_decode.npy > $V/kld_decode.log 2>&1); log "   rc $?"
  for M in 0 1; do
    settle; log "== V3 FlagMega prefill128 relaxed=$M"
    (cd $S && FTT_PREFILL_RELAXED=$M taskset -c $CORES $PY kld_fm.py prefill $K --artifact $V/al/full/prefill128 \
       --tokens 128 --out $V/kld_prefill_r$M.json --rows $V/kld_prefill_r$M.npy > $V/kld_prefill_r$M.log 2>&1); log "   rc $?"
  done
  settle; log "== V3 llama.cpp CPU on the Q4_0 GGUF"
  taskset -c $CORES $LB/llama-perplexity -m $GGUF -f $TEXT -c 4096 -b 1024 -ub 1024 -t 8 --chunks 2 -fa on \
    --kl-divergence-base $K --kl-divergence > $V/kld_llama_cpu.log 2>&1; log "   rc $?"
  grep -a -A40 "KL divergence statistics" $V/kld_llama_cpu.log | grep -a "Mean    KLD\|Median  KLD\|99.0%   KLD\|Maximum KLD\|Same top p\|Mean PPL(Q)" \
    | tr -s " " | tee -a $R
  for f in decode prefill_r0 prefill_r1; do
    python3 -c "import json; r=json.load(open('$V/kld_$f.json')); print('   $f', {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ('artifact',)})" | tee -a $R
  done
}

perf_stage() {
  for i in $(seq $ROUNDS); do
    for M in 0 1; do
      settle; log "== V2/V4 round $i fullrun relaxed=$M"
      (cd $S && FTT_PREFILL_RELAXED=$M timeout 3000 taskset -c $CORES $PY prefill_probe.py fullrun $RUN --layer -1 --tokens 128 \
         --chunks 4 --decode-artifact $RUN/full/decode > $V/fullrun_${i}_r$M.log 2>&1); log "   rc $?"
      cp $RUN/full/fullrun_n128x4.json $V/fullrun_${i}_r$M.json
      python3 -c "import json; r=json.load(open('$V/fullrun_${i}_r$M.json')); print('  ', {k: r[k] for k in ('decode_tok_s', 'prefill_tok_s', 'logits_rel', 'conv_rel', 'recurrent_rel', 'kv_rel', 'argmax')})" | tee -a $R
    done
    log "== V4 round $i llama-bench"
    taskset -c $CORES $BENCH -m $GGUF -p 0,128 -n 20 -t 8 -r 2 > $V/bench_$i.log 2>&1
    grep -E "pp128|tg20" $V/bench_$i.log | tee -a $R
  done
}

stages=${*:-env unit build ref kld perf}
for s in $stages; do ${s}_stage; done
log "VERIFY DONE"
