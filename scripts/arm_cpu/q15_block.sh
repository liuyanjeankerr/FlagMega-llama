#!/bin/bash
# Blocked A/B: k13 vs k15 (fused hc_norm + hc_gate_scale).
# Protocol: before each block drop the other version rdata from page cache
# (P2 - rdata differs between k13 and k15, no hard-link possible), then
# 1 warm pp512 + 3 rounds of (pp512, tg128). Standard env: POPULATE=1,
# PF=32K, MOE_TAIL=15, BALANCE_TAIL=15; WILLNEED=1 on pp, 0 on tg (N8);
# launch trace on tg (P4).
set -u
SD=$(cd "$(dirname "$0")" && pwd)
W=$HOME/qwen4-work
OUT=$HOME/qwen4-checks/inproc_k15_block; mkdir -p $OUT; R=$OUT/result.txt
B=$HOME/clean/llama.cpp-qwen4/build-kai/bin
GGUF=$HOME/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf
bench() { local k=$1 tag=$2 willneed=$3 trace=$4; shift 4
  env GGML_BACKEND_PATH=$HOME/clean/ggml-flagos-fm/build/bin/libggml-flagos.so \
      FLAGMEGA_RT_LIBRARY=$W/ggml4k9/libflagmega_rt.so \
      FLAGOS_CPU_AARCH64_FM_MANIFEST=$W/$k/ggml-cpu.manifest \
      FLAGOS_CPU_AARCH64_SHARE_MAP=$(grep ^share_map $W/$k/ggml-cpu.manifest | cut -d" " -f2) \
      FLAGOS_CPU_AARCH64_POOL=file FTT_MOE_SCHEDULE=slot FTT_PREFILL_RELAXED=1 OMP_WAIT_POLICY=passive \
      FLAGOS_CPU_AARCH64_PLE_WILLNEED=$willneed FTT_CPU_BALANCE_TAIL=15 FTT_CPU_TRACE=$trace \
      FLAGOS_CPU_AARCH64_RDATA_POPULATE=1 FTT_PF_BYTES=32768 FTT_MOE_TAIL=15 \
    taskset -c 0,1,6-11 $B/llama-bench -m $GGUF -ngl 99 -ot ".*=FlagOS:CPU-AArch64:0" \
      -fa on -ctk bf16 -ctv bf16 -t 8 -r 3 -o md "$@" > $OUT/$tag.log 2>&1
  grep -q "FM_MANIFEST is set but unusable" $OUT/$tag.log && echo "$tag: PROVIDER FELL BACK (invalid)" | tee -a $R
  local row=$(grep -E "^\|.*(pp|tg)[0-9]+" $OUT/$tag.log | awk -F"|" "{print \$(NF-2), \$(NF-1)}" | paste -sd" ")
  local st=""
  if [ "$trace" = 1 ]; then
    st=$(grep -oE "flagmega_main workers=8 [0-9.]+s" $OUT/$tag.log | grep -oE "[0-9.]+s$" | tr -d s | \
      python3 -c "import sys,statistics as s; v=[float(x)*1e3 for x in sys.stdin if float(x)<0.5]; v.sort(); print(f\"launches={len(v)} min={v[0]:.2f} median={s.median(v):.2f} p90={v[int(len(v)*.9)]:.2f} ms\") if v else print(\"no trace\")")
  fi
  echo "$(date +%T) $tag: $row $st" | tee -a $R; }
res() { echo "   residency $1: $(taskset -c 2-5 $HOME/venv-fm/bin/python -I "$SD/q4_group_res.py" $1) MemAvail=$(awk "/MemAvailable/{printf \"%.1f\", \$2/2^20}" /proc/meminfo)G" | tee -a $R; }
block() { local k=$1 rd=$2 other=$3
  echo "== block $k (other version rdata dropped first)" | tee -a $R
  python3 "$SD/q4_drop_file.py" $other | tee -a $R; res $rd
  bench $k ${k}_warm_pp512 1 0 -p 512 -n 0
  for r in 1 2 3; do
    bench $k ${k}_r${r}_pp512 1 0 -p 512 -n 0
    bench $k ${k}_r${r}_tg128 0 1 -p 0 -n 128
  done
  res $rd; }
echo "== k13 vs k15 blocked A/B started $(date)" | tee -a $R
K13=$W/ggml4k13/decode/artifact/assets/rdata.bin
K15=$W/ggml4k15/decode/artifact/assets/rdata.bin
block ggml4k13 $K13 $K15
block ggml4k15 $K15 $K13
echo "== BLOCKS DONE $(date)" | tee -a $R
