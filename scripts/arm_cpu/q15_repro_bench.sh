#!/bin/bash
# Repro k15 block: fresh-clone artifacts under ~/repro, same protocol as q15_block.sh.
set -u
SD=$(cd "$(dirname "$0")" && pwd)
RP=$HOME/repro
OUT=$HOME/qwen4-checks/repro_k15_block; mkdir -p $OUT; R=$OUT/result.txt
B=$HOME/clean/llama.cpp-qwen4/build-kai/bin
GGUF=$HOME/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf
bench() { local tag=$1 willneed=$2 trace=$3; shift 3
  env GGML_BACKEND_PATH=$RP/ggml-flagos-aarch64/build/bin/libggml-flagos.so \
      FLAGMEGA_RT_LIBRARY=$RP/libflagmega_rt.so \
      FLAGOS_CPU_AARCH64_FM_MANIFEST=$RP/ggml4k15/ggml-cpu.manifest \
      FLAGOS_CPU_AARCH64_SHARE_MAP=$(grep ^share_map $RP/ggml4k15/ggml-cpu.manifest | cut -d" " -f2) \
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
echo "== repro k15 block started $(date)" | tee -a $R
python3 "$SD/q4_drop_file.py" $HOME/qwen4-work/ggml4k15/decode/artifact/assets/rdata.bin | tee -a $R
python3 "$SD/q4_drop_file.py" $HOME/qwen4-work/ggml4k13/decode/artifact/assets/rdata.bin | tee -a $R
echo "   residency repro: $(taskset -c 2-5 $HOME/venv-fm/bin/python -I "$SD/q4_group_res.py" $RP/ggml4k15/decode/artifact/assets/rdata.bin) MemAvail=$(awk "/MemAvailable/{printf \"%.1f\", \$2/2^20}" /proc/meminfo)G" | tee -a $R
bench warm_pp512 1 0 -p 512 -n 0
for r in 1 2 3; do
  bench r${r}_pp512 1 0 -p 512 -n 0
  bench r${r}_tg128 0 1 -p 0 -n 128
done
echo "   residency repro: $(taskset -c 2-5 $HOME/venv-fm/bin/python -I "$SD/q4_group_res.py" $RP/ggml4k15/decode/artifact/assets/rdata.bin) MemAvail=$(awk "/MemAvailable/{printf \"%.1f\", \$2/2^20}" /proc/meminfo)G" | tee -a $R
echo "== REPRO BLOCK DONE $(date)" | tee -a $R
