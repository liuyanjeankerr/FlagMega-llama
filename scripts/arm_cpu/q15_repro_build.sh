#!/bin/bash
# k15: fused hc_norm + hc_gate_scale (model+chip opt-in: --fused-hc-norm + wider_parameters attr).
# One norm_apply kernel per hc_norm (gamma as an end-aligned
# (hc, e) broadcast scale, round_before_scale=True preserves the old
# norm->mul->cast bf16 rounding boundary) replaces the norm / gamma-materialize /
# mul+cast three-kernel chain. All programs are freshly imported+compiled: the
# change lives at import-stage IR, so a resume from k12's final.py cannot see it.
set -e
FM=${FM_ROOT:-$HOME/repro/FlagMega-llama}
export PYTHONPATH=$FM/src:$HOME/flagmega-arm-q4_0/pydeps:$HOME/llama.cpp-src/gguf-py
export FLAGMEGA_CPU_INT8_ACTIVATIONS=1
export FLAGMEGA_CPU_CXX=/usr/bin/clang++-19
export FLAGMEGA_WORKERS=8
PY=$HOME/venv-fm/bin/python
GGUF=$HOME/models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf
DST=$HOME/repro/ggml4k15
CACHE=$HOME/repro/rdata-cache
rm -rf "$DST"
mkdir -p "$DST"
echo "== disk before: $(df -h /home | tail -1 | awk '{print $4}') free"
S=$(date +%s)
$PY $FM/scripts/arm_cpu/qwen4_compile.py --phase decode --tokens 1 --num-blocks 1 --block-size 4096 \
  --int8-activations --ple-table-input --fused-hc-norm --rdata-cache $CACHE --out $DST/decode > /tmp/repro_q15_decode.log 2>&1 || { tail -20 /tmp/repro_q15_decode.log; exit 1; }
tail -3 /tmp/repro_q15_decode.log
ls $DST/decode/artifact/libflagmega_generated.so >/dev/null || { echo "NO decode SO"; exit 1; }
echo "decode done in $(( $(date +%s) - S ))s"
for n in 512 128 32 8; do
  S=$(date +%s)
  $PY $FM/scripts/arm_cpu/qwen4_compile.py --phase prefill --tokens $n --num-blocks 1 --block-size 4096 \
    --int8-activations --ple-table-input --fused-hc-norm --rdata-cache $CACHE --out $DST/prefill$n > /tmp/repro_q15_prefill$n.log 2>&1 || { tail -20 /tmp/repro_q15_prefill$n.log; exit 1; }
  $PY -I - "$DST" "$n" <<'PYEOF'
import json, os, sys
from pathlib import Path
k, n = Path(sys.argv[1]), sys.argv[2]
a = json.loads((k / "decode/artifact/assets/rdata.index.json").read_text())
b = json.loads((k / f"prefill{n}/artifact/assets/rdata.index.json").read_text())
assert a["sha256"] == b["sha256"] and a["nbytes"] == b["nbytes"], f"prefill{n} rdata differs from decode"
t = k / f"prefill{n}/artifact/assets/rdata.bin"
t.unlink(); os.link(k / "decode/artifact/assets/rdata.bin", t)
print(f"prefill{n} rdata hard-linked:", b["nbytes"])
PYEOF
  echo "prefill$n done in $(( $(date +%s) - S ))s, free $(df -h /home | tail -1 | awk '{print $4}')"
done
$PY $FM/scripts/arm_cpu/build_ggml.py --out $DST --model qwen4 --skip-compile \
  --prefill-sizes 512,128,32,8 2>&1 | tail -5
echo "K15_DONE ($(df -h /home | tail -1 | awk '{print $4}') free)"
