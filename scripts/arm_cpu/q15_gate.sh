#!/bin/bash
# P3 gate: k15 (fused hc_norm + hc_gate_scale) vs k13, split processes,
# torch.equal on logits + gdn recurrent at steps 8/16/32 (seed 7, 33 steps).
set -e
SD=$(cd "$(dirname "$0")" && pwd)
FM=${FM_ROOT:-$HOME/fmport}
export PYTHONPATH=$FM/src:$HOME/flagmega-arm-q4_0/pydeps:$HOME/llama.cpp-src/gguf-py
export FTT_MOE_SCHEDULE=slot FLAGOS_CPU_AARCH64_POOL=file FTT_MOE_TAIL=15
PY=$HOME/venv-fm/bin/python
for k in 13 15; do
  taskset -c 0,1,6-11 $PY "$SD/q10_dump.py" $HOME/qwen4-work/ggml4k$k/decode/artifact /tmp/q4_dump_k$k.pt > /tmp/q4_dump_$k.log 2>&1 || { echo "DUMP $k FAILED"; tail -5 /tmp/q4_dump_$k.log; exit 1; }
done
$PY - <<'PYEOF'
import torch
a = torch.load("/tmp/q4_dump_k13.pt")
b = torch.load("/tmp/q4_dump_k15.pt")
assert a.keys() == b.keys()
ok = True
for k in sorted(a):
    same = torch.equal(a[k], b[k])
    if not same:
        rel = ((a[k] - b[k]).abs() / a[k].abs().clamp_min(1e-6)).max().item()
        print(f"{k}: MISMATCH rel={rel:.3e} maxabs={(a[k]-b[k]).abs().max().item():.3e}")
        ok = False
    else:
        print(f"{k}: equal")
print("P3 GATE", "PASS" if ok else "FAIL")
PYEOF
