#!/bin/bash
# P3 gate: repro k15 (fresh clone) vs original k13 dump, torch.equal.
set -e
SD=$(cd "$(dirname "$0")" && pwd)
FM=${FM_ROOT:-$HOME/repro/FlagMega-llama}
export PYTHONPATH=$FM/src:$HOME/flagmega-arm-q4_0/pydeps:$HOME/llama.cpp-src/gguf-py
export FTT_MOE_SCHEDULE=slot FLAGOS_CPU_AARCH64_POOL=file FTT_MOE_TAIL=15
PY=$HOME/venv-fm/bin/python
taskset -c 0,1,6-11 $PY "$SD/q10_dump.py" $HOME/repro/ggml4k15/decode/artifact /tmp/q4_dump_repro_k15.pt > /tmp/q4_dump_repro.log 2>&1 || { echo "DUMP REPRO FAILED"; tail -5 /tmp/q4_dump_repro.log; exit 1; }
$PY - <<PYEOF
import torch
a = torch.load("/tmp/q4_dump_k13.pt")
b = torch.load("/tmp/q4_dump_repro_k15.pt")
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
print("P3 GATE (repro k15 vs k13)", "PASS" if ok else "FAIL")
PYEOF
