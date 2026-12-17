import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_pagecache_watch import Mapped, resident_gib, PAGE
R = sys.argv[1]
idx = json.load(open(R.replace("rdata.bin", "rdata.index.json")))["entries"]
vec = Mapped(R).sample()
grp = collections.defaultdict(lambda: [0.0, 0.0])
for e in idx:
    k = e["key"]; g = "ple" if "per_layer_token_embd" in k else ("experts" if "expert_bank" in k else "dense")
    a = e["offset"] // PAGE; b = (e["offset"] + e["nbytes"] + PAGE - 1) // PAGE
    grp[g][0] += e["nbytes"] / 2**30; grp[g][1] += resident_gib(vec, a, b)
print(" ".join(f"{g}={r:.2f}/{t:.2f}GiB({100*r/t:.0f}%)" for g, (t, r) in sorted(grp.items())))
