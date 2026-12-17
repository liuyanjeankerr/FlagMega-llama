"""Prefill probe for the Qwen4-35B-A3B cpu-worker/v1 C++ artifact.

Binds N-token input_ids / ple_rows / paged_state / gdn_state / ple_state, runs
one prefill call over N tokens from an empty sequence, and times it
(pp = N / seconds).  ple_rows is the host-computed n-gram hash for every token.

Usage:
  qwen4_prefill_probe.py --artifact ~/qwen4-work/prefill512_int8/artifact --tokens 512 [--ref] [--iters 3]
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from qwen4_probe import PleRows, PleTable, feed_ple, make_bindings, reset, load_runtime, rel


def _faults():
    """(minflt, majflt) of this process: warm iters that still take major faults are re-reading
    rdata from storage (the 29.5G working set does not fit RAM)."""
    with open("/proc/self/stat") as f:
        s = f.read()
    parts = s[s.rfind(")") + 2:].split()
    return int(parts[7]), int(parts[9])


def setup_prefill(bindings, n):
    qsl = bindings["paged_state.query_start_loc"]
    qsl[0] = 0
    qsl[-1] = n
    bindings["paged_state.seq_lens"].fill_(0)
    sm = bindings["paged_state.slot_mapping"]
    sm.copy_(torch.arange(sm.numel(), dtype=sm.dtype).reshape(sm.shape))


def make_ple_prefetcher(artifact, rows):
    """madvise(WILLNEED) over the PLE n-gram table rows this call gathers.

    The table is a [160003584, 72] uint8 bank inside the rdata pool; each gathered row's
    first touch is one serial NVMe major fault (~80 us).  Advising every row's pages up
    front turns those serial faults into parallel readahead.  Returns None when the
    rdata mapping (POOL=file) or the table's index entry cannot be found."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    madvise = libc.madvise
    madvise.restype = ctypes.c_int
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    MADV_WILLNEED = 3
    page = os.sysconf("SC_PAGESIZE")

    idx = json.load(open(Path(artifact) / "assets/rdata.index.json"))
    entry = next((e for e in idx["entries"] if "per_layer_token_embd" in e["key"]), None)
    if entry is None:
        return None
    off, row_bytes = int(entry["offset"]), int(entry["shape"][1])
    nbytes = int(entry["nbytes"])

    base = None
    for line in open("/proc/self/maps"):
        parts = line.split()
        if len(parts) >= 6 and parts[5].endswith("rdata.bin"):
            start, end = (int(x, 16) for x in parts[0].split("-"))
            if off + nbytes <= end - start:
                base = start
                break
    if base is None:
        return None

    flat = [r for rs in rows for r in rs]
    spans = []
    for r in flat:
        a = base + off + r * row_bytes
        b = a + row_bytes
        spans.append((a & -page, (b + page - 1) & -page))
    spans = sorted(set(spans))

    def prefetch():
        ok = 0
        for a, b in spans:
            ok += madvise(ctypes.c_void_p(a), b - a, MADV_WILLNEED) == 0
        return ok

    return prefetch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--artifact", default=str(Path.home() / "qwen4-work/prefill512_int8/artifact"))
    ap.add_argument("--gguf", default=str(Path.home() / "models/qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_0.gguf"))
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--iters", type=int, default=3, help="timed iterations after one warmup")
    ap.add_argument("--ref", action="store_true", help="compare last-token logits against qwen4_ref.py oracle")
    ap.add_argument("--ple-willneed", action="store_true",
                    help="madvise(MADV_WILLNEED) the PLE table rows before each launch")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--json")
    args = ap.parse_args()

    if args.profile:
        os.environ["FTT_CPU_SITE_PROFILE"] = "1"
    n = args.tokens
    ids = [int(t) for t in torch.randint(100, 150000, (n,), generator=torch.Generator().manual_seed(7))]
    hasher = PleRows(args.gguf)
    rows = [hasher.rows(t) for t in ids]

    runtime, bindings = load_runtime(Path(args.artifact))
    print("bindings:", json.dumps({k: f"{tuple(v.shape)}:{v.dtype}" for k, v in bindings.items()}), flush=True)

    bindings["input_ids"].copy_(torch.tensor(ids, dtype=bindings["input_ids"].dtype).reshape(bindings["input_ids"].shape))
    feed_ple(bindings, [r for token_rows in rows for r in token_rows],
             PleTable(args.gguf) if "ple_table_rows" in bindings else None)
    setup_prefill(bindings, n)
    runtime._prepare_bound(bindings)

    ple_prefetch = make_ple_prefetcher(args.artifact, rows) if args.ple_willneed else None
    if args.ple_willneed:
        print("ple_prefetch:", "ready" if ple_prefetch else "UNAVAILABLE (no rdata mapping or index entry)", flush=True)

    ref = None
    if args.ref:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from qwen4_ref import Qwen4Ref
        ref = Qwen4Ref(args.gguf)

    times = []
    report = []
    for i in range(args.iters + 1):
        reset(bindings)
        setup_prefill(bindings, n)
        if ple_prefetch is not None:
            ple_prefetch()
        f0 = _faults()
        started = time.time()
        runtime._launch_bound(bindings)
        elapsed = time.time() - started
        f1 = _faults()
        logits = bindings["logits"].float().flatten()
        finite = bool(torch.isfinite(logits).all())
        entry = {"iter": i, "tokens": n, "seconds": round(elapsed, 4), "pp_tok_s": round(n / elapsed, 2),
                 "finite": finite, "argmax": int(logits.argmax()), "warmup": i == 0,
                 "minflt": f1[0] - f0[0], "majflt": f1[1] - f0[1]}
        if i > 0:
            times.append(elapsed)
        if ref is not None and i == args.iters:
            ref_logits = None
            for t in ids:
                ref_logits = torch.from_numpy(ref.step(t).astype(np.float32)).flatten()
            entry["logits_rel"] = rel(logits, ref_logits)
            entry["ref_argmax"] = int(ref_logits.argmax())
            entry["top5"] = torch.topk(logits, 5).indices.tolist()
            entry["ref_top5"] = torch.topk(ref_logits, 5).indices.tolist()
        report.append(entry)
        print(json.dumps(entry), flush=True)

    if times:
        times.sort()
        med = times[len(times) // 2]
        summary = {"tokens": n, "iters": len(times), "median_seconds": round(med, 4),
                   "pp_tok_s_median": round(n / med, 2), "pp_tok_s_best": round(n / times[0], 2),
                   "pp_tok_s_worst": round(n / times[-1], 2), "all_seconds": [round(t, 4) for t in times]}
        print("SUMMARY", json.dumps(summary), flush=True)
        if args.json:
            Path(args.json).write_text(json.dumps({"runs": report, "summary": summary}, indent=1))
    if args.profile:
        import ctypes
        so = next(Path(args.artifact).glob("*.so"))
        lib = ctypes.CDLL(str(so))
        lib.flagmega_cpu_site_profile_dump()
    print("PREFILL PROBE DONE", flush=True)


if __name__ == "__main__":
    main()