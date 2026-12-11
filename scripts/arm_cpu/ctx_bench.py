"""Context-length curves and greedy consistency of the Qwen3.5 MoE CPU programs (the Hexagon report's views).

    ctx_bench.py curve  <dir> --tokens N --contexts 512,1024,...   prefill-N chunks up to the largest context
                                                                   (cumulative ppC and per-chunk times), then decode
                                                                   steps timed at each context
    ctx_bench.py greedy <dir> --tokens N --base F32.kld --steps S  the first N tokens of a wikitext chunk: N decode
                                                                   steps vs one prefill-N call, then S greedy decode
                                                                   steps from each state; token ids and md5

<dir> holds decode/ and prefill<N>/ artifacts (prefill_probe.py compile). One runtime is loaded at a time (two
19 GiB pools do not fit); the sequence state (GDN convolution and recurrent, KV cache) moves between them.
FTT_PREFILL_RELAXED selects the prefill tiles as in prefill_probe.py.
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefill_probe as probe  # noqa: E402

STATE = ("gdn_state.convolution", "gdn_state.recurrent", "paged_state.kv_caches")


def rss_gib():
    """Resident set of this process now (VmRSS), GiB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 2**20
    return float("nan")


def load(path):
    os.environ["FLAGMEGA_RDATA_ANON_THP"] = "1"
    return probe.load_runtime(path)


def prefill_chunks(rt, b, ids, tokens, start=0):
    """Run len(ids) // tokens prefill calls from position `start`; return the per-call seconds."""
    qsl, slots = b["paged_state.query_start_loc"], b["paged_state.slot_mapping"]
    seconds = []
    for c in range(len(ids) // tokens):
        base = start + c * tokens
        b["input_ids"].copy_(torch.tensor(ids[c * tokens:(c + 1) * tokens], dtype=b["input_ids"].dtype)
                             .reshape(b["input_ids"].shape))
        qsl[0], qsl[-1] = 0, tokens
        b["paged_state.seq_lens"].fill_(base)
        slots.copy_((torch.arange(slots.numel()) + base).to(slots.dtype).reshape(slots.shape))
        if c == 0:
            rt._prepare_bound(b)
        t0 = time.perf_counter()
        rt._launch_bound(b)
        seconds.append(time.perf_counter() - t0)
    return seconds


def decode_step(rt, b, token, pos):
    b["input_ids"].fill_(int(token))
    b["paged_state.seq_lens"].fill_(pos)
    b["paged_state.slot_mapping"].fill_(max(pos - 1, 0))
    t0 = time.perf_counter()
    rt._launch_bound(b)
    return time.perf_counter() - t0


def prepare_decode(rt, b, token):
    b["paged_state.query_start_loc"][0], b["paged_state.query_start_loc"][1] = 0, 1
    b["input_ids"].fill_(int(token))
    rt._prepare_bound(b)


def curve(args):
    root = Path(args.dir)
    contexts = sorted(int(x) for x in args.contexts.split(","))
    N = args.tokens
    if any(c % N for c in contexts):
        raise SystemExit("every context must be a multiple of the prefill size")
    total = contexts[-1]
    ids = [int(t) for t in torch.randint(100, 150000, (total + args.warmup + args.decode_steps,),
                                         generator=torch.Generator().manual_seed(11))]
    rt, b = load(root / f"prefill{N}")
    capacity = b["paged_state.block_table"].numel() * 256
    if total > capacity:
        raise SystemExit(f"context {total} exceeds the KV capacity {capacity}")
    # A decode run needs warmup + steps free slots: at full capacity it starts that much earlier.
    last_start = capacity - args.warmup - args.decode_steps
    snapshots, seconds = {}, []
    for c in contexts:
        done = len(seconds) * N
        seconds += prefill_chunks(rt, b, ids[done:c], N, start=done)
        snapshots[c] = {k: b[k].clone() for k in STATE[:2]}
    kv = b["paged_state.kv_caches"].clone()
    prefill_rss = rss_gib()
    del rt, b
    gc.collect()

    rt, b = load(root / "decode")
    prepare_decode(rt, b, ids[total])
    b["paged_state.kv_caches"].copy_(kv)
    del kv
    decode = {}
    for c in [0] + contexts:
        start = min(c, last_start)
        if c:
            for k in STATE[:2]:
                b[k].copy_(snapshots[c][k])
        else:
            for k in STATE[:2]:
                b[k].zero_()
        times = []
        for step in range(args.warmup + args.decode_steps):
            elapsed = decode_step(rt, b, ids[total + step], start + step)
            if step >= args.warmup:
                times.append(elapsed)
        decode[c] = {"position": start, "tok_s": round(len(times) / sum(times), 2),
                     "ms_median": round(1e3 * float(np.median(times)), 2)}
        print(f"decode @{c}: {decode[c]}", flush=True)
    report = {
        "prefill_size": N, "relaxed": os.environ.get("FTT_PREFILL_RELAXED", "0"),
        "prefill": {c: round(c / sum(seconds[:c // N]), 2) for c in contexts},
        "prefill_chunk_seconds_first_last": [round(seconds[0], 3), round(seconds[-1], 3)],
        "decode": decode, "decode_steps": args.decode_steps, "warmup": args.warmup,
        "rss_gib": {"prefill": round(prefill_rss, 2), "decode": round(rss_gib(), 2)},
    }
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


def greedy(args):
    root = Path(args.dir)
    N, S = args.tokens, args.steps
    if args.ids:
        # a prompt's token ids (e.g. llama.cpp's --verbose-prompt), decode steps only: the reference a llama.cpp run
        # with the provider is compared with
        prompt = [int(t) for t in Path(args.ids).read_text().replace(",", " ").split()]
    else:
        n_ctx, _, _, tokens, *_ = __import__("kld_fm").read_base(args.base)
        prompt = [int(t) for t in tokens[0, :N]]
    N = len(prompt)
    results = {}
    for path in (("decode",) if args.ids else ("decode", "prefill")):
        if path == "decode":
            rt, b = load(root / "decode")
            prepare_decode(rt, b, prompt[0])
            for pos, token in enumerate(prompt):
                decode_step(rt, b, token, pos)
            first = int(b["logits"][0].argmax())
        else:
            rt, b = load(root / f"prefill{N}")
            prefill_chunks(rt, b, prompt, N)
            first = int(b["logits"].reshape(-1, b["logits"].shape[-1])[-1].argmax())
            state = {k: b[k].clone() for k in STATE}
            del rt, b
            gc.collect()
            rt, b = load(root / "decode")
            prepare_decode(rt, b, first)
            for k in STATE:
                b[k].copy_(state[k])
            del state
        generated = [first]
        for step in range(S - 1):
            decode_step(rt, b, generated[-1], N + step)
            generated.append(int(b["logits"][0].argmax()))
        results[path] = generated
        print(f"{path}: {hashlib.md5(json.dumps(generated).encode()).hexdigest()[:8]} {generated[:16]}...", flush=True)
        del rt, b
        gc.collect()
    report = {"prompt_tokens": N, "steps": S, "relaxed": os.environ.get("FTT_PREFILL_RELAXED", "0"),
              "md5": {k: hashlib.md5(json.dumps(v).encode()).hexdigest()[:8] for k, v in results.items()},
              "identical": results["decode"] == results.get("prefill", results["decode"]),
              "first_difference": next((i for i, (a, c) in enumerate(zip(results["decode"],
                                                                          results.get("prefill", results["decode"])))
                                        if a != c), None),
              "generated": results}
    print(json.dumps({k: v for k, v in report.items() if k != "generated"}, indent=1), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("curve", "greedy"))
    ap.add_argument("dir")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--contexts", default="512,1024,2048,4096")
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--base", help="greedy: llama-perplexity base file whose first chunk gives the prompt")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--ids", help="greedy: a file of prompt token ids (decode steps only)")
    ap.add_argument("--out")
    args = ap.parse_args()
    (curve if args.mode == "curve" else greedy)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
