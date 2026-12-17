"""KL divergence of FlagMega CPU programs against a llama-perplexity base file (the Hexagon accuracy method).

    kld_fm.py decode  <base.kld> --artifact DIR                 FlagMega decode program, one token per call
    kld_fm.py prefill <base.kld> --artifact DIR --tokens N      FlagMega prefill-N programs built with all_logits
                                                                (FTT_PREFILL_RELAXED=1 selects the relaxed tiles)

The base file is llama-perplexity --kl-divergence-base output (here: llama.cpp's CPU backend on the F32
dequantization of the same Q4_0 GGUF). Every chunk starts from an empty state, positions 0..n_ctx-1, and the second
half of the chunk is scored, as llama-perplexity scores it; the per-position KL divergence, top-token agreement and
the token NLL follow llama-perplexity's own formulas (tools/perplexity/perplexity.cpp, log_softmax with a base).
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prefill_probe as probe  # noqa: E402


def read_base(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    if bytes(raw[:8]) != b"_logits_":
        raise SystemExit(f"{path}: not a llama-perplexity logits file")
    n_ctx, n_vocab, n_chunk = (int(x) for x in np.frombuffer(raw[8:20], dtype="<i4"))
    tokens = np.frombuffer(raw[20:20 + 4 * n_ctx * n_chunk], dtype="<i4").reshape(n_chunk, n_ctx)
    nv = 2 * ((n_vocab + 1) // 2) + 4
    first = n_ctx // 2
    rows = n_ctx - 1 - first
    offset = 20 + 4 * n_ctx * n_chunk
    log_probs = np.memmap(path, dtype="<u2", mode="r", offset=offset, shape=(n_chunk, rows, nv))
    return n_ctx, n_vocab, n_chunk, tokens, first, rows, log_probs


class Scorer:
    """llama-perplexity's KLD accumulation (log_softmax with a base log-probability row)."""

    def __init__(self, n_vocab):
        self.n_vocab = n_vocab
        self.sum_kld = self.sum_kld2 = self.sum_nll = self.sum_nll_base = 0.0
        self.same_top = self.count = 0
        self.per_chunk = []
        self.rows = []  # (kld, argmax, base argmax) per scored position, in scoring order

    def add(self, logits, base_row, target):
        logits = logits.astype(np.float32)
        imax = int(np.argmax(logits))
        max_logit = float(logits[imax])
        log_sum_exp = math.log(float(np.exp(logits - max_logit).sum(dtype=np.float64)))
        scale, min_log_prob = np.frombuffer(base_row[:4].tobytes(), dtype="<f4")
        codes = base_row[4:4 + self.n_vocab].astype(np.float32)
        p_log_base = scale * codes + min_log_prob
        nll = max_logit + log_sum_exp - float(logits[target])
        nll_base = -float(p_log_base[target])
        keep = p_log_base > -16.0
        kld = float((np.exp(p_log_base[keep]) * (p_log_base[keep] - logits[keep] + (max_logit + log_sum_exp))).sum(
            dtype=np.float64))
        self.sum_kld += kld
        self.sum_kld2 += kld * kld
        self.sum_nll += nll
        self.sum_nll_base += nll_base
        self.count += 1
        base_top = int(np.argmax(p_log_base))
        self.same_top += int(imax == base_top)
        self.rows.append((kld, imax, base_top))
        return kld

    def summary(self):
        n = max(self.count, 1)
        return {"positions": self.count, "mean_kld": self.sum_kld / n,
                "kld_stderr": math.sqrt(max(self.sum_kld2 / n - (self.sum_kld / n) ** 2, 0.0) / n),
                "same_top": self.same_top / n, "ppl": math.exp(self.sum_nll / n), "ppl_base": math.exp(self.sum_nll_base / n),
                "mean_kld_by_chunk": self.per_chunk, **self._spread()}

    def _spread(self):
        if not self.rows:
            return {}
        kld = np.array([row[0] for row in self.rows])
        return {"median_kld": float(np.median(kld)), "p99_kld": float(np.percentile(kld, 99)),
                "max_kld": float(kld.max()), "max_kld_row": int(kld.argmax())}

    def save_rows(self, path):
        np.save(path, np.array(self.rows, dtype=np.float64))


def run_decode(args, base):
    n_ctx, n_vocab, n_chunk, tokens, first, rows, log_probs = base
    os.environ["FLAGMEGA_RDATA_ANON_THP"] = "1"
    rt, b = probe.load_runtime(Path(args.artifact))
    b["paged_state.query_start_loc"][0], b["paged_state.query_start_loc"][1] = 0, 1
    scorer = Scorer(n_vocab)
    prepared = False
    for c in range(min(n_chunk, args.chunks)):
        probe.reset(b)
        b["paged_state.query_start_loc"][0], b["paged_state.query_start_loc"][1] = 0, 1
        if not prepared:
            b["input_ids"].fill_(int(tokens[c, 0]))
            rt._prepare_bound(b)
            prepared = True
        chunk_kld, started = 0.0, time.time()
        for pos in range(n_ctx - 1):
            b["input_ids"].fill_(int(tokens[c, pos]))
            b["paged_state.seq_lens"].fill_(pos)
            b["paged_state.slot_mapping"].fill_(max(pos - 1, 0))
            rt._launch_bound(b)
            if pos >= first:
                chunk_kld += scorer.add(b["logits"][0].numpy(), log_probs[c, pos - first], int(tokens[c, pos + 1]))
        scorer.per_chunk.append(chunk_kld / rows)
        print(f"chunk {c}: mean KLD {chunk_kld / rows:.6f} [{time.time() - started:.0f}s]", flush=True)
    return scorer


def run_prefill(args, base):
    n_ctx, n_vocab, n_chunk, tokens, first, rows, log_probs = base
    N = args.tokens
    if n_ctx % N:
        raise SystemExit(f"n_ctx {n_ctx} must be a multiple of the prefill size {N}")
    os.environ["FLAGMEGA_RDATA_ANON_THP"] = "1"
    rt, b = probe.load_runtime(Path(args.artifact))
    if tuple(b["logits"].shape) != (N, n_vocab):
        raise SystemExit(f"the artifact returns logits {tuple(b['logits'].shape)}; build it with all_logits ({N}, {n_vocab})")
    qsl, slots = b["paged_state.query_start_loc"], b["paged_state.slot_mapping"]
    scorer = Scorer(n_vocab)
    prepared = False
    for c in range(min(n_chunk, args.chunks)):
        probe.reset(b)
        chunk_kld, started, call_s = 0.0, time.time(), 0.0
        for base_pos in range(0, n_ctx, N):
            b["input_ids"].copy_(torch.tensor(tokens[c, base_pos:base_pos + N], dtype=b["input_ids"].dtype).reshape(
                b["input_ids"].shape))
            qsl[0], qsl[-1] = 0, N
            b["paged_state.seq_lens"].fill_(base_pos)
            slots.copy_((torch.arange(slots.numel()) + base_pos).to(slots.dtype).reshape(slots.shape))
            if not prepared:
                rt._prepare_bound(b)
                prepared = True
            t0 = time.time()
            rt._launch_bound(b)
            call_s += time.time() - t0
            logits = b["logits"].numpy()
            for i in range(N):
                pos = base_pos + i
                if first <= pos < n_ctx - 1:
                    chunk_kld += scorer.add(logits[i], log_probs[c, pos - first], int(tokens[c, pos + 1]))
        scorer.per_chunk.append(chunk_kld / rows)
        print(f"chunk {c}: mean KLD {chunk_kld / rows:.6f}; prefill {n_ctx / call_s:.1f} tok/s "
              f"[{time.time() - started:.0f}s]", flush=True)
    return scorer


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("decode", "prefill"))
    ap.add_argument("base")
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--rows", help="save the per-position (kld, argmax, base argmax) rows as .npy")
    args = ap.parse_args()
    base = read_base(args.base)
    print(f"base: n_ctx {base[0]}, vocab {base[1]}, chunks {base[2]}, scored rows per chunk {base[5]}", flush=True)
    scorer = run_decode(args, base) if args.mode == "decode" else run_prefill(args, base)
    result = {"mode": args.mode, "relaxed": os.environ.get("FTT_PREFILL_RELAXED", "0"), "artifact": args.artifact,
              **scorer.summary()}
    print(json.dumps(result, indent=1), flush=True)
    if args.rows:
        scorer.save_rows(args.rows)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
