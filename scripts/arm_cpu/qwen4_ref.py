"""Qwen4-35B-A3B (llama.cpp qwen4exp) reference forward in numpy, one token at a time, from the GGUF weights.

The oracle for the FlagMega Qwen4 importer and kernels: every step follows docs/arm-cpu/QWEN4_35B_A3B_SPEC.md
(llama.cpp src/models/qwen4exp.cpp), in float32 with dequantized weights. Dense attention only (exact for the
first 2051 tokens of a sequence, where QSA selects every block); no MTP.

    qwen4_ref.py MODEL.gguf --tokens 1,2,3 [--top 10] [--json out.json]

needs numpy and llama.cpp's gguf-py (PYTHONPATH=<llama.cpp>/gguf-py).
"""
import argparse
import json
import math
import time

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


class Weights:
    """GGUF tensors as float32 numpy arrays in numpy order (ggml ne reversed); matrices cached once decoded."""

    def __init__(self, path):
        self.reader = GGUFReader(path)
        self.raw = {t.name: t for t in self.reader.tensors}
        self.cache = {}

    def meta(self, key, default=None):
        field = self.reader.get_field(key)
        return default if field is None else field.contents()

    def __contains__(self, name):
        return name in self.raw

    def __getitem__(self, name):
        if name not in self.cache:
            t = self.raw[name]
            self.cache[name] = np.ascontiguousarray(dequantize(np.asarray(t.data), t.tensor_type), dtype=np.float32)
        return self.cache[name]

    def expert(self, name, e):
        t = self.raw[name]
        return dequantize(np.asarray(t.data)[e], t.tensor_type).astype(np.float32)

    def rows(self, name, rows):
        t = self.raw[name]
        return dequantize(np.asarray(t.data)[rows], t.tensor_type).astype(np.float32)


class Qwen4Ref:

    def __init__(self, path):
        w = self.w = Weights(path)
        a = 'qwen4exp.'
        m = lambda k, d=None: w.meta(a + k, d)
        self.n_embd = m('embedding_length')
        self.blocks = m('block_count')
        self.layers = self.blocks - m('nextn_predict_layers', 0)
        self.recurrent = list(m('attention.recurrent_layers'))
        self.eps = float(m('attention.layer_norm_rms_epsilon'))
        self.hc = m('hyper_connection.count')
        self.n_head, self.n_head_kv = m('attention.head_count'), m('attention.head_count_kv')
        self.head_dim = m('attention.key_length')
        self.n_rot = m('rope.dimension_count')
        self.rope_base = float(m('rope.freq_base'))
        self.n_exp_used = m('expert_used_count')
        self.d_state = m('ssm.state_size')
        self.k_heads, self.v_heads = m('ssm.group_count'), m('ssm.time_step_rank')
        self.conv_k = m('ssm.conv_kernel')
        self.ple_layers = list(m('ple.layers'))
        self.ngram = m('ple.ngram_size')
        self.per_gram = m('ple.heads_per_ngram')
        self.ple_heads = (self.ngram - 1) * self.per_gram
        self.ple_dim = m('embedding_length_per_layer_input')
        self.ple_k = m('ple.conv_kernel')
        self.ple_mult = [int(x) for x in m('ple.layer_multipliers')]
        self.ple_off = [int(x) for x in m('ple.head_offsets')]
        self.ple_vocab = [int(x) for x in m('ple.head_vocab_sizes')]
        self.ple_eos = int(m('ple.eos_token_id'))
        self.reset()

    def reset(self):
        e, kd, vh = self.n_embd, self.d_state, self.v_heads
        conv_ch = 2 * self.k_heads * kd + vh * kd
        self.tokens = []
        self.conv = {i: np.zeros((self.conv_k - 1, conv_ch), np.float32) for i in range(self.layers) if self.recurrent[i]}
        self.ssm = {i: np.zeros((vh, kd, kd), np.float32) for i in range(self.layers) if self.recurrent[i]}
        self.kv = {i: ([], []) for i in range(self.layers) if not self.recurrent[i]}
        self.ple_hist = {i: np.zeros(((self.ple_k - 1) * self.ngram, self.hc * e), np.float32) for i in self.ple_layers}

    # ---- hyper-connections (Q:361-459)
    def hc_mix(self, X, norm, down_inject=None, up=None, down=None):
        e, hc = self.n_embd, self.hc
        xn = rms(X, self.eps) * self.w[norm].reshape(hc, e)
        flat = xn.reshape(hc * e)
        if down_inject is not None:
            li = (self.w[down_inject] @ flat) / hc
            lo, inject = li[:-hc], li[-hc:]
        else:
            lo, inject = (self.w[down] @ flat) / hc, None
        gate = (self.w[up] @ silu(lo)).reshape(hc, e)
        mixed = (xn * sigmoid(gate)).sum(0) / hc
        return mixed, inject

    @staticmethod
    def hc_combine(X, y, inject):
        return X + (2.0 * sigmoid(inject))[:, None] * y[None, :]

    # ---- PLE n-gram embedding (Q:1400-1643)
    def ple_rows(self):
        ctx = [self.tokens[-1]]
        cut = False
        for s in range(1, self.ngram):
            t = self.tokens[-1 - s] if len(self.tokens) > s and not cut else None
            cut = cut or t is None or t == self.ple_eos
            ctx.append(self.ple_eos if cut else t)
        rows = []
        mask = (1 << 64) - 1
        for n in range(2, self.ngram + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & mask
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mult[j]) & mask
            for g in range(self.per_gram):
                h = (n - 2) * self.per_gram + g
                rows.append(mixed % self.ple_vocab[h] + self.ple_off[h])
        return rows

    def ple(self, X, il):
        e, hc, p = self.n_embd, self.hc, f'blk.{il}.'
        emb = self.w.rows('per_layer_token_embd.weight', self.ple_rows()).reshape(self.ple_heads * self.ple_dim)
        key = rms((self.w[p + 'ple_key.weight'] @ emb).reshape(hc, e), self.eps) * self.w[p + 'ple_norm_key.weight'].reshape(hc, e)
        query = rms(X, self.eps) * self.w[p + 'ple_norm_query.weight'].reshape(hc, e)
        s = (key * query).sum(-1) / math.sqrt(e)
        gate = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
        value = self.w[p + 'ple_value.weight'] @ emb
        gated = value[None, :] * gate[:, None]
        normalized = (rms(gated, self.eps) * self.w[p + 'ple_norm_conv.weight'].reshape(hc, e)).reshape(hc * e)
        hist = np.concatenate([self.ple_hist[il], normalized[None, :]], 0)  # (hist + 1, channels), oldest first
        self.ple_hist[il] = hist[1:]
        wk = self.w[p + 'ple_conv1d.weight']  # (channels, kernel)
        conv = sum(wk[:, k] * hist[-1 - (self.ple_k - 1 - k) * self.ngram] for k in range(self.ple_k))
        return X + gated + silu(conv).reshape(hc, e)

    # ---- GDN (Q:1212-1342)
    def gdn(self, x, il):
        p, kd, kh, vh = f'blk.{il}.', self.d_state, self.k_heads, self.v_heads
        qkvz = self.w[p + 'attn_qkv_gate.weight'] @ x
        n_z = kd * vh
        qkv, z = qkvz[:-n_z], qkvz[-n_z:]
        ba = self.w[p + 'ssm_beta_alpha.weight'] @ x
        beta = sigmoid(ba[:vh])
        g = softplus(ba[vh:] + self.w[p + 'ssm_dt.bias']) * self.w[p + 'ssm_a']
        window = np.concatenate([self.conv[il], qkv[None, :]], 0)  # (kernel, channels)
        self.conv[il] = window[1:]
        conv = silu((self.w[p + 'ssm_conv1d.weight'].T * window).sum(0))
        q = conv[:kh * kd].reshape(kh, kd)
        k = conv[kh * kd:2 * kh * kd].reshape(kh, kd)
        v = conv[2 * kh * kd:].reshape(vh, kd)
        l2 = lambda t: t / np.sqrt((t * t).sum(-1, keepdims=True) + self.eps)
        q, k = l2(q), l2(k)
        S = self.ssm[il]
        out = np.empty((vh, kd), np.float32)
        for h in range(vh):
            kk, qq = k[h % kh], q[h % kh]
            S[h] *= math.exp(g[h])
            delta = beta[h] * (v[h] - S[h].T @ kk)
            S[h] += np.outer(kk, delta)
            out[h] = (S[h].T @ qq) / math.sqrt(kd)
        y = rms(out, self.eps) * self.w[p + 'ssm_norm.weight'] * sigmoid(z.reshape(vh, kd))
        return self.w[p + 'ssm_out.weight'] @ y.reshape(vh * kd)

    # ---- full attention, dense (Q:1134-1210)
    def rope(self, x, pos):
        half = self.n_rot // 2
        theta = pos * self.rope_base ** (-np.arange(half, dtype=np.float64) * 2.0 / self.n_rot)
        c, s = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)
        out = x.copy()
        a, b = x[..., :half], x[..., half:self.n_rot]
        out[..., :half] = a * c - b * s
        out[..., half:self.n_rot] = a * s + b * c
        return out

    def attention(self, x, il, pos):
        p, d, nh, nkv = f'blk.{il}.', self.head_dim, self.n_head, self.n_head_kv
        qg = (self.w[p + 'attn_q.weight'] @ x).reshape(nh, 2, d)
        q, gate = qg[:, 0], qg[:, 1]
        k = (self.w[p + 'attn_k.weight'] @ x).reshape(nkv, d)
        v = (self.w[p + 'attn_v.weight'] @ x).reshape(nkv, d)
        q = self.rope(rms(q, self.eps) * self.w[p + 'attn_q_norm.weight'], pos)
        k = self.rope(rms(k, self.eps) * self.w[p + 'attn_k_norm.weight'], pos)
        ks, vs = self.kv[il]
        ks.append(k)
        vs.append(v)
        K, V = np.stack(ks, 1), np.stack(vs, 1)  # (nkv, T, d)
        out = np.empty((nh, d), np.float32)
        group = nh // nkv
        for h in range(nh):
            scores = K[h // group] @ q[h] / math.sqrt(d)
            prob = np.exp(scores - scores.max())
            out[h] = (prob / prob.sum()) @ V[h // group]
        return self.w[p + 'attn_output.weight'] @ (out * sigmoid(gate)).reshape(nh * d)

    # ---- MoE (Q:1344-1398, G:2409-2575)
    def moe(self, x, il):
        p = f'blk.{il}.'
        logits = self.w[p + 'ffn_gate_inp.weight'] @ x
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        top = np.argsort(-prob, kind='stable')[:self.n_exp_used]
        weights = prob[top] / max(prob[top].sum(), 6.103515625e-5)
        out = np.zeros_like(x)
        for e, wt in zip(top, weights):
            gate = self.w.expert(p + 'ffn_gate_exps.weight', e) @ x
            up = self.w.expert(p + 'ffn_up_exps.weight', e) @ x
            out += wt * (self.w.expert(p + 'ffn_down_exps.weight', e) @ (silu(gate) * up))
        shared = self.w[p + 'ffn_down_shexp.weight'] @ (silu(self.w[p + 'ffn_gate_shexp.weight'] @ x) *
                                                        (self.w[p + 'ffn_up_shexp.weight'] @ x))
        return out + shared * sigmoid(self.w[p + 'ffn_gate_inp_shexp.weight'] @ x)

    def step(self, token):
        pos = len(self.tokens)
        self.tokens.append(int(token))
        e = self.w.rows('token_embd.weight', [token])[0]
        X = np.repeat(e[None, :], self.hc, 0)
        for il in range(self.layers):
            p = f'blk.{il}.'
            if il in self.ple_layers:
                X = self.ple(X, il)
            a, inj = self.hc_mix(X, p + 'hc_attn_norm.weight', p + 'hc_attn_down_inject.weight', p + 'hc_attn_up.weight')
            y = self.gdn(a, il) if self.recurrent[il] else self.attention(a, il, pos)
            X = self.hc_combine(X, y, inj)
            f, inj = self.hc_mix(X, p + 'hc_ffn_norm.weight', p + 'hc_ffn_down_inject.weight', p + 'hc_ffn_up.weight')
            X = self.hc_combine(X, self.moe(f, il), inj)
        h, _ = self.hc_mix(X, 'output_hc_norm.weight', up='output_hc_up.weight', down='output_hc_down.weight')
        head = 'output.weight' if 'output.weight' in self.w else 'token_embd.weight'
        return self.w[head] @ h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--tokens', required=True, help='comma-separated token ids')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--json')
    args = ap.parse_args()
    ref = Qwen4Ref(args.model)
    tokens = [int(t) for t in args.tokens.split(',')]
    result = []
    for i, t in enumerate(tokens):
        start = time.time()
        logits = ref.step(t).astype(np.float64)
        lp = logits - logits.max()
        lp -= math.log(np.exp(lp).sum())
        top = np.argsort(-lp)[:args.top]
        result.append({'pos': i, 'token': t, 'top': [[int(j), float(lp[j])] for j in top]})
        print(f'pos {i} token {t} [{time.time() - start:.1f}s]: ' +
              ' '.join(f'{j}:{math.exp(lp[j]):.4f}' for j in top[:5]), flush=True)
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(result, f)


if __name__ == '__main__':
    main()
