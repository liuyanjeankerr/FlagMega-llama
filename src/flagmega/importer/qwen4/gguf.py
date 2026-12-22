# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (llama.cpp qwen4exp) text decode-1 and N-token prefill from GGUF.

Mirrors the Qwen3.5 MoE GGUF importer's reusable-decoder structure, adding the
hyper-connection (HC) stream wrapper, per-layer embeddings (PLE) and the Qwen4
GDN/attention numerics (sigmoid output gate, tiled value heads, add QK-norm,
direct GGUF RMSNorm gammas).  The mathematics follow scripts/arm_cpu/qwen4_ref.py.
"""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.ir import DType, F, Module, TupleType, effect, tensor_type, verify_module
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.ops.nn._ple_state import PleStateConfig
from flagmega.importer.qwen4.config import Qwen4Config

NATIVE_ENCODINGS = ("IQ4_XS", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q6_K", "Q8_0")


def rms_norm(value, weight, epsilon, *, name):
    """Qwen4 RMSNorm: the GGUF gamma is a direct multiplier (no HF ``1 + w``)."""
    wide = F.tensors.cast(value, 'float32')
    scale = F.tensors.cast(weight, 'float32')
    stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
    zero = F.builtin.splat_const(scale.type, 0.0)
    return F.nn.norm_apply(value, stats, scale, zero, axis=-1, epsilon=epsilon, use_mean=False,
                           round_before_scale=False, output_dtype='bfloat16', name=name)


@dataclass(frozen=True)
class Qwen4GgufConfig(Qwen4Config):

    @classmethod
    def parse(cls, source):
        # Native packed GGUF storage is the contract; strip the synthesized
        # quantization_config descriptor rather than rejecting it.
        stripped = {key: value for key, value in source.items() if key != "quantization_config"}
        return super().parse(stripped)


class Qwen4GgufImporter:
    """Import text inference only; vision, QSA long-context and MTP stay out of scope."""

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16,
                 fused_shared_expert=True, packed_experts=True, execution_phase="decode", num_tokens=1,
                 all_logits=False, ple_table_input=False, fused_hc_norm=False):
        if execution_phase not in ("decode", "prefill"):
            raise ImporterError("Qwen4 execution_phase must be decode or prefill; it is not inferred from state.")
        if type(num_tokens) is not int or num_tokens <= 0 or execution_phase == "decode" and num_tokens != 1:
            raise ImporterError("Token count must be a positive integer; decode requires exactly one token.")
        if layer is not None:
            raise ImporterError("Qwen4 imports the full model only; HC/PLE depend on the complete stream.")
        self.execution_phase = execution_phase
        self.num_tokens = num_tokens
        if all_logits and execution_phase != "prefill":
            raise ImporterError("all_logits applies to prefill programs.")
        self.all_logits = bool(all_logits)
        # ple_table_input: the 10.7 GiB n-gram table stays in the GGUF file (on NVMe) instead of the rdata
        # pool. The host gathers the call's rows (tokens x heads raw table rows) into the `ple_table_rows`
        # input and passes `ple_rows` as each row's index into that input (0..tokens*heads-1), so the
        # program's gather and decode of a row are unchanged and results stay bitwise those of the
        # rdata-resident table.
        self.ple_table_input = bool(ple_table_input)
        # fused_hc_norm (model+chip opt-in, default off): the hyper-connection escapee
        # chains collapse into single kernels -- hc_norm becomes one norm_apply whose
        # (hc, e) gamma is an end-aligned broadcast scale, and hc_combine's sigmoid ->
        # doubling -> broadcast-materialization -> multiply chain becomes one
        # nn.hc_gate_scale. Only the qwen4 importer emits these forms, and only builds
        # that pass the flag enable them.
        self.fused_hc_norm = bool(fused_hc_norm)
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.fused_shared_expert = bool(fused_shared_expert)
        self.packed_experts = bool(packed_experts)
        quant = self.checkpoint.config.get("quantization_config", {})
        if quant.get("quant_method") != "gguf":
            raise ImporterError("Native Qwen4 decode requires a GGUF checkpoint.")
        self.config = Qwen4GgufConfig.parse(self.checkpoint.config)
        self.revision = revision
        c = self.config
        self.layers = tuple(range(c.num_hidden_layers))
        counts = Counter(c.layer_types[i] for i in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1, counts['linear_attention']), c.num_key_heads,
                                                   c.num_value_heads, c.key_head_dim, c.gdn_value_head_dim,
                                                   c.conv_kernel_size, c.hidden_size)
        self.paged_config = PagedAttentionStateConfig(max(1, counts['full_attention']), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks)
        self.ple_config = PleStateConfig(max(1, len(c.ple_layers)), c.ple_channels, c.ple_history)

    # ---- weight contracts -------------------------------------------------
    def weight_shapes(self, kind):
        c = self.config
        h, e, i, shared = c.hidden_size, c.num_experts, c.intermediate_size, c.shared_intermediate_size
        hc, rank = c.hyper_connections, c.hyper_connection_rank
        result = {
            'hc_attn_norm.weight': (hc * h, ), 'hc_attn_down_inject.weight': (rank + hc, hc * h),
            'hc_attn_up.weight': (hc * h, rank), 'hc_ffn_norm.weight': (hc * h, ),
            'hc_ffn_down_inject.weight': (rank + hc, hc * h), 'hc_ffn_up.weight': (hc * h, rank),
            'ffn_gate_inp.weight': (e, h), 'ffn_gate_exps.weight': (e, i, h),
            'ffn_up_exps.weight': (e, i, h), 'ffn_down_exps.weight': (e, h, i),
            'ffn_gate_shexp.weight': (shared, h), 'ffn_up_shexp.weight': (shared, h),
            'ffn_down_shexp.weight': (h, shared), 'ffn_gate_inp_shexp.weight': (h, ),
        }
        if kind == 'linear_attention':
            result.update({
                'attn_qkv_gate.weight': (c.conv_dim + c.value_dim, h),
                'ssm_beta_alpha.weight': (2 * c.num_value_heads, h),
                'ssm_conv1d.weight': (c.conv_dim, c.conv_kernel_size),
                'ssm_dt.bias': (c.num_value_heads, ), 'ssm_a': (c.num_value_heads, ),
                'ssm_norm.weight': (c.key_head_dim, ), 'ssm_out.weight': (h, c.value_dim),
            })
        else:
            result.update({
                'attn_q.weight': (2 * c.query_size, h), 'attn_k.weight': (c.kv_size, h),
                'attn_v.weight': (c.kv_size, h), 'attn_q_norm.weight': (c.head_dim, ),
                'attn_k_norm.weight': (c.head_dim, ), 'attn_output.weight': (h, c.query_size),
            })
        return result

    def ple_weight_shapes(self):
        c = self.config
        h, hc = c.hidden_size, c.hyper_connections
        return {
            'ple_key.weight': (hc * h, h), 'ple_value.weight': (h, h),
            'ple_norm_key.weight': (hc * h, ), 'ple_norm_query.weight': (hc * h, ),
            'ple_norm_conv.weight': (hc * h, ), 'ple_conv1d.weight': (hc * h, c.ple_conv_kernel),
        }

    def info(self, key, shape):
        info = self.checkpoint.tensor_info(key)
        if info.shape != tuple(shape):
            raise ImporterError(f'Tensor {key!r} requires shape {tuple(shape)}, got {info.shape}.')
        if info.quant_type not in (None, *NATIVE_ENCODINGS):
            raise ImporterError(f'Unsupported GGUF encoding {info.quant_type!r} for {key!r}.')
        return info

    def _shared_gate_info(self, infos):
        """The F32 [h] sigmoid-gate vector imported as a BF16 [1, h] row."""
        key = 'ffn_gate_inp_shexp.weight'
        info = infos[key]
        if info.quant_type is not None:
            raise ImporterError('Qwen4 GGUF shared expert gate must stay unquantized.')
        return {**infos, key: replace(info, dtype=DType.BFLOAT16, shape=(1, self.config.hidden_size),
                                      data_offsets=None, physical_shape=None)}

    EXPERT_KEYS = ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight')
    PACKED_EXPERT_KEY = 'ffn_experts_packed'

    def _packed_expert_infos(self, infos):
        from flagmega.ir.ops.nn.quantized_moe_decode import packed_expert_layout
        c = self.config
        gate, up, down = (infos[key] for key in self.EXPERT_KEYS)
        shared = tuple(infos['ffn_' + part + '_shexp.weight'].quant_type for part in ('gate', 'up', 'down'))
        if (not self.packed_experts or not self.fused_shared_expert or None in shared or shared[0] != shared[1]
                or gate.quant_type is None or gate.quant_type != up.quant_type or down.quant_type is None):
            return infos
        *_, expert_bytes = packed_expert_layout(c.hidden_size, c.intermediate_size, gate.quant_type, down.quant_type)
        packed = replace(gate, key=self.PACKED_EXPERT_KEY, dtype=DType.UINT8, shape=(c.num_experts, expert_bytes),
                         data_offsets=None, quant_type=f'packed:{gate.quant_type}/{down.quant_type}',
                         physical_shape=(c.num_experts, expert_bytes))
        result = {key: info for key, info in infos.items() if key not in self.EXPERT_KEYS}
        result[self.PACKED_EXPERT_KEY] = packed
        return result

    def _split_rows(self, info, key, rows):
        """One contiguous row block of a packed projection, as a constant field."""
        width = info.shape[-1] if info.quant_type is None else info.physical_shape[-1]
        return replace(info, key=key, shape=(rows, self.config.hidden_size), data_offsets=None,
                       physical_shape=None if info.quant_type is None else (rows, width))

    def _split_qkv_gate_infos(self, infos):
        c = self.config
        info = infos['attn_qkv_gate.weight']
        result = {key: value for key, value in infos.items() if key != 'attn_qkv_gate.weight'}
        result['gdn_qkv.weight'] = self._split_rows(info, 'gdn_qkv.weight', c.conv_dim)
        result['gdn_z.weight'] = self._split_rows(info, 'gdn_z.weight', c.value_dim)
        return result

    def _split_beta_alpha_infos(self, infos):
        c = self.config
        info = infos['ssm_beta_alpha.weight']
        result = {key: value for key, value in infos.items() if key != 'ssm_beta_alpha.weight'}
        result['gdn_b.weight'] = self._split_rows(info, 'gdn_b.weight', c.num_value_heads)
        result['gdn_a.weight'] = self._split_rows(info, 'gdn_a.weight', c.num_value_heads)
        return result

    def _split_query_gate_infos(self, infos):
        c = self.config
        info = infos['attn_q.weight']
        result = {key: value for key, value in infos.items() if key != 'attn_q.weight'}
        result['attn_q_proj.weight'] = self._split_rows(info, 'attn_q_proj.weight', c.query_size)
        result['attn_gate_proj.weight'] = self._split_rows(info, 'attn_gate_proj.weight', c.query_size)
        return result

    def _conv1d_info(self, infos):
        info = infos['ssm_conv1d.weight']
        return {**infos, 'ssm_conv1d.weight': replace(info, shape=(self.config.conv_dim, 1,
                                                                   self.config.conv_kernel_size))}

    def _decoder_infos(self, kind, infos):
        infos = self._shared_gate_info(infos)
        infos = self._packed_expert_infos(infos)
        if kind == 'linear_attention':
            infos = self._split_qkv_gate_infos(infos)
            infos = self._split_beta_alpha_infos(infos)
            infos = self._conv1d_info(infos)
        else:
            infos = self._split_query_gate_infos(infos)
        return infos

    # ---- graph ------------------------------------------------------------
    def import_module(self):
        importer, c = self, self.config
        tokens = self.num_tokens
        hc, e = c.hyper_connections, c.hidden_size
        rank = c.hyper_connection_rank

        class Graph(Module):

            def weight_at(self, key, shape, *, group=None):
                info = importer.info(key, shape)
                return self.weight(key, info.storage_type, key=key, source=info.source, id='w_' + key.replace('.', '_'),
                                   metadata={} if group is None else {'rdata_group': group})

            def project(self, value, weights, infos, key, *, name, output_dtype=None):
                encoding = infos[key].quant_type
                if encoding is None:
                    return F.math.matmul(value, weights[key], transpose_b=True, output_data_type=output_dtype,
                                         name=name)
                n, k = infos[key].shape
                scale = F.builtin.splat_const(tensor_type('float32', ((n + 127) // 128, (k + 127) // 128)), 1.0)
                return F.math.block_scaled_matmul(value, weights[key], scale, weight_block_n=128, weight_block_k=128,
                                                  weight_encoding=encoding, output_data_type=output_dtype, name=name)

            def runtime_splat(self, target_type, scalar, *, name):
                # A scalar splat shaped like a runtime value would be frozen at token size (prefill 512x
                # decode), breaking the shared rdata pool. Freeze a unit splat once and broadcast at runtime.
                shape = tuple(d.fixed_value for d in target_type.shape)
                unit = tensor_type(target_type.dtype, (1, ) * len(shape))
                const = F.builtin.splat_const(unit, scalar, name=name + '_const')
                return F.tensors.broadcast_to(const, shape=shape, name=name + '_bcast',
                                              metadata={'runtime_only': True})

            def hc_norm(self, value, weight, *, name):
                """Per-stream RMSNorm over the last axis with a (hc, e) gamma."""
                wide = F.tensors.cast(value, 'float32')
                stats = F.nn.norm_stats(wide, axis=-1, use_mean=False, name=name + '_stats')
                if importer.fused_hc_norm:
                    # Gamma enters as a (hc, e) parameter end-aligned on the value shape: it
                    # freezes in rdata at (hc, e) for every token count (decode and prefill
                    # share one pool) and the broadcast runs inside the norm-apply kernel
                    # instead of a materialized runtime copy. round_before_scale keeps the
                    # bf16 rounding boundary of the norm -> mul -> cast chain, so values are
                    # bit-for-bit unchanged.
                    gamma = F.tensors.cast(F.tensors.reshape(weight, (hc, e)), 'float32')
                    zero = F.builtin.splat_const(tensor_type('float32', (e, )), 0.0)
                    return F.nn.norm_apply(value, stats, gamma, zero, axis=-1, epsilon=c.epsilon,
                                           use_mean=False, round_before_scale=True,
                                           output_dtype='bfloat16', wider_parameters=True,
                                           name=name + '_norm')
                ones = F.builtin.splat_const(tensor_type('float32', (e, )), 1.0)
                zero = F.builtin.splat_const(tensor_type('float32', (e, )), 0.0)
                normalized = F.nn.norm_apply(value, stats, ones, zero, axis=-1, epsilon=c.epsilon, use_mean=False,
                                             round_before_scale=False, output_dtype='float32', name=name + '_norm')
                gamma = F.tensors.cast(F.tensors.reshape(weight, (hc, e)), 'float32')
                # runtime_only: freeze gamma once at (hc, e) and broadcast at runtime, so the rdata image
                # is token-count independent and decode/prefill share one pool in the ggml-flagos provider.
                gamma = F.tensors.broadcast_to(gamma, shape=(tokens, hc, e), name=name + '_gamma',
                                               metadata={'runtime_only': True})
                scaled = F.math.mul(normalized, gamma, name=name + '_scaled')
                return F.tensors.cast(scaled, 'bfloat16', name=name + '_bf16')

            def hc_mix(self, streams, norm_w, weights, infos, down_key, up_key, *, with_inject, name):
                xn = self.hc_norm(streams, norm_w, name=name + '_norm')
                flat = F.tensors.reshape(xn, (tokens, hc * e), name=name + '_flat')
                li = self.project(flat, weights, infos, down_key, name=name + '_down')
                li = F.math.mul(li, self.runtime_splat(li.type, 1.0 / hc, name=name + '_down_scale'), name=name + '_down_scale')
                if with_inject:
                    lo = F.tensors.slice(li, starts=(0, ), ends=(rank, ), axes=(1, ), name=name + '_lo')
                    inject = F.tensors.slice(li, starts=(rank, ), ends=(rank + hc, ), axes=(1, ), name=name + '_inject')
                else:
                    lo, inject = li, None
                gate = self.project(F.math.silu(lo, name=name + '_silu'), weights, infos, up_key, name=name + '_up')
                gate = F.tensors.reshape(gate, (tokens, hc, e), name=name + '_gate_rows')
                mixed = F.math.mul(xn, F.math.sigmoid(gate, name=name + '_sigmoid'), name=name + '_gated')
                mixed = F.math.reduce_sum(mixed, axes=(1, ), keep_dims=False, name=name + '_sum')
                mixed = F.math.mul(mixed, self.runtime_splat(mixed.type, 1.0 / hc, name=name + '_scale'), name=name + '_scale')
                return mixed, inject

            def hc_combine(self, streams, value, inject, *, name):
                if importer.fused_hc_norm and inject is not None:
                    # One kernel reads the (tokens, hc) inject and (tokens, e) value and
                    # broadcasts in-kernel: sigmoid -> doubling -> gated outer product.
                    # It reproduces the sigmoid/doubling/broadcast-materialization/
                    # multiply chain bit for bit (three bf16 rounding boundaries).
                    scaled = F.nn.hc_gate_scale(inject, value, gate_multiplier=2.0,
                                                name=name + '_scaled')
                    return F.math.add(streams, scaled, name=name + '_combine')
                value_b = F.tensors.broadcast_to(F.tensors.reshape(value, (tokens, 1, e)), shape=(tokens, hc, e),
                                                 name=name + '_value')
                if inject is None:
                    return F.math.add(streams, value_b, name=name + '_combine')
                signal = F.math.mul(F.math.sigmoid(inject, name=name + '_sigmoid'),
                                    self.runtime_splat(inject.type, 2.0, name=name + '_double'), name=name + '_double')
                signal_b = F.tensors.broadcast_to(F.tensors.reshape(signal, (tokens, hc, 1)), shape=(tokens, hc, e),
                                                  name=name + '_inject')
                return F.math.add(streams, F.math.mul(signal_b, value_b, name=name + '_scaled'), name=name + '_combine')

            def ple_module(self, streams, ple_emb, state_view, weights, infos, *, name):
                key_proj = self.project(ple_emb, weights, infos, 'ple_key.weight', name=name + '_key')
                key = self.hc_norm(F.tensors.reshape(key_proj, (tokens, hc, e)), weights['ple_norm_key.weight'],
                                   name=name + '_key_norm')
                query = self.hc_norm(streams, weights['ple_norm_query.weight'], name=name + '_query_norm')
                dot = F.math.reduce_sum(F.math.mul(key, query, name=name + '_dot'), axes=(-1, ), keep_dims=False,
                                        name=name + '_sum')
                dot = F.math.mul(dot, self.runtime_splat(dot.type, e ** -0.5, name=name + '_scale'), name=name + '_scale')
                gate = F.nn.ple_gate(dot, floor_epsilon=1e-6, name=name + '_gate')
                value = self.project(ple_emb, weights, infos, 'ple_value.weight', name=name + '_value')
                value_b = F.tensors.broadcast_to(F.tensors.reshape(value, (tokens, 1, e)), shape=(tokens, hc, e),
                                                 name=name + '_value_b')
                gate_b = F.tensors.broadcast_to(F.tensors.reshape(gate, (tokens, hc, 1)), shape=(tokens, hc, e),
                                                name=name + '_gate_b')
                gated = F.math.mul(value_b, gate_b, name=name + '_gated')
                normalized = self.hc_norm(gated, weights['ple_norm_conv.weight'], name=name + '_conv_norm')
                flat = F.tensors.reshape(normalized, (tokens, hc * e), name=name + '_flat')
                conv_w = F.tensors.cast(F.tensors.reshape(weights['ple_conv1d.weight'], (hc * e, 1, c.ple_conv_kernel)),
                                        'float32', name=name + '_conv_weight')
                conv = F.nn.ple_convolution(flat, state_view, conv_w, conv_kernel_size=c.ple_conv_kernel,
                                            dilation=c.ple_ngram_size, name=name + '_conv')
                convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + '_conv_out')
                convolved = F.tensors.reshape(convolved, (tokens, hc, e), name=name + '_conv_rows')
                residual = F.math.add(streams, gated, name=name + '_residual')
                return F.math.add(residual, convolved, name=name + '_out'), updated

            def linear_attention(self, value, state, layer_id, weights, infos, name):
                view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + '_state_view')
                qkv = self.project(value, weights, infos, 'gdn_qkv.weight', name=name + '_qkv')
                conv = F.nn.gated_delta_net_convolution(qkv, view, weights['ssm_conv1d.weight'],
                                                        conv_kernel_size=c.conv_kernel_size, name=name + '_convolution')
                convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + '_conv')
                encodings = {
                    part + '_weight_encoding': infos['gdn_' + part + '.weight'].quant_type
                    for part in ('b', 'a') if infos['gdn_' + part + '.weight'].quant_type is not None
                }
                recurrent = F.nn.gated_delta_net_recurrent_core(
                    updated, convolved, self.project(value, weights, infos, 'gdn_z.weight', name=name + '_z'), value,
                    weights['gdn_b.weight'], weights['gdn_a.weight'], weights['ssm_a'], weights['ssm_dt.bias'],
                    weights['ssm_norm.weight'], num_key_heads=c.num_key_heads, num_value_heads=c.num_value_heads,
                    key_head_dim=c.key_head_dim, value_head_dim=c.gdn_value_head_dim, epsilon=c.epsilon,
                    qk_norm_mode='add', qk_norm_epsilon=1e-6, value_head_order='tiled', output_gate_mode='sigmoid',
                    **encodings, name=name + '_recurrent')
                return self.project(F.tensors.get_item(recurrent, 0), weights, infos, 'ssm_out.weight',
                                    name=name + '_out_proj'), state

            def full_attention(self, value, state, layer_id, advance, cosine, sine, weights, infos, name):
                p = lambda key: self.project(value, weights, infos, key, name=name + '_' + key)
                query = F.tensors.reshape(p('attn_q_proj.weight'), (tokens, c.num_attention_heads, c.head_dim))
                gate = F.tensors.reshape(p('attn_gate_proj.weight'), (tokens, c.num_attention_heads, c.head_dim))
                key, val = (F.tensors.reshape(p(part), (tokens, c.num_key_value_heads, c.head_dim))
                            for part in ('attn_k.weight', 'attn_v.weight'))
                query = rms_norm(query, weights['attn_q_norm.weight'], c.epsilon, name=name + '_q_norm')
                key = rms_norm(key, weights['attn_k_norm.weight'], c.epsilon, name=name + '_k_norm')
                query, key = (F.nn.rope(x, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_' + part + '_rope')
                              for part, x in (('q', query), ('k', key)))
                packed_q, packed_k, packed_v = (F.tensors.pack(x, 8, axis=-1) for x in (query, key, val))
                no_advance = F.builtin.scalar_const(tensor_type('bool', ()), False)
                layout = ('seq', 'head', 'dim')
                state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind='key',
                                                             layout=layout)
                state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind='value',
                                                             layout=layout)
                attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim ** -0.5, layout=layout,
                                                hidden_size=c.query_size)
                gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
                return self.project(F.tensors.reshape(gated, (tokens, c.query_size)), weights, infos,
                                    'attn_output.weight', name=name + '_attention_output'), state

            def moe(self, value, weights, infos, name):
                if infos['ffn_gate_inp.weight'].quant_type is not None:
                    raise ImporterError('Qwen4 GGUF router must stay unquantized.')
                gate_key, up_key, down_key = 'ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight'
                shared_encodings = tuple(infos[key].quant_type for key in (gate_key, up_key, down_key))
                packed_key = importer.PACKED_EXPERT_KEY
                if packed_key in infos:
                    expert_encoding, down_encoding = infos[packed_key].quant_type.split(':', 1)[1].split('/')
                    return F.nn.quantized_moe_packed_shared_decode(
                        value, weights['ffn_gate_inp.weight'], weights[packed_key], weights[gate_key],
                        weights[up_key], weights[down_key], weights['ffn_gate_inp_shexp.weight'],
                        top_k=c.num_experts_per_tok, intermediate_size=c.intermediate_size,
                        gate_weight_encoding=expert_encoding, up_weight_encoding=expert_encoding,
                        down_weight_encoding=down_encoding, shared_gate_weight_encoding=shared_encodings[0],
                        shared_up_weight_encoding=shared_encodings[1], shared_down_weight_encoding=shared_encodings[2],
                        name=name + '_moe_output')
                if (importer.fused_shared_expert and None not in shared_encodings
                        and shared_encodings[0] == shared_encodings[1]):
                    return F.nn.quantized_moe_shared_decode(
                        value, weights['ffn_gate_inp.weight'], weights['ffn_gate_exps.weight'],
                        weights['ffn_up_exps.weight'], weights['ffn_down_exps.weight'], weights[gate_key],
                        weights[up_key], weights[down_key], weights['ffn_gate_inp_shexp.weight'],
                        top_k=c.num_experts_per_tok,
                        gate_weight_encoding=infos['ffn_gate_exps.weight'].quant_type,
                        up_weight_encoding=infos['ffn_up_exps.weight'].quant_type,
                        down_weight_encoding=infos['ffn_down_exps.weight'].quant_type,
                        shared_gate_weight_encoding=shared_encodings[0], shared_up_weight_encoding=shared_encodings[1],
                        shared_down_weight_encoding=shared_encodings[2], name=name + '_moe_output')
                routed = F.nn.quantized_moe_decode(
                    value, weights['ffn_gate_inp.weight'], weights['ffn_gate_exps.weight'],
                    weights['ffn_up_exps.weight'], weights['ffn_down_exps.weight'], top_k=c.num_experts_per_tok,
                    gate_weight_encoding=infos['ffn_gate_exps.weight'].quant_type,
                    up_weight_encoding=infos['ffn_up_exps.weight'].quant_type,
                    down_weight_encoding=infos['ffn_down_exps.weight'].quant_type, name=name + '_routed_experts')
                if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
                    scale = F.builtin.splat_const(
                        tensor_type('float32', ((c.shared_intermediate_size + 127) // 128,
                                                (c.hidden_size + 127) // 128)), 1.0)
                    shared = F.nn.matmul_glu(value, weights[gate_key], weights[up_key], scale, scale,
                                             activation='silu', weight_block_n=128, weight_block_k=128,
                                             gate_weight_encoding=infos[gate_key].quant_type,
                                             up_weight_encoding=infos[up_key].quant_type, name=name + '_shared_gate_up')
                else:
                    gate = self.project(value, weights, infos, gate_key, name=name + '_shared_gate')
                    up = self.project(value, weights, infos, up_key, name=name + '_shared_up')
                    shared = F.math.mul(F.math.mul(gate, F.math.sigmoid(gate)), up)
                gate_signal = F.math.matmul(value, weights['ffn_gate_inp_shexp.weight'], transpose_b=True,
                                            name=name + '_shared_gate_signal')
                shared_gate = F.tensors.broadcast_to(F.math.sigmoid(gate_signal),
                                                     shape=(tokens, c.shared_intermediate_size))
                shared = F.math.mul(shared, shared_gate, name=name + '_shared_gated')
                shared = self.project(shared, weights, infos, down_key, name=name + '_shared_down')
                return F.math.add(routed, shared, name=name + '_moe_output')

            def decoder(self, kind, infos, state_type, rotary_type, index):
                phase = 'decode' if importer.execution_phase == 'decode' else 'prefill'
                name = phase + '_' + ('linear' if kind == 'linear_attention' else 'attention') + '_' + str(index)
                params = []

                def parameter(key, value_type):
                    node = self.input(key, value_type, id=name + '_' + key.replace('.', '_'),
                                      metadata={'function_parameter': name})
                    params.append(node)
                    return node

                streams = parameter('hidden', tensor_type('bfloat16', (tokens, hc, e)))
                state = parameter('state', state_type)
                layer_id = parameter('layer_id', tensor_type('int32', ()))
                if kind == 'full_attention':
                    advance = parameter('advance_sequence', tensor_type('bool', ()))
                    cosine, sine = (parameter(k, rotary_type) for k in ('rotary_cos', 'rotary_sin'))
                weights = {key: parameter(key, info.storage_type) for key, info in infos.items()}
                mixed, inject = self.hc_mix(streams, weights['hc_attn_norm.weight'], weights, infos,
                                            'hc_attn_down_inject.weight', 'hc_attn_up.weight',
                                            with_inject=True, name=name + '_hc_attn')
                if kind == 'linear_attention':
                    attention, updated = self.linear_attention(mixed, state, layer_id, weights, infos, name)
                else:
                    attention, updated = self.full_attention(mixed, state, layer_id, advance, cosine, sine,
                                                             weights, infos, name)
                streams = self.hc_combine(streams, attention, inject, name=name + '_attn_combine')
                mixed, inject = self.hc_mix(streams, weights['hc_ffn_norm.weight'], weights, infos,
                                            'hc_ffn_down_inject.weight', 'hc_ffn_up.weight',
                                            with_inject=True, name=name + '_hc_ffn')
                mlp = self.moe(mixed, weights, infos, name)
                output = self.hc_combine(streams, mlp, inject, name=name + '_ffn_combine')
                self.function(name, params, (output, updated),
                              attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
                return name, tuple(infos)

            def layer_weights(self, layer, kind, keys, raw_infos):
                prefix = f'blk.{layer}.'
                shapes = importer.weight_shapes(kind)
                raw = {key: self.weight_at(prefix + key, shapes[key]) for key in shapes}
                qg_rows = None
                if kind == 'full_attention':
                    info = raw_infos['attn_q.weight']
                    width = info.shape[-1] if info.quant_type is None else info.physical_shape[-1]
                    qg_rows = F.tensors.reshape(raw['attn_q.weight'],
                                                (c.num_attention_heads, 2, c.head_dim, width),
                                                name=f'layer_{layer}_query_gate_rows')
                weights = {}
                for key in keys:
                    if key in ('gdn_qkv.weight', 'gdn_z.weight'):
                        packed = raw['attn_qkv_gate.weight']
                        begin, end = ((0, c.conv_dim) if key == 'gdn_qkv.weight'
                                      else (c.conv_dim, c.conv_dim + c.value_dim))
                        weights[key] = F.tensors.slice(packed, starts=(begin, ), ends=(end, ), axes=(0, ),
                                                       name=f'layer_{layer}_{key}')
                    elif key in ('gdn_b.weight', 'gdn_a.weight'):
                        packed = raw['ssm_beta_alpha.weight']
                        begin, end = ((0, c.num_value_heads) if key == 'gdn_b.weight'
                                      else (c.num_value_heads, 2 * c.num_value_heads))
                        weights[key] = F.tensors.slice(packed, starts=(begin, ), ends=(end, ), axes=(0, ),
                                                       name=f'layer_{layer}_{key}')
                    elif key in ('attn_q_proj.weight', 'attn_gate_proj.weight'):
                        width = qg_rows.type.shape[-1].fixed_value
                        index = 0 if key == 'attn_q_proj.weight' else 1
                        weights[key] = F.tensors.reshape(
                            F.tensors.slice(qg_rows, starts=(index, ), ends=(index + 1, ), axes=(1, )),
                            (c.query_size, width), name=f'layer_{layer}_{key}')
                    elif key == 'ssm_conv1d.weight':
                        weights[key] = F.tensors.reshape(raw[key], (c.conv_dim, 1, c.conv_kernel_size),
                                                         name=f'layer_{layer}_conv1d_rows')
                    elif key == 'ffn_gate_inp_shexp.weight':
                        weights[key] = F.tensors.cast(F.tensors.reshape(raw[key], (1, c.hidden_size)), 'bfloat16',
                                                      name=f'layer_{layer}_shared_gate_row')
                    elif key == importer.PACKED_EXPERT_KEY:
                        gate_bank, up_bank, down_bank = (raw[k] for k in importer.EXPERT_KEYS)
                        experts, rows, row_bytes = (d.fixed_value for d in gate_bank.type.shape)
                        pair = F.tensors.concat(
                            *(F.tensors.reshape(bank, (experts, rows, 1, row_bytes),
                                                name=f'layer_{layer}_expert_{part}_rows')
                              for part, bank in (('gate', gate_bank), ('up', up_bank))),
                            axis=2, name=f'layer_{layer}_expert_gate_up_pairs')
                        down_rows, down_bytes = (d.fixed_value for d in down_bank.type.shape[1:])
                        weights[key] = F.tensors.concat(
                            F.tensors.reshape(pair, (experts, rows * 2 * row_bytes),
                                              name=f'layer_{layer}_expert_gate_up_block'),
                            F.tensors.reshape(down_bank, (experts, down_rows * down_bytes),
                                              name=f'layer_{layer}_expert_down_block'),
                            axis=1, name=f'layer_{layer}_expert_bank')
                    else:
                        weights[key] = raw[key]
                return weights

            def forward(self):
                ids = self.input('input_ids', tensor_type('int32', (tokens, )), id='input_ids')
                ple_rows = self.input('ple_rows', tensor_type('int32', (tokens, c.ple_heads)), id='ple_rows')
                ple_table_rows = None
                if c.ple_layers and importer.ple_table_input:
                    storage = importer.info('per_layer_token_embd.weight',
                                            (c.ple_table_rows, c.ple_head_dim)).storage_type
                    ple_table_rows = self.input(
                        'ple_table_rows', tensor_type(storage.dtype, (tokens * c.ple_heads, *storage.shape[1:])),
                        id='ple_table_rows')
                entry_gdn = gdn = self.input('gated_delta_net_state', importer.gdn_config.ref_type, id='gdn_state')
                entry_paged = paged = self.input('paged_attention_state', importer.paged_config.ref_type,
                                                 id='paged_state')
                entry_ple = ple = self.input('qwen4_ple_state', importer.ple_config.ref_type, id='ple_state')
                emb_key = 'token_embd.weight'
                emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
                embedding = self.weight_at(emb_key, emb_info.shape)
                attrs = {} if emb_info.quant_type is None else {'weight_encoding': emb_info.quant_type}
                hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, **attrs, name='token_embedding')
                streams = F.tensors.broadcast_to(F.tensors.reshape(hidden, (tokens, 1, e)), shape=(tokens, hc, e),
                                                 name='hc_streams')
                ple_emb = None
                if c.ple_layers:
                    table_key = 'per_layer_token_embd.weight'
                    table_info = importer.info(table_key, (c.ple_table_rows, c.ple_head_dim))
                    table = ple_table_rows if ple_table_rows is not None else self.weight_at(table_key,
                                                                                             table_info.shape)
                    table_attrs = {} if table_info.quant_type is None else {'weight_encoding': table_info.quant_type}
                    flat_rows = F.tensors.reshape(ple_rows, (tokens * c.ple_heads, ), name='ple_rows_flat')
                    gathered = F.nn.embedding(flat_rows, table, **table_attrs, name='ple_embedding')
                    ple_emb = F.tensors.reshape(gathered, (tokens, c.ple_heads * c.ple_head_dim),
                                                name='ple_embedding_rows')
                positions = F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                                  name='position_embeddings')
                cosine, sine = F.tensors.get_items(positions, 0, 1, name_prefix='main_rotary')
                counts = Counter(c.layer_types[i] for i in importer.layers)
                indices, decoders = Counter(), {}
                ple_local = 0
                for layer in importer.layers:
                    kind = c.layer_types[layer]
                    prefix = f'blk.{layer}.'
                    if layer in c.ple_layers:
                        shapes = importer.ple_weight_shapes()
                        ple_infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
                        ple_weights = {key: self.weight_at(prefix + key, shapes[key]) for key in shapes}
                        view = F.nn.ple_state_slice(ple, F.builtin.scalar_const(tensor_type('int32', ()), ple_local),
                                                    name=f'layer_{layer}_ple_state_view')
                        streams, _ = self.ple_module(streams, ple_emb, view, ple_weights, ple_infos,
                                                     name=f'layer_{layer}_ple')
                        ple_local += 1
                    shapes = importer.weight_shapes(kind)
                    raw_infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
                    infos = importer._decoder_infos(kind, raw_infos)
                    signature = (kind, tuple((key, str(info.storage_type), info.quant_type)
                                             for key, info in infos.items()))
                    state = gdn if kind == 'linear_attention' else paged
                    if signature not in decoders:
                        decoders[signature] = self.decoder(kind, infos, state.type, cosine.type, len(decoders))
                    name, keys = decoders[signature]
                    local_layer = indices[kind]
                    indices[kind] += 1
                    weights = self.layer_weights(layer, kind, keys, raw_infos)
                    args = [streams, state, F.builtin.scalar_const(tensor_type('int32', ()), local_layer)]
                    if kind == 'full_attention':
                        advance = F.builtin.scalar_const(tensor_type('bool', ()), indices[kind] == counts[kind])
                        args.extend((advance, cosine, sine))
                    args.extend(weights[key] for key in keys)
                    call = F.builtin.call(
                        *args, callee=name, result_type=TupleType((streams.type, state.type)), effect=effect(
                            'read_write',
                            'gated_delta_net_state' if kind == 'linear_attention' else 'paged_attention_kv_cache'),
                        name=f'layer_{layer}_call', metadata={'layer_index': layer, 'state_layer_index': local_layer})
                    streams, updated = F.tensors.get_items(call, 0, 1, name_prefix=f'layer_{layer}')
                    if kind == 'linear_attention':
                        gdn = updated
                    else:
                        paged = updated
                out_norm = self.weight_at('output_hc_norm.weight', (hc * e, ))
                out_shapes = {'output_hc_down.weight': (rank, hc * e), 'output_hc_up.weight': (hc * e, rank)}
                out_weights = {key: self.weight_at(key, shape) for key, shape in out_shapes.items()}
                out_infos = {key: importer.info(key, shape) for key, shape in out_shapes.items()}
                hidden, _ = self.hc_mix(streams, out_norm, out_weights, out_infos, 'output_hc_down.weight',
                                        'output_hc_up.weight', with_inject=False, name='output_hc')
                if importer.execution_phase == 'prefill' and tokens > 1 and not importer.all_logits:
                    hidden = F.tensors.slice(hidden, starts=(tokens - 1, ), ends=(tokens, ), axes=(0, ),
                                             name='prefill_last_hidden')
                lm_key = 'output.weight' if 'output.weight' in importer.checkpoint.keys else emb_key
                lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
                head = embedding if lm_key == emb_key else self.weight_at(lm_key, lm_info.shape)
                logits = self.project(hidden, {lm_key: head}, {lm_key: lm_info}, lm_key, name='logits',
                                      output_dtype='float32')
                last = logits
                if importer.all_logits and tokens > 1:
                    last = F.tensors.slice(logits, starts=(tokens - 1, ), ends=(tokens, ), axes=(0, ),
                                           name='prefill_last_logits')
                token = F.nn.greedy_sample(last, name='next_token')
                inputs = (ids, ple_rows) + ((ple_table_rows, ) if ple_table_rows is not None else ())
                self.function('main', (*inputs, entry_gdn, entry_paged, entry_ple), (logits, token, gdn, paged, ple))

        metadata = {
            'architecture': 'Qwen4ForConditionalGeneration', 'model_type': 'qwen4',
            'mode': 'decode-1' if self.execution_phase == 'decode' else 'prefill',
            'execution_phase': self.execution_phase, 'tokens_per_call': self.num_tokens, 'all_logits': self.all_logits,
            'ple_table': 'input' if self.ple_table_input else 'rdata',
            'scope': 'text-decoder', 'revision': self.revision, 'num_hidden_layers': len(self.layers),
            'source_num_hidden_layers': c.num_hidden_layers, 'imported_layer_indices': self.layers,
            'layer_types': tuple(c.layer_types[i] for i in self.layers), 'hidden_size': c.hidden_size,
            'vocab_size': c.vocab_size, 'num_experts': c.num_experts, 'num_experts_per_tok': c.num_experts_per_tok,
            'intermediate_size': c.intermediate_size, 'shared_intermediate_size': c.shared_intermediate_size,
            'hyper_connections': hc, 'hyper_connection_rank': rank, 'ple_layers': c.ple_layers,
            'numerical_contract': 'nncase',
        }
        graph = Graph(dialect='high_level', stage='imported', entry='main', metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata['architecture'], revision=self.revision))


__all__ = ["Qwen4GgufConfig", "Qwen4GgufImporter"]