# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 MoE text decode-1 and N-token prefill with native packed GGUF expert banks."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.core.source import attach_import_source_locations
from flagmega.ir import DType, F, Module, TupleType, effect, tensor_type, verify_module
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.importer.models.qwen3_5.decoder import rms_norm
from flagmega.importer.models.qwen3_5.config import Qwen35MoeConfig

NATIVE_ENCODINGS = ("IQ4_XS", "Q4_K", "Q4_0", "Q4_1", "Q5_0", "Q6_K", "Q8_0")


def linear(value, weight, *, name=None, output_dtype=None):
    return F.math.matmul(value, weight, transpose_b=True, output_data_type=output_dtype, name=name)


@dataclass(frozen=True)
class Qwen35MoeGgufConfig(Qwen35MoeConfig):

    @classmethod
    def parse(cls, source):
        # The GGUF source synthesizes a quantization_config descriptor; native
        # packed storage is the contract here, not a rejection reason.
        stripped = {key: value for key, value in source.items() if key != "quantization_config"}
        return super().parse(stripped)


class Qwen35MoeGgufImporter:
    """Import text inference only; vision and speculative MTP stay out of scope."""

    def __init__(self, checkpoint, *, layer=None, revision=None, block_size=256, num_blocks=16,
                 fused_shared_expert=True, packed_experts=True, execution_phase="decode", num_tokens=1,
                 all_logits=False):
        if execution_phase not in ("decode", "prefill"):
            raise ImporterError("Qwen3.5 MoE execution_phase must be decode or prefill; it is not inferred from state.")
        if type(num_tokens) is not int or num_tokens <= 0 or execution_phase == "decode" and num_tokens != 1:
            raise ImporterError("Token count must be a positive integer; decode requires exactly one token.")
        # prefill: num_tokens rows per call, written to the caches at the sequence's next positions; the logits are
        # the last row's (the next token after the chunk)
        self.execution_phase = execution_phase
        self.num_tokens = num_tokens
        # prefill only: the logits of every row (perplexity / KL-divergence scoring), not only the last row's
        if all_logits and execution_phase != "prefill":
            raise ImporterError("all_logits applies to prefill programs.")
        self.all_logits = bool(all_logits)
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        # False keeps the shared expert as separate graph ops (A/B baseline).
        self.fused_shared_expert = bool(fused_shared_expert)
        # False keeps the three GGUF expert banks (A/B baseline for packing).
        self.packed_experts = bool(packed_experts)
        quant = self.checkpoint.config.get("quantization_config", {})
        if quant.get("quant_method") != "gguf":
            raise ImporterError("Native Qwen3.5 MoE decode requires a GGUF checkpoint.")
        self.config = Qwen35MoeGgufConfig.parse(self.checkpoint.config)
        self.revision = revision
        c = self.config
        if layer is not None and (isinstance(layer, bool) or not isinstance(layer, int)
                                  or not 0 <= layer < c.num_hidden_layers):
            raise ImporterError("Qwen3.5 MoE requested layer is out of range.")
        self.layers = tuple(range(c.num_hidden_layers)) if layer is None else (layer, )
        prefixes = [p for p in ('model.language_model.', 'model.') if p + 'embed_tokens.weight' in self.checkpoint.keys]
        if len(prefixes) != 1:
            raise ImporterError('Qwen3.5 MoE checkpoint requires an unambiguous embedding namespace.')
        self.model_prefix = prefixes[0]
        counts = Counter(c.layer_types[i] for i in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(max(1,
                                                       counts['linear_attention']), c.num_key_heads, c.num_value_heads,
                                                   c.key_head_dim, c.value_head_dim, c.conv_kernel_size, c.hidden_size)
        self.paged_config = PagedAttentionStateConfig(max(1, counts['full_attention']), c.num_key_value_heads,
                                                      c.head_dim, block_size=block_size, num_blocks=num_blocks)

    def weight_shapes(self, kind):
        h, e, i, shared = self.config.hidden_size, self.config.num_experts, self.config.intermediate_size, \
            self.config.shared_intermediate_size
        result = {
            'input_layernorm.weight': (h, ), 'post_attention_layernorm.weight': (h, ),
            'mlp.gate.weight': (e, h), 'mlp.experts.gate_proj.weight': (e, i, h),
            'mlp.experts.up_proj.weight': (e, i, h), 'mlp.experts.down_proj.weight': (e, h, i),
            'mlp.shared_expert.gate_proj.weight': (shared, h), 'mlp.shared_expert.up_proj.weight': (shared, h),
            'mlp.shared_expert.down_proj.weight': (h, shared), 'mlp.shared_expert_gate.weight': (h, )
        }
        if kind == 'linear_attention':
            result.update({
                'linear_attn.in_proj_qkv.weight': (self.config.conv_dim, h), 'linear_attn.in_proj_z.weight':
                (self.config.value_dim, h), 'linear_attn.in_proj_b.weight': (self.config.num_value_heads,
                                                                              h), 'linear_attn.in_proj_a.weight':
                (self.config.num_value_heads, h), 'linear_attn.conv1d.weight': (self.config.conv_dim, 1,
                                                                                self.config.conv_kernel_size),
                'linear_attn.A_log': (self.config.num_value_heads, ), 'linear_attn.dt_bias':
                (self.config.num_value_heads, ), 'linear_attn.norm.weight': (self.config.value_head_dim, ),
                'linear_attn.out_proj.weight': (h, self.config.value_dim)
            })
        else:
            result.update({
                'self_attn.q_proj.weight': (2 * self.config.query_size, h), 'self_attn.k_proj.weight':
                (self.config.kv_size, h), 'self_attn.v_proj.weight': (self.config.kv_size, h),
                'self_attn.q_norm.weight': (self.config.head_dim, ), 'self_attn.k_norm.weight':
                (self.config.head_dim, ), 'self_attn.o_proj.weight': (h, self.config.query_size)
            })
        return result

    def info(self, key, shape):
        info = self.checkpoint.tensor_info(key)
        if info.shape != tuple(shape):
            raise ImporterError(f'Tensor {key!r} requires shape {tuple(shape)}, got {info.shape}.')
        if info.quant_type not in (None, *NATIVE_ENCODINGS):
            raise ImporterError(f'Unsupported GGUF encoding {info.quant_type!r} for {key!r}.')
        return info

    def _shared_gate_info(self, infos):
        """The F32 [h] sigmoid-gate vector imported as a BF16 [1, h] row."""
        key = 'mlp.shared_expert_gate.weight'
        info = infos[key]
        if info.quant_type is not None:
            raise ImporterError('Qwen3.5 MoE GGUF shared expert gate must stay unquantized.')
        return {**infos, key: replace(info, dtype=DType.BFLOAT16, shape=(1, self.config.hidden_size),
                                      data_offsets=None, physical_shape=None)}

    EXPERT_KEYS = ('mlp.experts.gate_proj.weight', 'mlp.experts.up_proj.weight', 'mlp.experts.down_proj.weight')
    PACKED_EXPERT_KEY = 'mlp.experts.packed'

    def _packed_expert_infos(self, infos):
        """Replace the three expert banks with one per-expert packed bank.

        Only when the fused shared-expert op applies and gate/up share an
        encoding (rows interleave).  The packed info's quant_type records both
        encodings so decoder signatures still split layers whose down bank
        differs (Q4_0 vs Q4_1).  forward() builds the bytes offline.
        """
        from flagmega.ir.ops.nn.quantized_moe_decode import packed_expert_layout
        c = self.config
        gate, up, down = (infos[key] for key in self.EXPERT_KEYS)
        shared = tuple(infos['mlp.shared_expert.' + part + '_proj.weight'].quant_type for part in ('gate', 'up', 'down'))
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

    def _split_query_gate_infos(self, infos):
        """Per-head [query, gate] row split, expressed on the packed weight.

        The decoder projects the two fields from separately stored rows, so the
        interleaving never reaches a runtime slice; the split itself is a pure
        constant transform that the G3 gates keep offline.
        """
        c = self.config
        q_key, gate_key = 'self_attn.q_proj.weight', 'self_attn.gate_proj.weight'
        info = infos[q_key]
        width = info.shape[-1] if info.quant_type is None else info.physical_shape[-1]
        fields = {}
        for key in (q_key, gate_key):
            fields[key] = replace(
                info, key=key, shape=(c.query_size, c.hidden_size),
                data_offsets=None,
                physical_shape=None if info.quant_type is None else (c.query_size, width))
        return {**infos, **fields}

    def import_module(self):
        importer, c = self, self.config
        tokens = self.num_tokens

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

            def linear_attention(self, value, state, layer_id, weights, infos, name):
                p = lambda key, x=value: self.project(x, weights, infos, 'linear_attn.' + key + '.weight', name=name +
                                                      '_' + key)
                view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + '_state_view')
                conv = F.nn.gated_delta_net_convolution(p('in_proj_qkv'), view, weights['linear_attn.conv1d.weight'],
                                                        conv_kernel_size=c.conv_kernel_size, name=name + '_convolution')
                convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + '_conv')
                encodings = {
                    part + '_weight_encoding': infos['linear_attn.in_proj_' + part + '.weight'].quant_type
                    for part in ('b', 'a')
                    if infos['linear_attn.in_proj_' + part + '.weight'].quant_type is not None
                }
                recurrent = F.nn.gated_delta_net_recurrent_core(
                    updated, convolved, p('in_proj_z'), value, weights['linear_attn.in_proj_b.weight'],
                    weights['linear_attn.in_proj_a.weight'], weights['linear_attn.A_log'],
                    weights['linear_attn.dt_bias'], weights['linear_attn.norm.weight'], num_key_heads=c.num_key_heads,
                    num_value_heads=c.num_value_heads, key_head_dim=c.key_head_dim, value_head_dim=c.value_head_dim,
                    epsilon=c.epsilon, value_head_order=importer.checkpoint.config.get('gguf', {}).get(
                        'value_head_order', 'grouped'), **encodings, name=name + '_recurrent')
                return p('out_proj', F.tensors.get_item(recurrent, 0)), state

            def full_attention(self, value, state, layer_id, advance, cosine, sine, weights, infos, name):
                p = lambda key: self.project(value, weights, infos, 'self_attn.' + key + '_proj.weight', name=name + '_'
                                             + key)
                # The checkpoint stores [query, gate] rows interleaved per head;
                # forward() splits that packed weight into two constant fields,
                # so each projection streams whole rows with no runtime slice.
                query = F.tensors.reshape(p('q'), (tokens, c.num_attention_heads, c.head_dim))
                gate = F.tensors.reshape(p('gate'), (tokens, c.num_attention_heads, c.head_dim))
                key, val = (F.tensors.reshape(p(part), (tokens, c.num_key_value_heads, c.head_dim))
                            for part in ('k', 'v'))
                query = rms_norm(query, weights['self_attn.q_norm.weight'], c.epsilon, name=name + '_q_norm')
                key = rms_norm(key, weights['self_attn.k_norm.weight'], c.epsilon, name=name + '_k_norm')
                query, key = (F.nn.rope(x, cosine, sine, rotary_dim=c.rotary_dim, name=name + '_' + part + '_rope')
                              for part, x in (('q', query), ('k', key)))
                packed_q, packed_k, packed_v = (F.tensors.pack(x, 8, axis=-1) for x in (query, key, val))
                no_advance = F.builtin.scalar_const(tensor_type('bool', ()), False)
                layout = ('seq', 'head', 'dim')
                state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind='key',
                                                             layout=layout)
                state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind='value',
                                                             layout=layout)
                attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout,
                                                hidden_size=c.query_size)
                gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
                output = self.project(F.tensors.reshape(gated, (tokens, c.query_size)), weights, infos,
                                      'self_attn.o_proj.weight', name=name + '_attention_output')
                return output, state

            def moe(self, value, weights, infos, name):
                if infos['mlp.gate.weight'].quant_type is not None:
                    raise ImporterError('Qwen3.5 MoE GGUF router must stay unquantized.')
                gate_key, up_key = 'mlp.shared_expert.gate_proj.weight', 'mlp.shared_expert.up_proj.weight'
                down_key = 'mlp.shared_expert.down_proj.weight'
                shared_encodings = tuple(infos[key].quant_type for key in (gate_key, up_key, down_key))
                packed_key = importer.PACKED_EXPERT_KEY
                if packed_key in infos:
                    # Same op as below over one per-expert packed bank (see
                    # _packed_expert_infos); the bytes are reordered offline.
                    expert_encoding, down_encoding = infos[packed_key].quant_type.split(':', 1)[1].split('/')
                    return F.nn.quantized_moe_packed_shared_decode(
                        value, weights['mlp.gate.weight'], weights[packed_key],
                        weights[gate_key], weights[up_key], weights[down_key],
                        weights['mlp.shared_expert_gate.weight'],
                        top_k=c.num_experts_per_tok, intermediate_size=c.intermediate_size,
                        gate_weight_encoding=expert_encoding, up_weight_encoding=expert_encoding,
                        down_weight_encoding=down_encoding,
                        shared_gate_weight_encoding=shared_encodings[0],
                        shared_up_weight_encoding=shared_encodings[1],
                        shared_down_weight_encoding=shared_encodings[2], name=name + '_moe_output')
                if (importer.fused_shared_expert and None not in shared_encodings
                        and shared_encodings[0] == shared_encodings[1]):
                    # One op: routed experts plus the shared expert, which
                    # rides the routed kernel's phases instead of running six
                    # separate kernel events (GLU, gate dot, sigmoid, mul,
                    # down, add).  Same BF16 boundaries as the branch below.
                    return F.nn.quantized_moe_shared_decode(
                        value, weights['mlp.gate.weight'], weights['mlp.experts.gate_proj.weight'],
                        weights['mlp.experts.up_proj.weight'], weights['mlp.experts.down_proj.weight'],
                        weights[gate_key], weights[up_key], weights[down_key],
                        weights['mlp.shared_expert_gate.weight'],
                        top_k=c.num_experts_per_tok,
                        gate_weight_encoding=infos['mlp.experts.gate_proj.weight'].quant_type,
                        up_weight_encoding=infos['mlp.experts.up_proj.weight'].quant_type,
                        down_weight_encoding=infos['mlp.experts.down_proj.weight'].quant_type,
                        shared_gate_weight_encoding=shared_encodings[0],
                        shared_up_weight_encoding=shared_encodings[1],
                        shared_down_weight_encoding=shared_encodings[2], name=name + '_moe_output')
                routed = F.nn.quantized_moe_decode(
                    value, weights['mlp.gate.weight'], weights['mlp.experts.gate_proj.weight'],
                    weights['mlp.experts.up_proj.weight'], weights['mlp.experts.down_proj.weight'],
                    top_k=c.num_experts_per_tok,
                    gate_weight_encoding=infos['mlp.experts.gate_proj.weight'].quant_type,
                    up_weight_encoding=infos['mlp.experts.up_proj.weight'].quant_type,
                    down_weight_encoding=infos['mlp.experts.down_proj.weight'].quant_type, name=name + '_routed_experts')
                if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
                    scale = F.builtin.splat_const(
                        tensor_type('float32',
                                    ((c.shared_intermediate_size + 127) // 128, (c.hidden_size + 127) // 128)), 1.0)
                    shared = F.nn.matmul_glu(value, weights[gate_key], weights[up_key], scale, scale,
                                             activation='silu', weight_block_n=128, weight_block_k=128,
                                             gate_weight_encoding=infos[gate_key].quant_type,
                                             up_weight_encoding=infos[up_key].quant_type, name=name + '_shared_gate_up')
                else:
                    gate = self.project(value, weights, infos, gate_key, name=name + '_shared_gate')
                    up = self.project(value, weights, infos, up_key, name=name + '_shared_up')
                    shared = F.math.mul(F.math.mul(gate, F.math.sigmoid(gate)), up)
                # GGUF stores the shared-expert sigmoid gate as a flat [h] F32
                # vector; forward() casts it to HF's [1, h] BF16 row offline, so
                # no runtime cast adapter crosses the G3 boundary.
                gate_signal = F.math.matmul(value, weights['mlp.shared_expert_gate.weight'], transpose_b=True,
                                            name=name + '_shared_gate_signal')
                shared_gate = F.math.sigmoid(gate_signal)
                shared_gate = F.tensors.broadcast_to(shared_gate, shape=(tokens, c.shared_intermediate_size))
                shared = F.math.mul(shared, shared_gate, name=name + '_shared_gated')

                shared = self.project(shared, weights, infos, 'mlp.shared_expert.down_proj.weight',
                                      name=name + '_shared_down')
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

                hidden = parameter('hidden', tensor_type('bfloat16', (tokens, c.hidden_size)))
                state = parameter('state', state_type)
                layer_id = parameter('layer_id', tensor_type('int32', ()))
                if kind == 'full_attention':
                    advance = parameter('advance_sequence', tensor_type('bool', ()))
                    cosine, sine = (parameter(k, rotary_type) for k in ('rotary_cos', 'rotary_sin'))
                weights = {key: parameter(key, info.storage_type) for key, info in infos.items()}
                normalized = rms_norm(hidden, weights['input_layernorm.weight'], c.epsilon, name=name + '_input_norm')
                if kind == 'linear_attention':
                    attention, updated = self.linear_attention(normalized, state, layer_id, weights, infos, name)
                else:
                    attention, updated = self.full_attention(normalized, state, layer_id, advance, cosine, sine,
                                                             weights, infos, name)
                residual = F.math.add(hidden, attention, name=name + '_attention_residual')
                normalized = rms_norm(residual, weights['post_attention_layernorm.weight'], c.epsilon,
                                      name=name + '_post_norm')
                mlp = self.moe(normalized, weights, infos, name)
                output = F.math.add(residual, mlp, name=name + '_output')
                self.function(name, params, (output, updated),
                              attrs={'calling_convention': 'device', 'noinline': True, 'reusable': True})
                return name, tuple(infos)

            def forward(self):
                ids = self.input('input_ids', tensor_type('int32', (tokens, )), id='input_ids')
                entry_gdn = gdn = self.input('gated_delta_net_state', importer.gdn_config.ref_type, id='gdn_state')
                entry_paged = paged = self.input('paged_attention_state', importer.paged_config.ref_type,
                                                 id='paged_state')
                emb_key = importer.model_prefix + 'embed_tokens.weight'
                emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
                embedding = self.weight_at(emb_key, emb_info.shape)
                attrs = {} if emb_info.quant_type is None else {'weight_encoding': emb_info.quant_type}
                hidden = F.nn.embedding(ids, embedding, padding_idx=c.padding_idx, **attrs, name='token_embedding')
                positions = F.nn.rotary_embedding(hidden, paged, head_dim=c.rotary_dim, theta=c.rope_theta,
                                                  name='position_embeddings')
                cosine, sine = F.tensors.get_items(positions, 0, 1, name_prefix='main_rotary')
                counts = Counter(c.layer_types[i] for i in importer.layers)
                indices, decoders = Counter(), {}
                for layer in importer.layers:
                    kind = c.layer_types[layer]
                    shapes = importer.weight_shapes(kind)
                    prefix = f'{importer.model_prefix}layers.{layer}.'
                    infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
                    infos = importer._shared_gate_info(infos)
                    infos = importer._packed_expert_infos(infos)
                    if kind == 'full_attention':
                        infos = importer._split_query_gate_infos(infos)
                    signature = (kind,
                                 tuple((key, str(info.storage_type), info.quant_type) for key, info in infos.items()))
                    state = gdn if kind == 'linear_attention' else paged
                    if signature not in decoders:
                        decoders[signature] = self.decoder(kind, infos, state.type, cosine.type, len(decoders))
                    name, keys = decoders[signature]
                    local_layer = indices[kind]
                    indices[kind] += 1
                    gate_key = 'self_attn.gate_proj.weight'
                    packed_key = importer.PACKED_EXPERT_KEY
                    weights = {key: self.weight_at(prefix + key, shapes[key]) for key in keys
                               if key not in (gate_key, packed_key)}
                    if packed_key in keys:
                        # Constant island: interleave each expert's gate/up
                        # rows ([E, I, 2, row]) and append its down rows, one
                        # [E, expert_bytes] UINT8 bank; a pure byte permutation.
                        gate_bank, up_bank, down_bank = (self.weight_at(prefix + key, shapes[key])
                                                         for key in importer.EXPERT_KEYS)
                        experts, rows, row_bytes = (d.fixed_value for d in gate_bank.type.shape)
                        pair = F.tensors.concat(
                            *(F.tensors.reshape(bank, (experts, rows, 1, row_bytes),
                                                name=f'layer_{layer}_expert_{part}_rows')
                              for part, bank in (('gate', gate_bank), ('up', up_bank))),
                            axis=2, name=f'layer_{layer}_expert_gate_up_pairs')
                        down_rows, down_bytes = (d.fixed_value for d in down_bank.type.shape[1:])
                        weights[packed_key] = F.tensors.concat(
                            F.tensors.reshape(pair, (experts, rows * 2 * row_bytes),
                                              name=f'layer_{layer}_expert_gate_up_block'),
                            F.tensors.reshape(down_bank, (experts, down_rows * down_bytes),
                                              name=f'layer_{layer}_expert_down_block'),
                            axis=1, name=f'layer_{layer}_expert_bank')
                    shared_gate_key = 'mlp.shared_expert_gate.weight'
                    weights[shared_gate_key] = F.tensors.cast(
                        F.tensors.reshape(weights[shared_gate_key], (1, c.hidden_size)), 'bfloat16',
                        name=f'layer_{layer}_shared_gate_row')
                    if kind == 'full_attention':
                        q_key = 'self_attn.q_proj.weight'
                        q_info = importer.info(prefix + q_key, shapes[q_key])
                        width = q_info.shape[-1] if q_info.quant_type is None else q_info.physical_shape[-1]
                        rows = F.tensors.reshape(
                            weights[q_key], (c.num_attention_heads, 2, c.head_dim, width),
                            name=f'layer_{layer}_query_gate_rows')
                        for part, index in (('q', 0), ('gate', 1)):
                            weights['self_attn.' + part + '_proj.weight'] = F.tensors.reshape(
                                F.tensors.slice(rows, starts=(index, ), ends=(index + 1, ), axes=(1, )),
                                (c.query_size, width), name=f'layer_{layer}_{part}_rows')
                    args = [hidden, state, F.builtin.scalar_const(tensor_type('int32', ()), local_layer)]
                    if kind == 'full_attention':
                        advance = F.builtin.scalar_const(tensor_type('bool', ()), indices[kind] == counts[kind])
                        args.extend((advance, cosine, sine))
                    args.extend(weights[key] for key in keys)
                    call = F.builtin.call(
                        *args, callee=name, result_type=TupleType((hidden.type, state.type)), effect=effect(
                            'read_write',
                            'gated_delta_net_state' if kind == 'linear_attention' else 'paged_attention_kv_cache'),
                        name=f'layer_{layer}_call', metadata={'layer_index': layer, 'state_layer_index': local_layer})
                    hidden, updated = F.tensors.get_items(call, 0, 1, name_prefix=f'layer_{layer}')
                    if kind == 'linear_attention':
                        gdn = updated
                    else:
                        paged = updated
                norm = self.weight_at(importer.model_prefix + 'norm.weight', (c.hidden_size, ))
                if importer.execution_phase == 'prefill' and tokens > 1 and not importer.all_logits:
                    hidden = F.tensors.slice(hidden, starts=(tokens - 1, ), ends=(tokens, ), axes=(0, ),
                                             name='prefill_last_hidden')
                hidden = rms_norm(hidden, norm, c.epsilon, name='final_norm')
                lm_key = 'lm_head.weight' if 'lm_head.weight' in importer.checkpoint.keys else emb_key
                lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
                head = embedding if lm_key == emb_key else self.weight_at(lm_key, lm_info.shape)
                logits = self.project(hidden, {lm_key: head}, {lm_key: lm_info}, lm_key, name='logits',
                                      output_dtype='float32')
                last = logits
                if importer.all_logits and tokens > 1:
                    last = F.tensors.slice(logits, starts=(tokens - 1, ), ends=(tokens, ), axes=(0, ),
                                           name='prefill_last_logits')
                token = F.nn.greedy_sample(last, name='next_token')
                self.function('main', (ids, entry_gdn, entry_paged), (logits, token, gdn, paged))

        metadata = {
            'architecture': 'Qwen3_5MoeForConditionalGeneration', 'model_type': 'qwen3_5_moe',
            'mode': 'decode-1' if self.execution_phase == 'decode' else 'prefill',
            'execution_phase': self.execution_phase, 'tokens_per_call': self.num_tokens, 'all_logits': self.all_logits,
            'scope': 'text-decoder',
            'revision': self.revision,
            'model_prefix': self.model_prefix, 'num_hidden_layers': len(self.layers), 'source_num_hidden_layers':
            c.num_hidden_layers, 'imported_layer_indices': self.layers, 'layer_types': tuple(c.layer_types[i]
                                                                                             for i in self.layers),
            'hidden_size': c.hidden_size, 'vocab_size': c.vocab_size, 'num_experts': c.num_experts,
            'num_experts_per_tok': c.num_experts_per_tok, 'intermediate_size': c.intermediate_size,
            'shared_intermediate_size': c.shared_intermediate_size, 'numerical_contract': 'nncase'
        }
        graph = Graph(dialect='high_level', stage='imported', entry='main', metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata['architecture'], revision=self.revision))


__all__ = ["Qwen35MoeGgufConfig", "Qwen35MoeGgufImporter"]
