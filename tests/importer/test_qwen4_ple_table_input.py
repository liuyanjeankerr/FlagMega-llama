# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 `ple_table_input`: the n-gram PLE table stays out of the rdata pool.

With the option the importer declares a `ple_table_rows` input of tokens x heads raw
table rows (the host gathers them from the GGUF file) and gathers from it with the
`ple_rows` indices, instead of embedding the 10.7 GiB table as a weight.  The rest of
the graph, and the gather/decode of a row, are unchanged.
"""

import pytest

from flagmega.importer.checkpoint import TensorInfo
from flagmega.importer.qwen4.gguf import Qwen4GgufImporter
from flagmega.ir import DType

TABLE_ROWS, HEAD_DIM, Q4_0_ROW_BYTES = 640, 32, 18  # heads x head_dim = hidden, as in the checkpoint
# The fused MoE kernel takes native GGUF encodings only; Q4_0 as in the real checkpoint.
_Q4_0_TENSORS = ('_exps.weight', 'ffn_gate_shexp.weight', 'ffn_up_shexp.weight', 'ffn_down_shexp.weight')
_F32_TENSORS = ('ffn_gate_inp.weight', )


def _text_config():
    return {
        'num_hidden_layers': 2, 'layer_types': ['linear_attention', 'full_attention'],
        'vocab_size': 64, 'hidden_size': 128, 'num_attention_heads': 2, 'num_key_value_heads': 1,
        'head_dim': 32, 'value_head_dim': 32, 'rotary_dim': 16, 'num_experts': 4, 'num_experts_per_tok': 2,
        'moe_intermediate_size': 32, 'shared_expert_intermediate_size': 32, 'linear_num_key_heads': 1,
        'linear_num_value_heads': 2, 'linear_key_head_dim': 32, 'linear_conv_kernel_dim': 4,
        'hyper_connections': 2, 'hyper_connection_rank': 8, 'ple_layers': [1], 'ple_ngram_size': 3,
        'ple_heads_per_ngram': 2, 'ple_conv_kernel': 4, 'ple_head_dim': HEAD_DIM, 'ple_table_rows': TABLE_ROWS,
    }


class _ShapeCheckpoint:
    """Tensor metadata only: BF16 tensors, Q4_0 experts and a Q4_0 PLE table (raw byte rows)."""

    def __init__(self):
        self.config = {'text_config': _text_config(), 'quantization_config': {'quant_method': 'gguf'}}
        self.shapes = {}

    @property
    def keys(self):
        return tuple(self.shapes)

    def tensor_info(self, key):
        shape = self.shapes[key]
        if key == 'per_layer_token_embd.weight' or any(part in key for part in _Q4_0_TENSORS):
            return TensorInfo(key, DType.UINT8, shape, 'fake.gguf', quant_type='Q4_0',
                              physical_shape=(*shape[:-1], shape[-1] // 32 * 18))
        dtype = DType.FLOAT32 if key.endswith(_F32_TENSORS) else DType.BFLOAT16
        return TensorInfo(key, dtype, shape, 'fake.gguf')


def _module(ple_table_input, *, phase='decode', tokens=1):
    checkpoint = _ShapeCheckpoint()
    importer = Qwen4GgufImporter(checkpoint, execution_phase=phase, num_tokens=tokens, num_blocks=1,
                                 block_size=16, packed_experts=False, ple_table_input=ple_table_input)
    c = importer.config
    hc, e, rank = c.hyper_connections, c.hidden_size, c.hyper_connection_rank
    shapes = checkpoint.shapes
    shapes.update({
        'token_embd.weight': (c.vocab_size, e), 'output.weight': (c.vocab_size, e),
        'per_layer_token_embd.weight': (TABLE_ROWS, HEAD_DIM), 'output_hc_norm.weight': (hc * e, ),
        'output_hc_down.weight': (rank, hc * e), 'output_hc_up.weight': (hc * e, rank),
    })
    for layer, kind in enumerate(c.layer_types):
        shapes.update({f'blk.{layer}.{key}': shape for key, shape in importer.weight_shapes(kind).items()})
    for layer in c.ple_layers:
        shapes.update({f'blk.{layer}.{key}': shape for key, shape in importer.ple_weight_shapes().items()})
    return importer.import_module(), c


def _main(module):
    return module.function_map['main']


def _input_names(function):
    return list(function.parameters)


def _input_type(module, name):
    return module.node_map[name].type


def _weight_keys(module):
    return {node.attrs.get('key') for node in module.nodes if node.op == 'builtin.weight'}


@pytest.mark.parametrize('phase,tokens', [('decode', 1), ('prefill', 8)])
def test_ple_table_input_moves_the_table_out_of_rdata(phase, tokens):
    module, c = _module(True, phase=phase, tokens=tokens)
    main = _main(module)
    assert _input_names(main)[:3] == ['input_ids', 'ple_rows', 'ple_table_rows']
    table_rows = _input_type(module, 'ple_table_rows')
    assert table_rows.dtype == DType.UINT8
    assert tuple(d.fixed_value for d in table_rows.shape) == (tokens * c.ple_heads, Q4_0_ROW_BYTES)
    assert 'per_layer_token_embd.weight' not in _weight_keys(module)
    assert module.metadata['ple_table'] == 'input'


def test_default_keeps_the_table_in_rdata():
    module, _ = _module(False)
    assert 'ple_table_rows' not in _input_names(_main(module))
    assert 'per_layer_token_embd.weight' in _weight_keys(module)
    assert module.metadata['ple_table'] == 'rdata'


def test_ple_table_input_leaves_every_other_weight_unchanged():
    with_table, _ = _module(False)
    without_table, _ = _module(True)
    assert _weight_keys(with_table) - _weight_keys(without_table) == {'per_layer_token_embd.weight'}
    assert _weight_keys(without_table) <= _weight_keys(with_table)
