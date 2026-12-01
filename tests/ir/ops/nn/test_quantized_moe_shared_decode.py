# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""The fused shared-expert MoE op must evaluate exactly like the graph it replaces."""
import numpy as np
import pytest
import torch
from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from python.test.flagmega.codegen.cpp.test_native_quantized_kernels import packed_rows

EXPERTS, TOP_K, HIDDEN, INTERMEDIATE, SHARED = 8, 3, 256, 256, 256
ROW_BYTES = {'Q4_0': 18, 'Q4_1': 20, 'Q6_K': 210}
ELEMENTS = {'Q4_0': 32, 'Q4_1': 32, 'Q6_K': 256}


def row_bytes(encoding, k):
    return k // ELEMENTS[encoding] * ROW_BYTES[encoding]


def moe_graph(encoding, shared_encoding, shared_down_encoding, *, fused):
    class Graph(fm.Module):
        def forward(self):
            x = self.input('x', fm.tensor_type('bfloat16', (1, HIDDEN)), id='x')
            router = self.input('router', fm.tensor_type('float32', (EXPERTS, HIDDEN)), id='router')
            bank = fm.tensor_type('uint8', (EXPERTS, INTERMEDIATE, row_bytes(encoding, HIDDEN)))
            gate = self.input('gate', bank, id='gate')
            up = self.input('up', bank, id='up')
            down = self.input('down', fm.tensor_type('uint8', (EXPERTS, HIDDEN, row_bytes(encoding, INTERMEDIATE))),
                              id='down')
            shared_type = fm.tensor_type('uint8', (SHARED, row_bytes(shared_encoding, HIDDEN)))
            shared_gate = self.input('shared_gate', shared_type, id='shared_gate')
            shared_up = self.input('shared_up', shared_type, id='shared_up')
            shared_down = self.input(
                'shared_down', fm.tensor_type('uint8', (HIDDEN, row_bytes(shared_down_encoding, SHARED))),
                id='shared_down')
            gate_row = self.input('gate_row', fm.tensor_type('bfloat16', (1, HIDDEN)), id='gate_row')
            inputs = (x, router, gate, up, down, shared_gate, shared_up, shared_down, gate_row)
            routed_attrs = dict(top_k=TOP_K, gate_weight_encoding=encoding, up_weight_encoding=encoding,
                                down_weight_encoding=encoding)
            if fused:
                y = fm.F.nn.quantized_moe_shared_decode(
                    *inputs, **routed_attrs, shared_gate_weight_encoding=shared_encoding,
                    shared_up_weight_encoding=shared_encoding, shared_down_weight_encoding=shared_down_encoding,
                    name='y')
            else:
                # The importer's unfused chain (qwen3_5_moe/gguf.py), op for op.
                routed = fm.F.nn.quantized_moe_decode(x, router, gate, up, down, **routed_attrs)
                scale = fm.F.builtin.splat_const(fm.tensor_type('float32', ((SHARED + 127) // 128,
                                                                           (HIDDEN + 127) // 128)), 1.0)
                shared = fm.F.nn.matmul_glu(x, shared_gate, shared_up, scale, scale, activation='silu',
                                            weight_block_n=128, weight_block_k=128,
                                            gate_weight_encoding=shared_encoding,
                                            up_weight_encoding=shared_encoding)
                signal = fm.F.math.matmul(x, gate_row, transpose_b=True)
                sigmoid = fm.F.tensors.broadcast_to(fm.F.math.sigmoid(signal), shape=(1, SHARED))
                shared = fm.F.math.mul(shared, sigmoid)
                down_scale = fm.F.builtin.splat_const(fm.tensor_type('float32', ((HIDDEN + 127) // 128,
                                                                                (SHARED + 127) // 128)), 1.0)
                shared = fm.F.math.block_scaled_matmul(shared, shared_down, down_scale, weight_block_n=128,
                                                       weight_block_k=128, weight_encoding=shared_down_encoding)
                y = fm.F.math.add(routed, shared, name='y')
            self.function('main', inputs, (y, ))
    return Graph(dialect='high_level', stage='imported', entry='main').build()


def moe_inputs(encoding, shared_encoding, shared_down_encoding):
    rng = np.random.default_rng(531)
    def bank(enc, rows, k):
        raw, _ = packed_rows(enc, rows=rows, blocks=k // 256)
        return torch.from_numpy(raw)
    return {
        'x': (torch.from_numpy(rng.normal(0, 0.04, (1, HIDDEN)).astype(np.float32))).bfloat16(),
        'router': torch.from_numpy(rng.normal(0, 0.3, (EXPERTS, HIDDEN)).astype(np.float32)),
        'gate': bank(encoding, EXPERTS * INTERMEDIATE, HIDDEN).reshape(EXPERTS, INTERMEDIATE, -1),
        'up': torch.roll(bank(encoding, EXPERTS * INTERMEDIATE, HIDDEN), 1, 0).reshape(EXPERTS, INTERMEDIATE, -1),
        'down': bank(encoding, EXPERTS * HIDDEN, INTERMEDIATE).reshape(EXPERTS, HIDDEN, -1),
        'shared_gate': bank(shared_encoding, SHARED, HIDDEN),
        'shared_up': torch.roll(bank(shared_encoding, SHARED, HIDDEN), 3, 0),
        'shared_down': bank(shared_down_encoding, HIDDEN, SHARED),
        'gate_row': torch.from_numpy(rng.normal(0, 0.5, (1, HIDDEN)).astype(np.float32)).bfloat16(),
    }


@pytest.mark.parametrize('encoding,shared_encoding,shared_down_encoding',
                         [('Q4_0', 'Q6_K', 'Q6_K'), ('Q4_1', 'Q4_0', 'Q4_1')])
def test_fused_shared_expert_evaluates_like_the_unfused_graph(encoding, shared_encoding, shared_down_encoding):
    inputs = moe_inputs(encoding, shared_encoding, shared_down_encoding)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    fused, = evaluator.run(moe_graph(encoding, shared_encoding, shared_down_encoding, fused=True), inputs)
    unfused, = evaluator.run(moe_graph(encoding, shared_encoding, shared_down_encoding, fused=False), inputs)
    assert fused.dtype == torch.bfloat16 and fused.shape == (1, HIDDEN)
    assert torch.equal(fused, unfused)


def packed_graph(encoding, shared_encoding, shared_down_encoding, *, fused_constant_island):
    """The packed op, fed either a prebuilt bank or the importer's constant-island
    construction (reshape [E,I,1,row] x2 -> concat axis 2 -> concat with down)."""
    from flagmega.ir.ops.nn.quantized_moe_decode import packed_expert_layout
    *_, expert_bytes = packed_expert_layout(HIDDEN, INTERMEDIATE, encoding, encoding)

    class Graph(fm.Module):
        def forward(self):
            x = self.input('x', fm.tensor_type('bfloat16', (1, HIDDEN)), id='x')
            router = self.input('router', fm.tensor_type('float32', (EXPERTS, HIDDEN)), id='router')
            if fused_constant_island:
                rows = row_bytes(encoding, HIDDEN)
                bank_type = fm.tensor_type('uint8', (EXPERTS, INTERMEDIATE, rows))
                gate = self.input('gate', bank_type, id='gate')
                up = self.input('up', bank_type, id='up')
                down = self.input('down', fm.tensor_type('uint8', (EXPERTS, HIDDEN, row_bytes(encoding, INTERMEDIATE))),
                                  id='down')
                pair = fm.F.tensors.concat(*(fm.F.tensors.reshape(b, (EXPERTS, INTERMEDIATE, 1, rows))
                                             for b in (gate, up)), axis=2)
                bank = fm.F.tensors.concat(
                    fm.F.tensors.reshape(pair, (EXPERTS, INTERMEDIATE * 2 * rows)),
                    fm.F.tensors.reshape(down, (EXPERTS, HIDDEN * row_bytes(encoding, INTERMEDIATE))), axis=1)
                head = (x, router, gate, up, down)
            else:
                bank = self.input('bank', fm.tensor_type('uint8', (EXPERTS, expert_bytes)), id='bank')
                head = (x, router, bank)
            shared_type = fm.tensor_type('uint8', (SHARED, row_bytes(shared_encoding, HIDDEN)))
            shared_gate = self.input('shared_gate', shared_type, id='shared_gate')
            shared_up = self.input('shared_up', shared_type, id='shared_up')
            shared_down = self.input(
                'shared_down', fm.tensor_type('uint8', (HIDDEN, row_bytes(shared_down_encoding, SHARED))),
                id='shared_down')
            gate_row = self.input('gate_row', fm.tensor_type('bfloat16', (1, HIDDEN)), id='gate_row')
            y = fm.F.nn.quantized_moe_packed_shared_decode(
                x, router, bank, shared_gate, shared_up, shared_down, gate_row, top_k=TOP_K,
                intermediate_size=INTERMEDIATE, gate_weight_encoding=encoding, up_weight_encoding=encoding,
                down_weight_encoding=encoding, shared_gate_weight_encoding=shared_encoding,
                shared_up_weight_encoding=shared_encoding, shared_down_weight_encoding=shared_down_encoding)
            self.function('main', (*head, shared_gate, shared_up, shared_down, gate_row), (y, ))
    return Graph(dialect='high_level', stage='imported', entry='main').build()


@pytest.mark.parametrize('encoding,shared_encoding,shared_down_encoding',
                         [('Q4_0', 'Q6_K', 'Q6_K'), ('Q4_1', 'Q4_0', 'Q4_1')])
def test_packed_bank_evaluates_like_separate_banks(encoding, shared_encoding, shared_down_encoding):
    """Packing is a byte permutation: the importer's constant-island bank and a
    numpy-built bank both evaluate exactly like the three separate banks."""
    from python.test.flagmega.codegen.cpp.test_native_quantized_kernels import pack_expert_bank
    inputs = moe_inputs(encoding, shared_encoding, shared_down_encoding)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    separate, = evaluator.run(moe_graph(encoding, shared_encoding, shared_down_encoding, fused=True), inputs)
    island, = evaluator.run(packed_graph(encoding, shared_encoding, shared_down_encoding,
                                         fused_constant_island=True), inputs)
    bank = pack_expert_bank(inputs['gate'].numpy(), inputs['up'].numpy(), inputs['down'].numpy(), EXPERTS)
    prebuilt_inputs = {k: v for k, v in inputs.items() if k not in ('gate', 'up', 'down')}
    prebuilt_inputs['bank'] = torch.from_numpy(np.ascontiguousarray(bank))
    prebuilt, = evaluator.run(packed_graph(encoding, shared_encoding, shared_down_encoding,
                                           fused_constant_island=False), prebuilt_inputs)
    assert torch.equal(island, separate)
    assert torch.equal(prebuilt, separate)


def test_fused_shared_expert_rejects_mismatched_shared_gate_up_encodings():
    with pytest.raises(IRSchemaError, match='shared gate/up encodings'):
        class Graph(fm.Module):
            def forward(self):
                x = self.input('x', fm.tensor_type('bfloat16', (1, HIDDEN)), id='x')
                router = self.input('router', fm.tensor_type('float32', (EXPERTS, HIDDEN)), id='router')
                bank = fm.tensor_type('uint8', (EXPERTS, INTERMEDIATE, row_bytes('Q4_0', HIDDEN)))
                gate, up = (self.input(name, bank, id=name) for name in ('gate', 'up'))
                down = self.input('down', fm.tensor_type('uint8', (EXPERTS, HIDDEN, row_bytes('Q4_0', INTERMEDIATE))),
                                  id='down')
                shared = fm.tensor_type('uint8', (SHARED, row_bytes('Q4_0', HIDDEN)))
                sg, su = (self.input(name, shared, id=name) for name in ('sg', 'su'))
                sd = self.input('sd', fm.tensor_type('uint8', (HIDDEN, row_bytes('Q4_0', SHARED))), id='sd')
                row = self.input('row', fm.tensor_type('bfloat16', (1, HIDDEN)), id='row')
                y = fm.F.nn.quantized_moe_shared_decode(
                    x, router, gate, up, down, sg, su, sd, row, top_k=TOP_K, gate_weight_encoding='Q4_0',
                    up_weight_encoding='Q4_0', down_weight_encoding='Q4_0', shared_gate_weight_encoding='Q4_0',
                    shared_up_weight_encoding='Q4_1', shared_down_weight_encoding='Q4_0')
                self.function('main', (x, router, gate, up, down, sg, su, sd, row), (y, ))
        Graph(dialect='high_level', stage='imported', entry='main').build()
