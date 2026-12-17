# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nn.hc_gate_scale: the qwen4 fused hyper-connection gate scale."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.hc_gate_scale import HcGateScale


def _node(name, value_type):
    return fm.Node(name, "builtin.var", (), value_type, attrs={"name": name})


def test_hc_gate_scale_types():
    inject = _node("inject", fm.tensor_type("bfloat16", [2, 4]))
    value = _node("value", fm.tensor_type("bfloat16", [2, 8]))
    result = HcGateScale.infer_type((inject, value), {})
    assert result == fm.tensor_type("bfloat16", [2, 4, 8])

    with pytest.raises(IRSchemaError, match="share a dtype"):
        HcGateScale.infer_type((inject, _node("value", fm.tensor_type("float32", [2, 8]))), {})
    with pytest.raises(IRSchemaError, match="token axis"):
        HcGateScale.infer_type((inject, _node("value", fm.tensor_type("bfloat16", [3, 8]))), {})
    with pytest.raises(IRSchemaError):
        HcGateScale.infer_type((inject, _node("value", fm.tensor_type("bfloat16", [2, 4, 8]))), {})


@pytest.mark.parametrize("tokens,hc,width", [(1, 4, 8), (3, 2, 16)])
def test_hc_gate_scale_matches_the_explicit_chain(tokens, hc, width):
    """The fused kernel reproduces sigmoid -> doubling -> broadcast multiply,
    including every bf16 rounding boundary of the explicit chain."""

    def _build(fused):
        class _Module(fm.Module):

            def __init__(self):
                super().__init__(dialect="nn", stage="imported", entry="main")

            def forward(self):
                inject = self.input("inject", fm.tensor_type("bfloat16", [tokens, hc]))
                value = self.input("value", fm.tensor_type("bfloat16", [tokens, width]))
                if fused:
                    output = fm.F.nn.hc_gate_scale(inject, value, name="output")
                else:
                    sigmoid = fm.F.math.sigmoid(inject, name="sigmoid")
                    double_const = fm.F.builtin.splat_const(
                        fm.tensor_type("bfloat16", (1, hc)), 2.0)
                    double = fm.F.tensors.broadcast_to(
                        double_const, shape=(tokens, hc), name="double_b")
                    signal = fm.F.math.mul(sigmoid, double, name="double")
                    signal_b = fm.F.tensors.broadcast_to(
                        fm.F.tensors.reshape(signal, (tokens, hc, 1), name="signal_rows"),
                        shape=(tokens, hc, width), name="signal_b")
                    value_b = fm.F.tensors.broadcast_to(
                        fm.F.tensors.reshape(value, (tokens, 1, width), name="value_rows"),
                        shape=(tokens, hc, width), name="value_b")
                    output = fm.F.math.mul(signal_b, value_b, name="output")
                self.function("main", (inject, value), (output, ))

        return _Module().build()

    generator = torch.Generator().manual_seed(20261216)
    inject = torch.randn((tokens, hc), generator=generator).bfloat16()
    value = torch.randn((tokens, width), generator=generator).bfloat16()
    evaluator = TorchEvaluator(DictWeightResolver({}))
    fused, = evaluator.run(_build(True), {"inject": inject, "value": value})
    explicit, = evaluator.run(_build(False), {"inject": inject, "value": value})
    torch.testing.assert_close(fused, explicit, rtol=0, atol=0)
