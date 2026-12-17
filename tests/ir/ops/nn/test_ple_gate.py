# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""PLE gate is sigmoid(sign(s) * sqrt(max(|s|, epsilon))), not a plain sigmoid."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.ple_gate import PleGate
from tests.ir.ops.primitive_helpers import primitive_module


def _module(dtype="float32", shape=(6, 4), **attrs):
    return primitive_module(PleGate, (fm.tensor_type(dtype, shape), ), **attrs)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_gate_matches_the_signed_sqrt_sigmoid_formula(dtype):
    module = _module(dtype=dtype)
    generator = torch.Generator().manual_seed(11)
    # Include values far below the epsilon floor so the clamp is exercised.
    value = (torch.randn((6, 4), generator=generator) * 3).to(getattr(torch, dtype))
    value[0, 0] = 0
    value[0, 1] = 1e-9 if dtype == "float32" else 0
    actual = TorchEvaluator(DictWeightResolver({})).run(module, {"value": value})[0]
    x = value.float()
    expected = torch.sigmoid(torch.sign(x) * x.abs().clamp(min=1e-6).sqrt()).to(getattr(torch, dtype))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == value.dtype


def test_epsilon_floor_changes_the_gate_near_zero():
    module = _module(shape=(1, 4), floor_epsilon=1.0)
    value = torch.tensor([[1e-3, -1e-3, 4.0, -4.0]])
    actual = TorchEvaluator(DictWeightResolver({})).run(module, {"value": value})[0]
    expected = torch.sigmoid(torch.sign(value) * value.abs().clamp(min=1.0).sqrt())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual[0, 0] != torch.sigmoid(value[0, 0])


@pytest.mark.parametrize("epsilon", [0.0, -1e-6])
def test_non_positive_epsilon_is_rejected(epsilon):
    with pytest.raises(IRSchemaError, match="floor_epsilon"):
        _module(floor_epsilon=epsilon)


def test_integer_input_is_rejected():
    with pytest.raises(IRSchemaError, match="BF16/FP32"):
        _module(dtype="int32")


def test_python_resume_preserves_semantics():
    module = _module()
    namespace = {}
    exec(fm.module_source(module), namespace)
    assert namespace["MODULE"].semantic_hash == module.semantic_hash