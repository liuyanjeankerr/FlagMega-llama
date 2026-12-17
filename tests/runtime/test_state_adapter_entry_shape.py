# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.ir.ops.nn._dsa_indexer_state import DsaIndexerStateConfig
from flagmega.ir.ops.nn._gdn_state import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn._paged_attention_state import PagedAttentionStateConfig
from flagmega.runtime import module as runtime_module


@pytest.mark.parametrize("input_type,extra_tensor", (
    (fm.tensor_type("bfloat16", (2, 16)), False),
    (fm.tensor_type("int64", (1, )), False),
    (fm.tensor_type("int32", (1, 1)), False),
    (fm.tensor_type("int32", ("tokens", )), False),
    (fm.tensor_type("int32", (2, )), False),
    (fm.tensor_type("int32", (1, )), True),
))
@pytest.mark.parametrize("state_type", (
    GatedDeltaNetStateConfig(1, 1, 2, 4, 4, 4, 16).ref_type,
    PagedAttentionStateConfig(1, 2, 8).ref_type,
))
def test_state_fields_alone_do_not_select_single_token_convenience_adapter(monkeypatch, input_type, extra_tensor,
                                                                           state_type):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("input", input_type)
    state = builder.var("state", state_type)
    parameters = [value, state]
    if extra_tensor:
        parameters.append(builder.var("weights", fm.tensor_type("bfloat16", (16, 16))))
    builder.function("main", parameters, (value, state))
    module = fm.verify_module(builder.build(entry="main"))
    marker = object()
    monkeypatch.setattr(runtime_module, "GeneratedTirCallGraphModule", lambda *args: marker)
    for name in ("GeneratedTirGatedDeltaNetModule", "GeneratedTirPagedAttentionModelModule",
                 "GeneratedTirPagedAttentionLayerModule", "GeneratedTirPagedAttentionPrefillModule"):
        monkeypatch.setattr(runtime_module, name,
                            lambda *args: pytest.fail("The single-token adapter does not implement this entry ABI."))
    assert runtime_module.create_tir_runtime(None, None, module, None) is marker


@pytest.mark.parametrize("with_dsa", (False, True))
def test_composite_adapter_selection_returns_type_before_construction(monkeypatch, with_dsa):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    token = builder.var("input_ids", fm.tensor_type("int32", (1, )))
    paged = builder.var("paged_state", PagedAttentionStateConfig(1, 2, 8).ref_type)
    parameters = [token, paged]
    abi = {
        "schema": "flagmega.composite-abi/v1",
        "tensor_states": (),
        "paged_state": {"input": str(paged), "output": str(paged)},
    }
    if with_dsa:
        dsa = builder.var("dsa_state", DsaIndexerStateConfig((0, ), 8, 4, 2).ref_type)
        parameters.append(dsa)
        abi["dsa_state"] = {"input": str(dsa), "output": str(dsa)}
    builder.metadata["composite_abi"] = abi
    builder.function("main", parameters, parameters)
    module = fm.verify_module(builder.build(entry="main"))
    constructed = []

    class Adapter:

        def __init__(self, *args):
            constructed.append(args)

    monkeypatch.setattr(runtime_module, "GeneratedTirCompositeModelModule", Adapter)
    # Both Triton and C++ factories need the class before they construct it.
    assert runtime_module.tir_runtime_type(module) is Adapter
    assert not constructed
    artifact, manifest, kernel = object(), object(), object()
    runtime = runtime_module.create_tir_runtime(artifact, manifest, module, kernel)
    assert isinstance(runtime, Adapter)
    assert constructed == [(artifact, manifest, module, kernel)]


@pytest.mark.parametrize("distributed", (False, True))
@pytest.mark.parametrize("state_type,adapter", (
    (GatedDeltaNetStateConfig(1, 1, 2, 4, 4, 4, 16).ref_type, "GeneratedTirGatedDeltaNetModule"),
    (PagedAttentionStateConfig(1, 2, 8).ref_type, "GeneratedTirPagedAttentionLayerModule"),
))
def test_single_token_logical_entry_keeps_convenience_adapter(monkeypatch, distributed, state_type, adapter):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    input_type = fm.tensor_type("int32", (1, ))
    if distributed:
        input_type = fm.DistributedType(input_type, (fm.SBP.broadcast(), ), fm.Placement((2, ), "x", "b"))
    value = builder.var("input_ids", input_type)
    state = builder.var("state", state_type)
    builder.function("main", (value, state), (value, state))
    module = fm.verify_module(builder.build(entry="main"))
    marker = object()
    monkeypatch.setattr(runtime_module, adapter, lambda *args: marker)
    assert runtime_module.create_tir_runtime(None, None, module, None) is marker


@pytest.mark.parametrize("tokens,logits_shape,adapter", (
    (4, (1, 16), "GeneratedTirPagedAttentionPrefillModule"),
    (4, (4, 16), "GeneratedTirCallGraphModule"),
    (4, (1, 16), "GeneratedTirCallGraphModule"),
))
def test_multi_token_paged_entry_selects_prefill_adapter_only_for_last_token_logits(
        monkeypatch, tokens, logits_shape, adapter):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("input_ids", fm.tensor_type("int32", (tokens, )))
    state = builder.var("state", PagedAttentionStateConfig(1, 2, 8).ref_type)
    logits = builder.var("logits", fm.tensor_type("float32", logits_shape))
    outputs = (logits, state)
    if adapter == "GeneratedTirCallGraphModule" and logits_shape == (1, 16):
        builder.function("main", (value, state), (builder.var("extra", fm.tensor_type("float32", (2, ))), *outputs))
    else:
        builder.function("main", (value, state), outputs)
    module = fm.verify_module(builder.build(entry="main"))
    for name in ("GeneratedTirGatedDeltaNetModule", "GeneratedTirPagedAttentionModelModule",
                 "GeneratedTirPagedAttentionLayerModule"):
        monkeypatch.setattr(runtime_module, name, lambda *args: pytest.fail("wrong adapter"))
    if adapter == "GeneratedTirPagedAttentionPrefillModule":
        monkeypatch.setattr(runtime_module, adapter, lambda *args: None)
        assert runtime_module.tir_runtime_type(module) is runtime_module.GeneratedTirPagedAttentionPrefillModule
    else:
        assert runtime_module.tir_runtime_type(module).__name__ == adapter
