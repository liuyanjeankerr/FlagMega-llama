# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional early audits reject runtime adapters, including loop bodies."""

from dataclasses import replace

import pytest
from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.errors import IRVerificationError
from flagmega.ir.ops.core import construction_scope
from flagmega.options import CompileOptions
from flagmega.passes import g3_adapter_inventory
from flagmega.passes.g3_adapter_inventory import check_g3_adapters
from flagmega.stages import get_stage
from flagmega.targets import NvidiaSm90Target


def adapter_graph(family, *, constant=False):

    class Graph(fm.Module):

        def forward(self):
            value_type = fm.tensor_type("float32", (4, 4))
            value = (fm.F.builtin.splat_const(value_type, 1., name="source") if constant else self.input(
                "source", value_type))
            if family == "Pack":
                result = fm.F.tensors.pack(value, (2, ), axes=(1, ), name="adapter")
            elif family == "Unpack":
                packed = fm.F.tensors.pack(value, (2, ), axes=(1, ), name="packed")
                result = fm.F.tensors.unpack(packed, axes=(1, ), name="adapter")
            elif family == "Cast":
                result = fm.F.tensors.cast(value, "bfloat16", name="adapter")
            elif family == "Slice":
                result = fm.F.tensors.slice(value, starts=(0, ), ends=(2, ), axes=(0, ), name="adapter")
            else:
                result = fm.F.tensors.concat(value, value, axis=0, name="adapter")
            self.function("main", () if constant else (value, ), (result, ))

    return Graph(dialect="high_level", stage="stats_combined", entry="main").build()


@pytest.mark.parametrize("family", ("Pack", "Slice", "Cast", "Concat", "Unpack"))
def test_optional_gates_reject_runtime_boundaries_and_report_uses(family):
    source = adapter_graph(family)
    inventory = g3_adapter_inventory.g3_adapter_inventory(source, checkpoint="02_AutoPackingPass/After")
    assert inventory["runtime_counts"][family] == 1
    stage = get_stage("remove-unused-functions")
    assert stage.run(source, NvidiaSm90Target()).node_map["adapter"].op == source.node_map["adapter"].op
    with pytest.raises(IRVerificationError, match="G3.*producers=.*consumers="):
        Compiler(CompileOptions(require_adapter_free=True)).run_stage(source, stage.name)
    with pytest.raises(IRVerificationError, match="G3.*03_AutoDistributedPass/After"):
        check_g3_adapters(source, checkpoint="03_AutoDistributedPass/After")


def test_constant_island_uses_real_partition_proof_without_mutation():
    source = adapter_graph("Pack", constant=True)
    before = source.semantic_hash
    inventory = check_g3_adapters(source, checkpoint="02_AutoPackingPass/After")
    assert inventory["runtime_counts"]["Pack"] == 0
    assert inventory["offline_counts"]["Pack"] == 1
    assert inventory["adapters"][0]["offline_recipe"]["fingerprint"]
    assert source.semantic_hash == before and not source.constant_recipes


def test_loop_body_and_repeated_callee_are_not_hidden_by_entry_calls(tmp_path):
    builder = fm.IRBuilder(dialect="high_level", stage="stats_combined")
    tensor, index = fm.tensor_type("float32", (4, )), fm.tensor_type("int64", ())
    iv, carried = builder.var("iv", index), builder.var("carried", tensor)
    with construction_scope(builder):
        narrow = fm.F.tensors.cast(carried, "bfloat16", name="narrow")
        wide = fm.F.tensors.cast(narrow, "float32", name="wide")
    body = builder.region("body", (iv, carried), (wide, ), iter_count=1)
    x = builder.var("x", tensor)
    with construction_scope(builder):
        lo = fm.F.builtin.scalar_const(index, 0)
        hi = fm.F.builtin.scalar_const(index, 2)
        step = fm.F.builtin.scalar_const(index, 1)
        loop = fm.F.control.for_loop(lo, hi, step, x, body=body)
        output = fm.F.tensors.get_item(loop, 0)
    builder.function("main", (x, ), (output, ))
    source = builder.build(entry="main")
    inventory = g3_adapter_inventory.g3_adapter_inventory(source, checkpoint="02_AutoPackingPass/After")
    assert inventory["reachable_functions"] == ["body", "main"]
    assert inventory["scalar_casts"] == 2
    restored = fm.load_module(fm.emit_module(source, tmp_path / "loop.py"))
    with pytest.raises(IRVerificationError, match="G3"):
        check_g3_adapters(restored, checkpoint="03_AutoDistributedPass/After")


def _view_graph(*, strided=False):
    builder = fm.IRBuilder(dialect="high_level", stage="stats_combined")
    source = builder.var("source", fm.tensor_type("float32", (4, 4)))
    with construction_scope(builder):
        view = fm.F.tensors.slice(
            source, starts=(0,), ends=(4,) if strided else (2,), axes=(0,),
            steps=(2,) if strided else None, name="view")
        result = fm.F.nn.softmax(view, axis=-1, name="result")
    builder.function("main", (source,), (result,))
    return builder.build(entry="main")


def test_contiguous_slice_that_stays_local_is_a_zero_copy_view():
    source = _view_graph()
    inventory = check_g3_adapters(source, checkpoint="02_AutoPackingPass/After")
    assert inventory["runtime_counts"]["Slice"] == 0
    assert inventory["zero_copy_views"] == 1
    assert inventory["adapters"][0]["zero_copy_view"] is True


def test_strided_slice_is_still_a_runtime_adapter():
    source = _view_graph(strided=True)
    inventory = g3_adapter_inventory.g3_adapter_inventory(source, checkpoint="02_AutoPackingPass/After")
    assert inventory["runtime_counts"]["Slice"] == 1
    assert inventory["zero_copy_views"] == 0


def test_slice_is_not_a_view_while_its_source_is_rewritten():
    # No semantic op rewrites a tensor operand in place yet, so the kernel
    # that overwrites the source is modelled by its stored effect alone.
    source = _view_graph()
    view = source.node_map["view"]
    assert g3_adapter_inventory._is_zero_copy_view(source, view)
    consumer = next(node for node in source.nodes if node.op == "nn.softmax")
    rewritten = replace(source, nodes=tuple(
        replace(node, effect=fm.Effect("read_write", "source")) if node.id == consumer.id else node
        for node in source.nodes))
    assert not g3_adapter_inventory._is_zero_copy_view(rewritten, view)
