# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The CPU target's PyNTT paged-attention split ops accept one shard on a single-block mesh."""

from flagmega import ir as fm

LAYOUT = ("seq", "head", "dim")


def _typed(name: str, value_type: fm.IRType) -> fm.Node:
    return fm.Node(name, "builtin.var", (), value_type, attrs={"name": name})


def test_ntt_partial_accepts_one_shard_on_a_single_block_mesh():
    placement = fm.Placement((1, 1), "yx", "bb")
    query = fm.DistributedType(fm.tensor_type("bfloat16", (1, 4, 8)), (fm.SBP.broadcast(),) * 3, placement)
    layer = fm.DistributedType(fm.tensor_type("int32", ()), (), placement)
    result = fm.get_definition("ntt.paged_attention_partial").infer_type(
        (_typed("query", query), _typed("state", fm.RefType("paged_attention_kv_cache")), _typed("layer", layer)),
        {"scale": 8**-0.5, "layout": LAYOUT, "hidden_size": 32, "split_hierarchy_axis": 0, "split_count": 1},
    )
    assert tuple(field.partial for field in result.fields) == (
        fm.SBP.partial((0,), fm.ReduceOp.MAX),
        fm.SBP.partial((0,), fm.ReduceOp.SUM),
        fm.SBP.partial((0,), fm.ReduceOp.SUM),
    )


def test_ntt_combine_accepts_one_partial_shard():
    placement = fm.Placement((1, 1), "yx", "bb")
    policies = (fm.SBP.broadcast(),) * 3
    stats = fm.tensor_type("float32", (1, 4, 1))
    acc = fm.tensor_type("float32", (1, 4, 8))
    states = (
        fm.DistributedType(stats, policies, placement, fm.SBP.partial((0,), fm.ReduceOp.MAX)),
        fm.DistributedType(stats, policies, placement, fm.SBP.partial((0,), fm.ReduceOp.SUM)),
        fm.DistributedType(acc, policies, placement, fm.SBP.partial((0,), fm.ReduceOp.SUM)),
    )
    output = fm.DistributedType(fm.tensor_type("bfloat16", (1, 4, 8)), policies, placement)
    result = fm.get_definition("ntt.paged_attention_combine").infer_type(
        tuple(_typed(name, state) for name, state in zip(("max", "sum", "acc"), states)),
        {"layout": LAYOUT, "hidden_size": 32, "output_data_type": "bfloat16", "output_type": output,
         "split_hierarchy_axis": 0, "split_count": 1},
    )
    assert result == output
