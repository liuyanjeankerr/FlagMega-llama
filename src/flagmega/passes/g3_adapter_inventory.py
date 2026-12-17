# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed inventory of representation boundaries at the two early G3 gates."""

from flagmega.errors import IRVerificationError
from flagmega.ir import verify_module
from flagmega.ir.fusion import iter_fusions
from flagmega.passes.constants import ConstantPhase, constant_phase, freeze_constant_islands
from flagmega.passes.functions.graph import function_nodes


ADAPTERS = {"Pack": ("tensors.pack",), "Slice": ("tensors.slice",),
            "Cast": ("tensors.cast", "ntt.vectorized_cast", 'ftt.vectorized_cast'),
            "Concat": ("tensors.concat",), "Unpack": ("tensors.unpack",)}

_ALIASES = {"tir.buffer_view", "tir.buffer_subspan", "distributed.sharded_view",
            "builtin.get_item", "builtin.tuple"}


def _is_zero_copy_view(module, node) -> bool:
    """Whether a Slice is a storage view that `lower_tensor_subspans` can keep.

    The same three conditions the TIR planner re-proves: a dense static
    contiguous interval of the source, no use that escapes the function
    (outputs need owned storage), and no rewrite of the source storage
    before the view's last use.
    """
    from flagmega.ir.ops.tir.buffer_subspan import slice_subspan_attrs

    if slice_subspan_attrs(node, module) is None:
        return False
    views = _ALIASES | set(ADAPTERS["Slice"])
    roots = {}
    for value in module.nodes:
        roots[value.id] = (set().union(*(roots[v] for v in value.inputs))
                           if value.op in views else {value.id})
    storage = roots[node.inputs[0]]
    order = {value.id: index for index, value in enumerate(module.nodes)}
    aliases, last_use = {node.id}, order[node.id]
    for value in module.nodes[order[node.id] + 1:]:
        if aliases.intersection(value.inputs):
            last_use = order[value.id]
            if value.op in views:
                aliases.add(value.id)
    if any(alias in {value for function in module.functions for value in function.outputs}
           for alias in aliases):
        return False
    for value in module.nodes[order[node.id] + 1:last_use + 1]:
        if (value.effect.kind.value in {"write", "read_write"}
                and any(storage.intersection(roots[written]) for written in value.inputs)):
            return False
    return True


def g3_adapter_inventory(module, *, checkpoint):
    """Inspect reachable functions/lexical regions and immutable recipe proofs.

    Constant partitioning runs on an immutable copy, without reading weights
    or evaluating runtime values. Only nodes actually inside those recipes
    are classified offline; labels and parameter names carry no authority.
    """
    verify_module(module)
    pending, visited, owners = [module.entry], set(), {}
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        for node in function_nodes(module, module.function_map[name]):
            owners.setdefault(node.id, []).append(name)
            if node.op in {"builtin.call", "tir.call", "control.for"}:
                callee = str(node.attrs.get("callee", ""))
                if callee in module.function_map:
                    pending.append(callee)
    proof = freeze_constant_islands(module) if constant_phase(module) == ConstantPhase.OPEN else module
    recipes = {node.id: recipe for recipe in proof.constant_recipes for node in recipe.nodes}
    rows, fused = [], []
    for node in module.nodes:
        if node.id not in owners:
            continue
        family = next((name for name, ops in ADAPTERS.items() if node.op in ops), None)
        if family is not None:
            recipe = recipes.get(node.id)
            view = family == "Slice" and recipe is None and _is_zero_copy_view(module, node)
            rows.append({"id": node.id, "op": node.op, "family": family,
                         "functions": owners[node.id], "type": node.type.to_data(),
                         "producers": list(node.inputs),
                         "consumers": [user.id for user in module.nodes if node.id in user.inputs],
                         "zero_copy_view": view,
                         "offline_recipe": None if recipe is None else
                         {"id": recipe.id, "fingerprint": recipe.fingerprint, "outputs": list(recipe.outputs)}})
        bodies = tuple(iter_fusions(node.attrs))
        if bodies:
            # Reuse the owning emitter's capability proof. A Fusion object is
            # not an exemption for unsupported expressions or hidden copies.
            from flagmega.codegen.triton.fusion import can_fuse
            if not can_fuse(node, module):
                raise IRVerificationError("G3: unsupported PreOps/PostOps owner.",
                                          stage=module.stage, node_id=node.id)
            for body in bodies:
                fused.append({"owner": node.id, "fingerprint": body.fingerprint,
                              "conversions": [{"id": value.id, "op": value.op,
                                               "type": value.type.to_data(),
                                               "rounding_contract": value.attrs.get("rounding_contract")}
                                              for value in body.nodes if value.op in ADAPTERS["Cast"]]})
    return {"schema": "flagmega.typed-g3-inventory/v1", "checkpoint": checkpoint,
            "stage": module.stage, "semantic_hash": module.semantic_hash,
            "entry": module.entry, "reachable_functions": sorted(visited),
            "runtime_counts": {name: sum(_is_runtime(row) and row["family"] == name
                                         for row in rows) for name in ADAPTERS},
            "zero_copy_views": sum(row["zero_copy_view"] for row in rows),
            "offline_counts": {name: sum(row["family"] == name and row["offline_recipe"] is not None
                                         for row in rows) for name in ADAPTERS},
            "scalar_casts": sum(_is_runtime(row) and row["op"] == "tensors.cast" for row in rows),
            "numeric_vector_casts": sum(_is_runtime(row) and row["op"] in {"ntt.vectorized_cast", "ftt.vectorized_cast"}
                                        for row in rows),
            "adapters": rows, "supported_fusions": fused}


def _is_runtime(row) -> bool:
    return row["offline_recipe"] is None and not row["zero_copy_view"]


def check_g3_adapters(module, *, checkpoint):
    inventory = g3_adapter_inventory(module, checkpoint=checkpoint)
    runtime = [row for row in inventory["adapters"] if _is_runtime(row)]
    if runtime:
        row = runtime[0]
        raise IRVerificationError(
            f"G3 at {checkpoint}: runtime {row['op']} remains; "
            f"producers={row['producers']}, consumers={row['consumers']}; counts={inventory['runtime_counts']}.",
            stage=module.stage, node_id=row["id"])
    return inventory


__all__ = ["ADAPTERS", "g3_adapter_inventory", "check_g3_adapters"]
