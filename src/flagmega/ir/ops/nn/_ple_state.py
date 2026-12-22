# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Persistent PLE (per-layer-embedding) convolution history state for Qwen4."""

from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.core.model import RefType, TensorType, tensor_type
from flagmega.ir.types import DType


@dataclass(frozen=True)
class PleStateConfig:
    """One F32 history plane per PLE layer: (layers, history, channels).

    ``history`` holds ``(conv_kernel - 1) * dilation`` rows of the normalized
    PLE values that the dilated depthwise convolution taps; the kernel taps
    read rows ``k * dilation`` and the state shifts by one row per token.
    """

    num_layers: int
    channels: int
    history: int

    def __post_init__(self) -> None:
        for name, value in (("num_layers", self.num_layers), ("channels", self.channels),
                            ("history", self.history)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise IRSchemaError(f"PLE state {name} must be a positive integer.")

    @property
    def ref_type(self) -> RefType:
        return RefType("qwen4_ple_state", (("history", self.history_type()),))

    def history_type(self) -> TensorType:
        return tensor_type(DType.FLOAT32, (self.num_layers, self.history, self.channels))


@dataclass
class PleState:
    """Torch backing for the PLE history state."""

    history: object
    config: PleStateConfig

    def clone(self) -> PleState:
        return PleState(self.history.clone(), self.config)

    def history_layer(self, layer_id: int = 0):
        self._validate_layer(layer_id)
        return self.history[layer_id]

    def update_history_layer(self, value, layer_id: int = 0) -> None:
        self._validate_layer(layer_id)
        expected = (self.config.history, self.config.channels)
        if tuple(value.shape) != expected:
            raise EvaluationError(f"Logical PLE history layer must have shape {expected}.")
        self.history[layer_id].copy_(value)

    def validate(self) -> None:
        torch = _torch()
        expected = (self.config.num_layers, self.config.history, self.config.channels)
        if tuple(self.history.shape) != expected or self.history.dtype != torch.float32:
            raise EvaluationError(
                f"PLE history state must be F32{expected}, got "
                f"{self.history.dtype}{tuple(self.history.shape)}.")

    def _validate_layer(self, layer_id: int) -> None:
        self.validate()
        if isinstance(layer_id, bool) or layer_id < 0 or layer_id >= self.config.num_layers:
            raise EvaluationError(f"PLE layer id {layer_id!r} is outside [0, {self.config.num_layers}).")

    def __flagmega_ref_slice__(self, index: int, length: int = 1):
        self._validate_layer(index)
        if length <= 0 or index + length > self.config.num_layers:
            raise EvaluationError("PLE reference slice is outside the layer extent.")
        return PleState(self.history[index:index + length], replace(self.config, num_layers=length))


def create_ple_state(config: PleStateConfig, *, device: str = "cpu"):
    torch = _torch()
    return PleState(
        torch.zeros((config.num_layers, config.history, config.channels), dtype=torch.float32, device=device),
        config)


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("PLE state creation requires PyTorch.") from error
    return torch


__all__ = ["PleState", "PleStateConfig", "create_ple_state"]
