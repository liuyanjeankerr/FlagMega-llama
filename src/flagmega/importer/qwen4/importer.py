# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 full-model importer entry point (native GGUF checkpoints)."""

from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.core.checkpoint import checkpoint_from_path
from flagmega.importer.qwen4.gguf import Qwen4GgufImporter


class Qwen4Importer:
    """Import the complete Qwen4 text decoder; HC/PLE require the full stream."""

    def __init__(self, checkpoint, *, layer=None, revision=None, **options):
        if layer is not None:
            raise ImporterError("Qwen4 imports the full model only; single-layer import is unsupported.")
        self._checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self._revision = revision
        self._options = options

    def import_module(self):
        return Qwen4GgufImporter(self._checkpoint, layer=None, revision=self._revision,
                                 **self._options).import_module()


__all__ = ["Qwen4Importer"]