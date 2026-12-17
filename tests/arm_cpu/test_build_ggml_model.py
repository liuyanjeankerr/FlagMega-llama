# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""build_ggml.py must build a Qwen4 (qwen4exp) provider package as well as Qwen3.5.

The Qwen4 compile backend is qwen4_compile.py (Qwen4GgufImporter, verify_module, int8
activations, a shared rdata cache), not the Qwen3.5 prefill_probe.py.  These tests pin
the per-program compile command without running a compiler: subprocess is mocked and
the source artifact directory the function renames is pre-created.
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "arm_cpu" / "build_ggml.py"
_spec = importlib.util.spec_from_file_location("build_ggml_under_test", _SCRIPT)
bg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bg)


@pytest.fixture
def captured(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="COMPILE DONE\n", stderr="")

    monkeypatch.setattr(bg.subprocess, "run", fake_run)
    return calls


def _stage_source(out, name):
    (out / ".work" / name).mkdir(parents=True)


def test_qwen4_prefill_uses_qwen4_compile_backend(captured, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    _stage_source(out, "prefill512")
    bg.compile_program(out, 512, 4096, False, model="qwen4")
    cmd = captured[0]
    assert cmd[0] == sys.executable
    assert cmd[1].endswith("qwen4_compile.py")
    assert cmd[cmd.index("--phase") + 1] == "prefill"
    assert cmd[cmd.index("--tokens") + 1] == "512"
    assert cmd[cmd.index("--num-blocks") + 1] == "1"
    assert cmd[cmd.index("--block-size") + 1] == "4096"
    assert "--int8-activations" in cmd
    assert (out / "prefill512").is_dir()


def test_qwen4_decode_uses_decode_phase_one_token(captured, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    _stage_source(out, "decode")
    bg.compile_program(out, 1, 4096, False, model="qwen4")
    cmd = captured[0]
    assert cmd[1].endswith("qwen4_compile.py")
    assert cmd[cmd.index("--phase") + 1] == "decode"
    assert cmd[cmd.index("--tokens") + 1] == "1"
    assert (out / "decode").is_dir()


def test_qwen4_all_logits_only_for_prefill(captured, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    _stage_source(out, "prefill128")
    bg.compile_program(out, 128, 4096, True, model="qwen4")
    assert "--all-logits" in captured[0]


def test_qwen35_still_uses_prefill_probe(captured, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / ".work" / "full" / "prefill512").mkdir(parents=True)
    bg.compile_program(out, 512, 4096, False, model="qwen35")
    cmd = captured[0]
    assert cmd[1].endswith("prefill_probe.py")
    assert "compile" in cmd
    assert (out / "prefill512").is_dir()