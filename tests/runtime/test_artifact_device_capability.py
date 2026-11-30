# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nvidia-sm89 pins an exact Ada (8, 9) capability, not any 8.x GPU.

The Sm89Capability resource model (Ada opt-in smem / register file) does not
describe other 8.x parts such as A100 (sm_80), so the device check must match
(8, 9) exactly rather than the compute-capability major alone.
"""

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.module import _validate_artifact_device


class _FakeCuda:

    def __init__(self, capability):
        self._capability = capability

    def is_available(self):
        return True

    def get_device_capability(self, _device):
        return self._capability


class _FakeTorch:

    def __init__(self, capability):
        self.cuda = _FakeCuda(capability)

    def device(self, name):
        return name


def test_nvidia_sm89_accepts_exact_ada():
    _validate_artifact_device(_FakeTorch((8, 9)), "cuda", "nvidia-sm89")


@pytest.mark.parametrize("capability", [(8, 0), (8, 6), (8, 7), (7, 5), (9, 0)])
def test_nvidia_sm89_rejects_non_ada(capability):
    with pytest.raises(RuntimeContractError):
        _validate_artifact_device(_FakeTorch(capability), "cuda", "nvidia-sm89")


@pytest.mark.parametrize("target,capability", [("nvidia-sm90", (9, 0)), ("nvidia-sm120", (12, 0))])
def test_other_nvidia_targets_remain_exact(target, capability):
    _validate_artifact_device(_FakeTorch(capability), "cuda", target)
    with pytest.raises(RuntimeContractError):
        _validate_artifact_device(_FakeTorch((capability[0], capability[1] + 1)), "cuda", target)


class _FakeDevice:
    def __init__(self, device_type):
        self.type = device_type


class _FakeCpuTorch:
    def device(self, name):
        return _FakeDevice("cpu" if name == "cpu" else "cuda")


def _cpu_codegen(*, policy="emulated-grid/v1", required_isa=(), worker_count=None):
    contract = {
        "execution_policy": policy,
        "target_architecture": "aarch64",
        "required_isa": list(required_isa),
    }
    if worker_count is not None:
        contract["worker_count"] = worker_count
    return {"cpu_execution": contract}


@pytest.mark.parametrize("machine", ["arm64", "aarch64"])
def test_cpu_generic_artifact_accepts_aarch64_hosts(monkeypatch, machine):
    monkeypatch.setattr("flagmega.runtime.module.platform.machine", lambda: machine)
    _validate_artifact_device(_FakeCpuTorch(), "cpu", "cpu-aarch64", _cpu_codegen())


def test_cpu_sve_artifact_checks_host_features(monkeypatch):
    monkeypatch.setattr("flagmega.runtime.module.platform.machine", lambda: "aarch64")
    monkeypatch.setattr(
        "flagmega.runtime.module._cpu_host_isa",
        lambda: frozenset({"sve2", "svebf16"}),
    )
    _validate_artifact_device(
        _FakeCpuTorch(), "cpu", "cpu-aarch64",
        _cpu_codegen(required_isa=("sve2", "svebf16")),
    )
    monkeypatch.setattr(
        "flagmega.runtime.module._cpu_host_isa",
        lambda: frozenset({"sve2"}),
    )
    with pytest.raises(RuntimeContractError, match="svebf16"):
        _validate_artifact_device(
            _FakeCpuTorch(), "cpu", "cpu-aarch64",
            _cpu_codegen(required_isa=("sve2", "svebf16")),
        )


@pytest.mark.parametrize("machine", ["x86_64", "unknown"])
def test_cpu_artifact_rejects_wrong_host_architecture(monkeypatch, machine):
    monkeypatch.setattr("flagmega.runtime.module.platform.machine", lambda: machine)
    with pytest.raises(RuntimeContractError, match="aarch64 host"):
        _validate_artifact_device(_FakeCpuTorch(), "cpu", "cpu-aarch64", _cpu_codegen())


def test_cpu_artifact_rejects_missing_or_unknown_execution_contract(monkeypatch):
    monkeypatch.setattr("flagmega.runtime.module.platform.machine", lambda: "aarch64")
    with pytest.raises(RuntimeContractError, match="no execution/ISA contract"):
        _validate_artifact_device(_FakeCpuTorch(), "cpu", "cpu-aarch64", {})
    with pytest.raises(RuntimeContractError, match="execution policy"):
        _validate_artifact_device(
            _FakeCpuTorch(), "cpu", "cpu-aarch64", _cpu_codegen(policy="unknown/v1")
        )


def test_cpu_worker_artifact_validates_worker_count(monkeypatch):
    monkeypatch.setattr("flagmega.runtime.module.platform.machine", lambda: "aarch64")
    _validate_artifact_device(
        _FakeCpuTorch(), "cpu", "cpu-aarch64",
        _cpu_codegen(policy="cpu-worker/v1", worker_count=4),
    )
    for worker_count in (None, 0, -1, 1025, True):
        with pytest.raises(RuntimeContractError):
            _validate_artifact_device(
                _FakeCpuTorch(), "cpu", "cpu-aarch64",
                _cpu_codegen(policy="cpu-worker/v1", worker_count=worker_count),
            )
    with pytest.raises(RuntimeContractError, match="requires execution_policy"):
        _validate_artifact_device(
            _FakeCpuTorch(), "cpu", "cpu-aarch64", _cpu_codegen(worker_count=4)
        )


def test_cpu_sve_artifact_rejects_undetectable_host_isa(monkeypatch):
    monkeypatch.setattr("flagmega.runtime.module.platform.machine", lambda: "aarch64")
    monkeypatch.setattr("flagmega.runtime.module._cpu_host_isa", lambda: None)
    with pytest.raises(RuntimeContractError, match="undetectable"):
        _validate_artifact_device(
            _FakeCpuTorch(), "cpu", "cpu-aarch64", _cpu_codegen(required_isa=("sve2",))
        )

