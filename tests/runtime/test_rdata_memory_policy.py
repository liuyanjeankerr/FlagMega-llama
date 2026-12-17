# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Selective rdata memory policy: per-tensor residency (WILLNEED/mlock) and
anonymous transparent huge pages for the random-gather PLE table.

The whole rdata image is one file mapping; the PLE n-gram table is a broadcast
dense sub-range that cannot use file THP (CONFIG_READ_ONLY_THP_FOR_FS) and is
too large to mlock whole on a 30 GiB board.  These tests pin the policy that
selects which tensor ranges get which treatment, and that applying it never
permutes the verified bytes.
"""

import mmap
import os
import sys

import pytest

from flagmega.runtime import module as rtmod


ENTRIES = [
    {"buffer": "w_token_embd_weight.reshard2", "offset": 0, "nbytes": 4096},
    {"buffer": "w_per_layer_token_embd_weight.reshard46", "offset": 4096, "nbytes": 8192},
    {"buffer": "w_layer_0_expert_bank.reshard40", "offset": 12288, "nbytes": 4096},
]


def _policy(willneed=(), mlock=(), thp=(), exclude=()):
    return {"willneed": tuple(willneed), "mlock": tuple(mlock),
            "thp": tuple(thp), "exclude": tuple(exclude)}


def test_actions_empty_policy_is_noop():
    assert rtmod._rdata_memory_actions(ENTRIES, _policy()) == []


def test_actions_willneed_matches_ple_substring():
    acts = rtmod._rdata_memory_actions(ENTRIES, _policy(willneed=("per_layer_token_embd",)))
    assert acts == [("willneed", "w_per_layer_token_embd_weight.reshard46", 4096, 8192)]


def test_actions_thp_supersedes_willneed_for_same_range():
    acts = rtmod._rdata_memory_actions(
        ENTRIES, _policy(willneed=("per_layer",), thp=("per_layer",)))
    kinds = [a[0] for a in acts]
    assert "thp" in kinds
    assert "willneed" not in kinds


def test_actions_mlock_is_additive():
    acts = rtmod._rdata_memory_actions(ENTRIES, _policy(mlock=("expert_bank",)))
    assert acts == [("mlock", "w_layer_0_expert_bank.reshard40", 12288, 4096)]


def test_actions_multiple_tensors_preserve_index_order():
    acts = rtmod._rdata_memory_actions(
        ENTRIES, _policy(willneed=("w_token_embd", "expert_bank")))
    assert [a[1] for a in acts] == [
        "w_token_embd_weight.reshard2", "w_layer_0_expert_bank.reshard40"]


def test_env_policy_parses_comma_lists(monkeypatch):
    monkeypatch.setenv("FLAGMEGA_RDATA_WILLNEED_TENSORS", "per_layer_token_embd,expert_bank")
    monkeypatch.setenv("FLAGMEGA_RDATA_THP_TENSORS", "")
    monkeypatch.setenv("FLAGMEGA_RDATA_MLOCK_TENSORS", "")
    monkeypatch.setenv("FLAGMEGA_RDATA_EXCLUDE_TENSORS", "")
    pol = rtmod._rdata_memory_policy_from_env()
    assert pol["willneed"] == ("per_layer_token_embd", "expert_bank")
    assert pol["thp"] == ()
    assert pol["mlock"] == ()
    assert pol["exclude"] == ()


def test_actions_star_matches_all_and_exclude_removes_ple():
    acts = rtmod._rdata_memory_actions(
        ENTRIES, _policy(mlock=("*",), exclude=("per_layer",)))
    assert [a[1] for a in acts] == [
        "w_token_embd_weight.reshard2", "w_layer_0_expert_bank.reshard40"]
    assert all(a[0] == "mlock" for a in acts)


def test_actions_exclude_suppresses_every_kind():
    acts = rtmod._rdata_memory_actions(
        ENTRIES, _policy(willneed=("*",), thp=("*",), mlock=("*",), exclude=("expert_bank",)))
    assert all("expert_bank" not in a[1] for a in acts)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux mmap memory policy")
def test_policy_preserves_verified_bytes(tmp_path):
    data = bytes(range(256)) * 64
    image = tmp_path / "img.bin"
    image.write_bytes(data)
    entries = [{"buffer": "ple_table", "offset": 0, "nbytes": len(data)}]
    fd = os.open(str(image), os.O_RDONLY)
    try:
        mapping = mmap.mmap(fd, len(data), flags=mmap.MAP_PRIVATE,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE)
        rtmod._apply_rdata_memory_policy(
            mapping, entries, image_fd=fd, policy=_policy(willneed=("ple_table",)))
        assert mapping[:] == data
        rtmod._apply_rdata_memory_policy(
            mapping, entries, image_fd=fd, policy=_policy(thp=("ple_table",)))
        assert mapping[:] == data
        mapping.close()
    finally:
        os.close(fd)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux mmap memory policy")
def test_policy_rounds_unaligned_tensor_range_to_pages(tmp_path):
    """rdata tensors are 256-byte aligned, not page aligned; the policy must round
    the range out to whole pages and still preserve every byte (including the
    neighbouring tensors' partial pages)."""
    page = os.sysconf("SC_PAGE_SIZE")
    data = bytes((i * 7 + 3) % 256 for i in range(page * 3))
    image = tmp_path / "img.bin"
    image.write_bytes(data)
    entries = [{"buffer": "ple_table", "offset": 256, "nbytes": page * 2 - 512}]
    fd = os.open(str(image), os.O_RDONLY)
    try:
        mapping = mmap.mmap(fd, len(data), flags=mmap.MAP_PRIVATE,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE)
        rtmod._apply_rdata_memory_policy(
            mapping, entries, image_fd=fd, policy=_policy(thp=("ple_table",)))
        assert mapping[:] == data
        rtmod._apply_rdata_memory_policy(
            mapping, entries, image_fd=fd, policy=_policy(willneed=("ple_table",)))
        assert mapping[:] == data
        mapping.close()
    finally:
        os.close(fd)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux mmap memory policy")
def test_policy_thp_tail_tensor_rounds_past_eof(tmp_path):
    """The image need not be page-padded.  A tail tensor whose rounded range
    extends past EOF must copy only the real bytes (no short-read crash) and
    leave every indexed byte intact."""
    page = os.sysconf("SC_PAGE_SIZE")
    data = bytes((i * 11 + 5) % 256 for i in range(page * 2 + 2560))
    image = tmp_path / "img.bin"
    image.write_bytes(data)
    entries = [{"buffer": "tail_table", "offset": page, "nbytes": page + 2560}]
    fd = os.open(str(image), os.O_RDONLY)
    try:
        mapping = mmap.mmap(fd, len(data), flags=mmap.MAP_PRIVATE,
                            prot=mmap.PROT_READ | mmap.PROT_WRITE)
        rtmod._apply_rdata_memory_policy(
            mapping, entries, image_fd=fd, policy=_policy(thp=("tail_table",)))
        assert mapping[:] == data
        mapping.close()
    finally:
        os.close(fd)