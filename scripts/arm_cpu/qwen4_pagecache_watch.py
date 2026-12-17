#!/usr/bin/env python3
"""Sample page-cache residency of the Qwen4 working set while a bench runs.

Answers two questions from the optimization log (N7/N8, plan items 6-7):
  * does llama.cpp keep GGUF file pages resident next to the rdata pool
    (a third copy of the working set competing for 30 GB)?
  * how much of rdata / the PLE table stays resident across pp512 -> tg128?

Residency comes from mincore(2) on a PROT_READ mapping of each file; mapping
and mincore never fault pages in, so the watcher does not disturb the cache.
One line per sample: resident GiB per region, MemAvailable, Cached, and the
deltas of system major faults, reclaim (pgsteal) and the bench's majflt.

Usage (on the board):
  python3 qwen4_pagecache_watch.py --gguf $GGUF --file rdata=$RDATA \
      [--pid $(pgrep -n llama-bench) | --wait-comm llama-bench] [--interval 2]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import mmap
import os
import sys
import time

PAGE = os.sysconf("SC_PAGE_SIZE")
GIB = float(1 << 30)
PLE_TENSOR = "per_layer_token_embd.weight"

libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
                      ctypes.c_int, ctypes.c_long]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
MAP_FAILED = ctypes.c_void_p(-1).value


class Mapped:
    """A read-only shared mapping used only for mincore."""

    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        self.pages = (self.size + PAGE - 1) // PAGE
        fd = os.open(path, os.O_RDONLY)
        try:
            addr = libc.mmap(None, self.size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        finally:
            os.close(fd)
        if addr in (None, MAP_FAILED):
            raise OSError(ctypes.get_errno(), f"mmap {path}")
        self.addr = addr
        self.vec = ctypes.create_string_buffer(self.pages)

    def sample(self) -> bytes:
        if libc.mincore(ctypes.c_void_p(self.addr), self.size, self.vec) != 0:
            raise OSError(ctypes.get_errno(), f"mincore {self.path}")
        return self.vec.raw


def resident_gib(vec: bytes, first_page: int, last_page: int) -> float:
    chunk = vec[first_page:last_page]
    return (len(chunk) - chunk.count(0)) * PAGE / GIB


def ple_range(gguf_path: str) -> tuple[int, int] | None:
    try:
        from gguf import GGUFReader  # gguf-py from the llama.cpp tree
    except ImportError:
        print("# gguf-py not importable; GGUF reported as one region", file=sys.stderr)
        return None
    reader = GGUFReader(gguf_path, "r")
    for tensor in reader.tensors:
        if tensor.name == PLE_TENSOR:
            start = int(tensor.data_offset)
            return start // PAGE, (start + int(tensor.n_bytes) + PAGE - 1) // PAGE
    print(f"# {PLE_TENSOR} not found in GGUF", file=sys.stderr)
    return None


def read_kv(path: str, keys: set[str], sep: str | None = None) -> dict[str, int]:
    out: dict[str, int] = {}
    with open(path) as handle:
        for line in handle:
            parts = line.replace(":", " ").split(sep)
            if parts and parts[0] in keys:
                out[parts[0]] = int(parts[1])
    return out


def vm_counters() -> dict[str, int]:
    vm = read_kv("/proc/vmstat", {"pgmajfault", "pgsteal_kswapd", "pgsteal_direct",
                                  "pgscan_kswapd", "pgscan_direct"})
    mem = read_kv("/proc/meminfo", {"MemAvailable", "Cached"})
    vm.update(mem)
    return vm


def proc_majflt(pid: int | None) -> int | None:
    if pid is None:
        return None
    try:
        with open(f"/proc/{pid}/stat") as handle:
            fields = handle.read().rsplit(")", 1)[1].split()
        return int(fields[9])  # field 12 (majflt), counted after the comm
    except (FileNotFoundError, ProcessLookupError):
        return None


def find_pid(comm: str, timeout: float) -> int | None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        for entry in os.listdir("/proc"):
            if entry.isdigit():
                try:
                    with open(f"/proc/{entry}/comm") as handle:
                        if handle.read().strip() == comm:
                            return int(entry)
                except OSError:
                    continue
        time.sleep(0.2)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gguf", help="GGUF file; split into ple / gguf_rest regions")
    parser.add_argument("--file", action="append", default=[], metavar="NAME=PATH",
                        help="extra whole-file region, e.g. rdata=.../rdata.bin")
    parser.add_argument("--pid", type=int, help="bench pid; stop when it exits")
    parser.add_argument("--wait-comm", help="wait for a process with this comm, then follow it")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--count", type=int, default=0, help="samples (0 = until pid exits / Ctrl-C)")
    args = parser.parse_args()

    regions: list[tuple[str, Mapped, int, int]] = []
    if args.gguf:
        gguf = Mapped(args.gguf)
        ple = ple_range(args.gguf)
        if ple:
            regions.append(("ple", gguf, ple[0], ple[1]))
            regions.append(("gguf_head", gguf, 0, ple[0]))
            regions.append(("gguf_tail", gguf, ple[1], gguf.pages))
        else:
            regions.append(("gguf", gguf, 0, gguf.pages))
    for spec in args.file:
        name, _, path = spec.partition("=")
        mapped = Mapped(path)
        regions.append((name, mapped, 0, mapped.pages))
    if not regions:
        parser.error("give --gguf and/or --file")

    pid = args.pid
    if pid is None and args.wait_comm:
        pid = find_pid(args.wait_comm, 600.0)
        if pid is None:
            print(f"# no process named {args.wait_comm} within 600s", file=sys.stderr)
            return 1
    for name, mapped, first, last in regions:
        print(f"# {name}: {mapped.path} pages {first}..{last} "
              f"({(last - first) * PAGE / GIB:.2f} GiB)")
    print("# t_s " + " ".join(f"{name}_GiB" for name, *_ in regions)
          + " MemAvail_GiB Cached_GiB d_pgmajfault d_pgsteal d_pgscan d_pid_majflt")

    t0 = time.time()
    prev = vm_counters()
    prev_pid = proc_majflt(pid)
    samples = 0
    try:
        while True:
            vectors: dict[int, bytes] = {}
            cols = []
            for _name, mapped, first, last in regions:
                vec = vectors.setdefault(id(mapped), mapped.sample())
                cols.append(f"{resident_gib(vec, first, last):7.2f}")
            cur = vm_counters()
            cur_pid = proc_majflt(pid)
            steal = (cur.get("pgsteal_kswapd", 0) + cur.get("pgsteal_direct", 0)
                     - prev.get("pgsteal_kswapd", 0) - prev.get("pgsteal_direct", 0))
            scan = (cur.get("pgscan_kswapd", 0) + cur.get("pgscan_direct", 0)
                    - prev.get("pgscan_kswapd", 0) - prev.get("pgscan_direct", 0))
            d_pid = (cur_pid - prev_pid) if (cur_pid is not None and prev_pid is not None) else "-"
            print(f"{time.time() - t0:7.1f} " + " ".join(cols)
                  + f" {cur['MemAvailable'] / (1 << 20):6.2f} {cur['Cached'] / (1 << 20):6.2f}"
                  + f" {cur['pgmajfault'] - prev['pgmajfault']} {steal} {scan} {d_pid}",
                  flush=True)
            prev, prev_pid = cur, cur_pid
            samples += 1
            if args.count and samples >= args.count:
                break
            if pid is not None and cur_pid is None:
                print("# bench exited")
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
