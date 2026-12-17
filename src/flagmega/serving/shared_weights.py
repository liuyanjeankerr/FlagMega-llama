# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One physical copy of the weights between llama.cpp and FlagMega's CPU programs.

The FlagMega artifact image ``assets/rdata.bin`` holds the same quantized bytes
as the GGUF checkpoint, only permuted: routed experts are packed per expert as
``I`` interleaved ``(gate_i | up_i)`` rows followed by the ``H`` down rows,
every other tensor is stored as-is or re-laid-out.  This module builds a
*share map* that tells the ggml-flagos cpu-aarch64 provider
(FLAGOS_CPU_AARCH64_SHARE_MAP) where each GGUF tensor's bytes live inside the
image and with which row/expert strides: llama.cpp's weight tensors are placed
in the rdata pool the FlagMega programs read, so the weights exist once.

    python -m flagmega.serving.shared_weights map <artifact> <gguf> <out.map> --allow-disk

``stage`` copies an artifact onto a huge-page tmpfs (a file-backed pool,
FLAGOS_CPU_AARCH64_POOL=file).

Matching is by content, never by name translation: an expert bank is located
by its first gate/up rows and then compared byte for byte; any other GGUF
tensor is shared only when an image entry starts with exactly its bytes.
Tensors without a byte-identical image range (FlagMega splits ``attn_q`` into
query/gate and re-lays-out the norms) stay private to llama.cpp; the map lists
them with their size.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHARE_MAP_HEADER = "FMSHARE 1"
HEAD_BYTES = 64
COMPARE_CHUNK = 64 << 20
EXPERT_SUFFIXES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")


@dataclass(frozen=True)
class GgufTensor:
    name: str
    ne: tuple[int, ...]
    offset: int
    nbytes: int


@dataclass(frozen=True)
class SharedView:
    name: str
    rdata_offset: int
    nb1: int
    nb2: int
    nb3: int
    gguf_offset: int
    gguf_nbytes: int


# ---------------------------------------------------------------- inputs


def read_gguf_tensors(path: str | Path) -> list[GgufTensor]:
    from gguf import GGUFReader

    reader = GGUFReader(str(path))
    tensors = []
    for t in reader.tensors:
        ne = tuple(int(x) for x in t.shape) + (1,) * (4 - len(t.shape))
        tensors.append(GgufTensor(str(t.name), ne, int(t.data_offset), int(t.n_bytes)))
    return tensors


def read_image_index(artifact: str | Path) -> tuple[Path, dict]:
    assets = Path(artifact) / "assets"
    index_path = assets / "rdata.index.json"
    if not index_path.is_file():
        raise SystemExit(f"{index_path} not found: not an executable FlagMega artifact")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("programs"):
        raise SystemExit("source-layout rdata (program windows) cannot be shared: the image is not the runtime layout")
    if int(index.get("chip_count", 1)) != 1:
        raise SystemExit("multi-chip rdata images are not supported by the shared-weights bridge")
    image = assets / str(index["image"])
    if image.stat().st_size != int(index["nbytes"]):
        raise SystemExit(f"{image} size does not match its index")
    return image, index


def _memmap(path: Path) -> np.ndarray:
    return np.memmap(path, dtype=np.uint8, mode="r")


def _equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    flat_a, flat_b = a.reshape(-1), b.reshape(-1)
    for start in range(0, flat_a.size, COMPARE_CHUNK):
        if not np.array_equal(flat_a[start:start + COMPARE_CHUNK], flat_b[start:start + COMPARE_CHUNK]):
            return False
    return True


# ---------------------------------------------------------------- matching


def _expert_layers(tensors: list[GgufTensor]) -> dict[str, tuple[GgufTensor, GgufTensor, GgufTensor]]:
    by_name = {t.name: t for t in tensors}
    layers = {}
    for t in tensors:
        if not t.name.endswith(EXPERT_SUFFIXES[0]):
            continue
        prefix = t.name[: -len(EXPERT_SUFFIXES[0])]
        parts = tuple(by_name.get(prefix + suffix) for suffix in EXPERT_SUFFIXES)
        if None not in parts:
            layers[prefix] = parts
    return layers


def _match_expert_bank(gate, up, down, image, entries, gguf) -> list[SharedView] | None:
    """Locate the packed bank of one layer and verify all its bytes."""
    H, I, E = gate.ne[0], gate.ne[1], gate.ne[2]
    if up.ne[:3] != gate.ne[:3] or down.ne[:3] != (I, H, E) or gate.nbytes != up.nbytes:
        return None
    gate_row = gate.nbytes // (E * I)
    down_row = down.nbytes // (E * H)
    expert_bytes = 2 * I * gate_row + H * down_row
    bank_bytes = E * expert_bytes

    g = gguf[gate.offset:gate.offset + gate.nbytes].reshape(E, I, gate_row)
    u = gguf[up.offset:up.offset + up.nbytes].reshape(E, I, gate_row)
    d = gguf[down.offset:down.offset + down.nbytes].reshape(E, H * down_row)
    probe = np.concatenate([g[0, 0], u[0, 0]])
    for entry in entries:
        start = int(entry["offset"])
        if int(entry["nbytes"]) < bank_bytes or not np.array_equal(image[start:start + 2 * gate_row], probe):
            continue
        bank = image[start:start + bank_bytes].reshape(E, expert_bytes)
        gate_up = bank[:, : 2 * I * gate_row].reshape(E, I, 2, gate_row)
        ok = all(_equal(gate_up[e, :, 0], g[e]) and _equal(gate_up[e, :, 1], u[e])
                 and _equal(bank[e, 2 * I * gate_row:], d[e]) for e in range(E))
        if not ok:
            continue
        return [
            SharedView(gate.name, start, 2 * gate_row, expert_bytes, expert_bytes * E, gate.offset, gate.nbytes),
            SharedView(up.name, start + gate_row, 2 * gate_row, expert_bytes, expert_bytes * E, up.offset, up.nbytes),
            SharedView(down.name, start + 2 * I * gate_row, down_row, expert_bytes, expert_bytes * E,
                       down.offset, down.nbytes),
        ]
    return None


def _contiguous_view(t: GgufTensor, rdata_offset: int) -> SharedView:
    nb1 = t.nbytes // (t.ne[1] * t.ne[2] * t.ne[3])
    nb2 = nb1 * t.ne[1]
    nb3 = nb2 * t.ne[2]
    return SharedView(t.name, rdata_offset, nb1, nb2, nb3, t.offset, t.nbytes)


def build_share_map(artifact: str | Path, gguf_path: str | Path, *, log=print) -> dict:
    image_path, index = read_image_index(artifact)
    tensors = read_gguf_tensors(gguf_path)
    image = _memmap(image_path)
    gguf = _memmap(Path(gguf_path))
    entries = sorted(index["entries"], key=lambda e: int(e["offset"]))

    shared: list[SharedView] = []
    done: set[str] = set()
    started = time.time()

    for prefix, (gate, up, down) in sorted(_expert_layers(tensors).items()):
        views = _match_expert_bank(gate, up, down, image, entries, gguf)
        if views is None:
            log(f"[share-map] {prefix}*_exps: no byte-identical packed bank in the image, kept private")
            continue
        shared.extend(views)
        done.update(v.name for v in views)
    log(f"[share-map] expert banks: {len(done) // 3} layers verified in {time.time() - started:.1f}s")

    # whole entries that start with exactly a tensor's bytes
    heads: dict[bytes, list[dict]] = {}
    for entry in entries:
        start, size = int(entry["offset"]), int(entry["nbytes"])
        heads.setdefault(bytes(image[start:start + min(HEAD_BYTES, size)]), []).append(entry)

    private = []
    for t in tensors:
        if t.name in done:
            continue
        head = bytes(gguf[t.offset:t.offset + min(HEAD_BYTES, t.nbytes)])
        match = None
        for entry in heads.get(head, ()):
            start = int(entry["offset"])
            if int(entry["nbytes"]) >= t.nbytes and _equal(image[start:start + t.nbytes], gguf[t.offset:t.offset + t.nbytes]):
                match = start
                break
        if match is None:
            private.append((t.name, t.nbytes, "no byte-identical image range"))
        else:
            shared.append(_contiguous_view(t, match))
            done.add(t.name)

    shared_bytes = sum(v.gguf_nbytes for v in shared)
    private_bytes = sum(p[1] for p in private)
    log(f"[share-map] shared {len(shared)} tensors / {shared_bytes / (1 << 30):.2f} GiB, "
        f"private {len(private)} tensors / {private_bytes / (1 << 20):.1f} MiB, "
        f"{time.time() - started:.1f}s")
    return {
        "rdata": (str(image_path.resolve()), image_path.stat().st_size),
        "gguf": (str(Path(gguf_path).resolve()), Path(gguf_path).stat().st_size),
        "shared": shared,
        "private": private,
    }


def write_share_map(result: dict, out: str | Path) -> None:
    lines = [SHARE_MAP_HEADER,
             f"rdata {result['rdata'][0]} {result['rdata'][1]}",
             f"gguf {result['gguf'][0]} {result['gguf'][1]}"]
    for v in result["shared"]:
        lines.append(f"tensor {v.name} {v.rdata_offset} {v.nb1} {v.nb2} {v.nb3} {v.gguf_offset} {v.gguf_nbytes}")
    for name, nbytes, reason in result["private"]:
        lines.append(f"private {name} {nbytes} {reason.replace(' ', '_')}")
    tmp = Path(str(out) + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, out)


# ---------------------------------------------------------------- tmpfs staging


def meminfo() -> dict[str, int]:
    """/proc/meminfo in kB (empty off Linux)."""
    values = {}
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, rest = line.split(":", 1)
                values[key] = int(rest.split()[0])
    except OSError:
        pass
    return values


def mount_of(path: str | Path) -> tuple[str, str, str]:
    """(mount point, fs type, options) of the mount holding ``path``."""
    target = os.path.realpath(path)
    best = ("", "", "")
    with open("/proc/mounts") as handle:
        for line in handle:
            _dev, point, fstype, opts = line.split()[:4]
            point = point.replace("\\040", " ")
            if (target == point or target.startswith(point.rstrip("/") + "/")) and len(point) > len(best[0]):
                best = (point, fstype, opts)
    return best


def check_huge_tmpfs(path: str | Path) -> str:
    point, fstype, opts = mount_of(path)
    if fstype != "tmpfs":
        raise SystemExit(f"{path} is on {fstype or 'an unknown fs'} ({point}), not tmpfs: the two processes "
                         "would not share one copy with huge pages")
    huge = next((o.split("=", 1)[1] for o in opts.split(",") if o.startswith("huge=")), "never")
    if huge not in ("always", "within_size", "advise"):
        raise SystemExit(f"tmpfs {point} is mounted with huge={huge}; remount with huge=within_size "
                         "(root): mount -o remount,huge=within_size " + point)
    return huge


def stage_artifact(artifact: str | Path, tmpfs_dir: str | Path, *, log=print) -> Path:
    src = Path(artifact).resolve()
    read_image_index(src)
    dst_root = Path(tmpfs_dir)
    huge = check_huge_tmpfs(dst_root)
    dst = dst_root / src.name
    if dst.exists():
        raise SystemExit(f"{dst} exists; remove it first to restage")
    need = sum(f.stat().st_size for f in src.rglob("*") if f.is_file())
    free = shutil.disk_usage(dst_root).free
    if need > free:
        raise SystemExit(f"{dst_root} has {free / (1 << 30):.1f} GiB free, the artifact needs {need / (1 << 30):.1f} GiB")
    before = meminfo()
    started = time.time()
    shutil.copytree(src, dst, symlinks=False, copy_function=_copy_presized)
    after = meminfo()
    shmem_huge = (after.get("ShmemHugePages", 0) - before.get("ShmemHugePages", 0)) / (1 << 20)
    log(f"[stage] {src} -> {dst} ({need / (1 << 30):.2f} GiB, huge={huge}) in {time.time() - started:.1f}s; "
        f"ShmemHugePages +{shmem_huge:.2f} GiB")
    image_gib = read_image_index(dst)[0].stat().st_size / (1 << 30)
    if before and shmem_huge < 0.95 * image_gib:
        shutil.rmtree(dst)
        raise SystemExit(
            f"only {shmem_huge:.2f} of {image_gib:.2f} GiB landed on huge pages, staged copy removed. The kernel "
            "gives tmpfs huge pages only from free 2 MiB blocks unless THP defrag allows compaction; as root, "
            "before staging: echo always > /sys/kernel/mm/transparent_hugepage/defrag (restore madvise after), "
            "or: sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory")
    return dst


def _copy_presized(src, dst):
    """Copy with the destination sized up front.

    tmpfs huge=within_size only uses a huge page when the file already
    covers the whole 2 MiB range; an appending copy never satisfies that.
    The source pages are dropped as they are read so the page cache does
    not compete with the huge-page allocations.
    """
    size = os.path.getsize(src)
    chunk = 64 << 20
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.truncate(size)
        offset = 0
        while offset < size:
            data = fin.read(min(chunk, size - offset))
            if not data:
                raise SystemExit(f"{src} ended at {offset} of {size} bytes")
            fout.write(data)
            if hasattr(os, "posix_fadvise"):
                os.posix_fadvise(fin.fileno(), offset, len(data), os.POSIX_FADV_DONTNEED)
            offset += len(data)
    shutil.copystat(src, dst)
    return dst


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="shared_weights", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage", help="copy an artifact onto a huge-page tmpfs")
    p.add_argument("artifact")
    p.add_argument("tmpfs_dir")
    p = sub.add_parser("map", help="build the share map for the ggml-flagos cpu-aarch64 provider")
    p.add_argument("artifact")
    p.add_argument("gguf")
    p.add_argument("out")
    p.add_argument("--allow-disk", action="store_true",
                   help="allow an artifact that is not on a huge-page tmpfs (functional tests only)")
    args = parser.parse_args(argv)
    if args.cmd == "stage":
        stage_artifact(args.artifact, args.tmpfs_dir)
        return 0
    if not args.allow_disk:
        check_huge_tmpfs(args.artifact)
    result = build_share_map(args.artifact, args.gguf)
    write_share_map(result, args.out)
    report = Path(str(args.out) + ".json")
    report.write_text(json.dumps({
        "rdata": result["rdata"], "gguf": result["gguf"],
        "shared_tensors": len(result["shared"]),
        "shared_bytes": sum(v.gguf_nbytes for v in result["shared"]),
        "private": [{"name": n, "nbytes": b, "reason": r} for n, b, r in result["private"]],
    }, indent=1))
    print(f"wrote {args.out} and {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
