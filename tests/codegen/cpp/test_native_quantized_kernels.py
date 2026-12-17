# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute native packed C++ kernels on CPU, preserving their descriptor ABI."""
import ctypes
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import flagmega.codegen.cpp as cpp_codegen
from flagmega.codegen.cpp.templates import CppTemplateRegistry

FTT_INCLUDE = Path(cpp_codegen.__file__).parent / 'ftt/include'
LUT = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
pytestmark = pytest.mark.skipif(shutil.which('c++') is None, reason='A host C++ compiler is required')


def bf16(value):
    value = np.asarray(value, np.float32)
    bits = value.view(np.uint32)
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def f32(value):
    return (np.asarray(value, np.uint16).astype(np.uint32) << 16).view(np.float32)


def packed_rows(encoding, rows=4, blocks=2):
    """Independent packing oracle with distinct rows, scales and both nibbles."""
    rng = np.random.default_rng(613)
    size = {'IQ4_XS': 136, 'Q4_K': 144, 'Q4_0': 18, 'Q4_1': 20, 'Q6_K': 210}[encoding]
    elements = {'IQ4_XS': 256, 'Q4_K': 256, 'Q4_0': 32, 'Q4_1': 32, 'Q6_K': 256}[encoding]
    blocks = blocks * 512 // (elements * 2)
    packed = np.zeros((rows, blocks, size), np.uint8)
    decoded = np.empty((rows, blocks, elements), np.float32)
    for row in range(rows):
        for block in range(blocks):
            data = packed[row, block]
            d = np.float16((row + block + 1) / 1024)
            data[:2] = np.frombuffer(d.tobytes(), np.uint8)
            if encoding in ('Q4_0', 'Q4_1'):
                codes = rng.integers(0, 16, (32, ), dtype=np.uint8)
                payload = codes[:16] | (codes[16:] << 4)
                if encoding == 'Q4_0':
                    data[2:] = payload
                    decoded[row, block] = np.float32(d) * (codes.astype(np.float32) - 8)
                else:
                    minimum = np.float16(-0.5 * (row + 1))
                    data[2:4] = np.frombuffer(minimum.tobytes(), np.uint8)
                    data[4:] = payload
                    decoded[row, block] = np.float32(d) * codes + np.float32(minimum)
                continue
            if encoding == 'Q6_K':
                data[:2] = 0
                codes = rng.integers(0, 64, (16, 16), dtype=np.uint8)
                scales = rng.integers(-128, 128, 16, dtype=np.int8)
                for g in range(16):
                    half, rest = g // 8, (g % 8) * 16
                    sub, part = rest // 32, (rest % 32) // 16
                    start = half*64 + (sub%2)*32 + part*16
                    data[start:start+16] |= (codes[g] & 15) << (4*(sub//2))
                    data[128+half*32+part*16:128+half*32+(part+1)*16] |= (codes[g] >> 4) << (2*sub)
                data[192:208] = scales.view(np.uint8)
                data[208:210] = np.frombuffer(d.tobytes(), np.uint8)
                decoded[row, block] = (np.float32(d)*scales.astype(np.float32)[:, None]
                                       * (codes.astype(np.float32)-32)).reshape(-1)
                continue
            codes = rng.integers(0, 16, (8, 32), dtype=np.uint8)
            if encoding == 'IQ4_XS':
                scales = np.array([-32, -17, -1, 0, 1, 15, 30, 31], np.int32)
                scales = np.roll(scales, row + block)
                unsigned = scales + 32
                high = sum(int(unsigned[g] >> 4) << (2*g) for g in range(8))
                data[2:4] = np.frombuffer(np.uint16(high).tobytes(), np.uint8)
                for g in range(8):
                    data[4 + g//2] |= np.uint8((unsigned[g] & 15) << (4*(g%2)))
                    data[8 + g*16:8 + (g+1)*16] = codes[g, :16] | (codes[g, 16:] << 4)
                decoded[row, block] = (np.float32(d) * scales[:, None] * LUT[codes]).reshape(-1)
            else:
                dmin = np.float16((row + 1) / 2048)
                data[2:4] = np.frombuffer(dmin.tobytes(), np.uint8)
                scales = rng.integers(0, 64, 8, dtype=np.uint8)
                mins = rng.integers(0, 64, 8, dtype=np.uint8)
                for g in range(4):
                    data[4+g] = scales[g] | ((scales[g+4] >> 4) << 6)
                    data[8+g] = mins[g] | ((mins[g+4] >> 4) << 6)
                    data[12+g] = (scales[g+4] & 15) | ((mins[g+4] & 15) << 4)
                for g in range(4):
                    data[16 + g*32:16 + (g+1)*32] = codes[2*g] | (codes[2*g+1] << 4)
                decoded[row, block] = (np.float32(d) * scales[:, None] * codes - np.float32(dmin) * mins[:, None]).reshape(-1)
    return packed.reshape(rows, -1), decoded.reshape(rows, -1)


def render(call, types, mesh=(2,)):
    # These hand-built host fixtures place disjoint feature shards explicitly;
    # normal descriptors instead derive the predicate from their physical ABI.
    if call['family'] == 'embedding' and 'outputs' not in call:
        call = dict(call, writer_active='True')
    return CppTemplateRegistry().render(f"kernels/{call['family']}/{call['variant']}.cpp.jinja", {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': list(mesh), 'distributed_entry': True, 'block_threads': 4,
        'grid_barrier_axis_groups': [], 'grid_total_blocks': int(np.prod(mesh)),
    })


def library(tmp_path, body, types, mesh=(2,), phases=('kernel',), extra='', flags=(), arch='FTT_ARCH_ILUVATAR'):
    tmp_path.mkdir(exist_ok=True)
    body = re.sub(r'ftt::arch::mesh_shard_id<(\d+)>\([^)]*\)', r'test_shard[\1]', body)
    body = body.replace('ftt::arch::thread_id()', 'test_thread')
    parameters = ', '.join(f'{typ} *{name}' for name, typ in types.items())
    phase_calls = '\n'.join(f'''for (int shard = 0; shard < {int(np.prod(mesh))}; ++shard) {{
        {' '.join(f'test_shard[{i}] = (shard / {int(np.prod(mesh[i+1:]))}) % {m};' for i,m in enumerate(mesh))}
        for (test_thread = 0; test_thread < 4; ++test_thread) {phase}({', '.join(types)});
    }}''' for phase in phases)
    source = f'''#include <cmath>
#include <cstdint>
#include <utility>
struct float4 {{ float x,y,z,w; }};
#include <ftt/ftt.h>
static ftt::dim_t test_shard[{len(mesh)}];
static ftt::dim_t test_thread;
static unsigned int _ftt_grid_barrier_counters[2];
{body}
extern "C" void run({parameters}) {{ {phase_calls} }}
{extra}
'''
    cpp = tmp_path / 'native.cpp'
    cpp.write_text(source)
    so = tmp_path / 'native.so'
    subprocess.run([os.environ.get('FLAGMEGA_CPU_CXX', 'c++'), '-std=c++17', '-O1', '-shared', '-fPIC', f'-D{arch}', f'-I{FTT_INCLUDE}', *flags, str(cpp), '-o', str(so)], check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(so))


def worker_library(tmp_path, template, call, types, defines=(), arch='FTT_ARCH_ILUVATAR', threads=4):
    """Render a cpu_worker kernel and call it from one OpenMP team (four threads by default)."""
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': threads, 'distributed_entry': False,
    })
    parameters = ', '.join(f'{typ} *{name}' for name, typ in types.items())
    extra = f'''#include <omp.h>
extern "C" void run_team({parameters}) {{
#pragma omp parallel num_threads({threads})
    {{ kernel({', '.join(types)}); }}
}}'''
    return library(tmp_path, '#include <omp.h>\n' + body, types, mesh=(1,), phases=(), extra=extra,
                   flags=(*omp_flags(), *defines), arch=arch)


def omp_flags():
    if platform.system() != 'Darwin':
        return ('-fopenmp',)
    libomp = Path('/opt/homebrew/opt/libomp')
    if not libomp.is_dir():
        pytest.skip('libomp is required for the OpenMP team test')
    return ('-Xpreprocessor', '-fopenmp', f'-I{libomp / "include"}', f'-L{libomp / "lib"}', '-lomp')


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
def test_cpu_worker_projection_team_covers_every_row_once(tmp_path, encoding):
    packed, decoded = packed_rows(encoding, rows=41)
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=41, active_n='41', n_mask='local_n_offsets < 41', k=512,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {packed.shape[1]}',
                destination_offset='local_n_offsets')
    lib = worker_library(tmp_path, 'kernels/block_fp8/platforms/cpu_worker/simt.cpp.jinja', call, types)
    actual = np.full(41, np.nan, np.float32)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, actual)))
    np.testing.assert_allclose(actual, decoded @ f32(source), rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
def test_cpu_worker_glu_team_matches_scalar_reference(tmp_path, encoding):
    packed, decoded = packed_rows(encoding, rows=25)
    up = packed[::-1].copy(); up_decoded = decoded[::-1].copy()
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'up': 'unsigned char',
             'result': 'ftt::bfloat16_t'}
    call = dict(family='matmul_glu', variant='simt', value='value', gate_weight='weight', up_weight='up',
                result='result', local_n_capacity=25, active_n='25', n_mask='local_n_offsets < 25', k=512,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {packed.shape[1]}',
                up_weight_row_offset=f'local_n_offsets * {packed.shape[1]}', destination_offset='local_n_offsets')
    lib = worker_library(tmp_path, 'kernels/matmul_glu/platforms/cpu_worker/simt.cpp.jinja', call, types)
    actual = np.full(25, 0x7fc0, np.uint16)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, up, actual)))
    gate = decoded @ f32(source)
    np.testing.assert_array_equal(actual, bf16(gate / (1 + np.exp(-gate)) * (up_decoded @ f32(source))))


def int8_oracle(decoded, source, k):
    """q8_0: each 32-element block is round(x * 127 / max|x|) with one fp32 scale."""
    x = f32(source[:k])
    scale = np.zeros(k // 32, np.float64)
    for block in range(k // 32):
        part = x[32 * block:32 * block + 32]
        largest = part[np.argmax(np.abs(part))]
        inverse = np.float32(127) / largest if largest != 0 else np.float32(0)
        scale[block] = largest / np.float32(127)
        x[32 * block:32 * block + 32] = np.rint(part * inverse)
    weight = decoded[:, :k].astype(np.float64)
    return sum(scale[block] * (weight[:, 32 * block:32 * block + 32] @ x[32 * block:32 * block + 32].astype(np.float64))
               for block in range(k // 32))


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.skipif(platform.machine() != 'aarch64', reason='NEON int8 build')
@pytest.mark.parametrize('encoding', ['Q4_0', 'Q4_1', 'Q6_K'])
@pytest.mark.parametrize('k', [512, 500])
def test_int8_activation_build_matches_q8_block_scheme(tmp_path, encoding, k):
    packed, decoded = packed_rows(encoding, rows=41)
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=41, active_n='41', n_mask='local_n_offsets < 41', k=k,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {packed.shape[1]}',
                destination_offset='local_n_offsets')
    lib = worker_library(tmp_path, 'kernels/block_fp8/platforms/cpu_worker/simt.cpp.jinja', call, types,
                         defines=('-DFTT_CPU_INT8_ACTIVATIONS',))
    actual = np.full(41, np.nan, np.float32)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, actual)))
    # A k that is not a multiple of 32 keeps the fp32 path.
    expected = int8_oracle(decoded, source, k) if k % 32 == 0 else decoded[:, :k] @ f32(source[:k])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
def test_cpu_worker_embedding_team_decodes_native_and_dense_rows(tmp_path):
    packed, decoded = packed_rows('Q6_K', rows=6)
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=3, row_active='embedding_row < 3', indices_offset='embedding_row',
                writer_active='True', vocab_size=6, padding_idx=0, local_capacity=512, active='512',
                weight_encoding='Q6_K',
                native_weight_row_offset=f'token_id * {packed.shape[1]}', global_feature='local_offsets',
                weight_offset='0', result_offset='embedding_row * 512 + local_offsets')
    lib = worker_library(tmp_path, 'kernels/embedding/platforms/cpu_worker/decode.cpp.jinja', call, types)
    ids = np.array([5, 0, 2], np.int32)
    actual = np.full((3, 512), 0x7fc0, np.uint16)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (ids, packed, actual)))
    expected = bf16(decoded[ids]); expected[1] = 0
    np.testing.assert_array_equal(actual, expected)
    dense = bf16(np.arange(42, dtype=np.float32).reshape(6, 7) / 16).view(np.uint16).reshape(-1)
    types['weight'] = 'ftt::bfloat16_t'
    call.update(weight_encoding=None, weight_offset='shard_index * 21 + token_id * 7 + local_offsets',
                local_capacity=7, active='7', result_offset='embedding_row * 7 + local_offsets')
    lib = worker_library(tmp_path / 'dense', 'kernels/embedding/platforms/cpu_worker/decode.cpp.jinja', call, types)
    actual = np.full((3, 7), 0x7fc0, np.uint16)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (ids, dense, actual)))
    expected = f32(dense).reshape(6, 7)[ids].copy(); expected[1] = 0
    np.testing.assert_array_equal(actual, bf16(expected))


def test_cpu_worker_embedding_prefetches_future_rows(tmp_path):
    """The native embedding gather must software-prefetch a future row so the
    random PLE table lookup pipelines TLB/fault latency (qwen4 ple_embedding)."""
    template = 'kernels/embedding/platforms/cpu_worker/decode.cpp.jinja'
    packed, decoded = packed_rows('Q6_K', rows=6)
    row_bytes = packed.shape[1]
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=6, row_active='embedding_row < 6', indices_offset='embedding_row',
                writer_active='True', vocab_size=6, padding_idx=0, local_capacity=512, active='512',
                weight_encoding='Q6_K',
                native_weight_row_offset=f'token_id * {row_bytes}', global_feature='local_offsets',
                weight_offset='0', result_offset='embedding_row * 512 + local_offsets',
                prefetch_distance=2, prefetch_indices_offset='(embedding_row + 2)',
                prefetch_row_active='pf_row < 6', prefetch_row_offset=f'pf_token_id * {row_bytes}')
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert '__builtin_prefetch' in body
    ids = np.array([5, 0, 2, 3, 1, 4], np.int32)
    actual = np.full((6, 512), 0x7fc0, np.uint16)
    lib = worker_library(tmp_path, template, call, types, arch='FTT_ARCH_CPU',
                         defines=('-std=c++20', '-march=armv8-a', '-ffp-contract=off', '-DFTT_CPU_NO_SVE_DOT'))
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (ids, packed, actual)))
    expected = bf16(decoded[ids]); expected[1] = 0
    np.testing.assert_array_equal(actual, expected)


def run(lib, *arrays):
    lib.run(*(a.ctypes.data_as(ctypes.c_void_p) for a in arrays))


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
def test_native_embedding_decodes_all_groups_and_batched_ids(tmp_path, encoding):
    packed, decoded = packed_rows(encoding)
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=3, row_active='embedding_row < 3', indices_offset='embedding_row',
                vocab_size=4, padding_idx=0, local_capacity=256, active='256',
                weight_encoding=encoding, weight_hidden=512, weight_block_bytes=packed.shape[1]//2,
                weight_row_bytes=packed.shape[1], global_feature='shard_index * 256 + local_offsets',
                weight_offset='token_id * 512 + shard_index * 256 + local_offsets',
                result_offset='embedding_row * 512 + shard_index * 256 + local_offsets')
    lib = library(tmp_path, render(call, types), types)
    ids = np.array([3, 0, 1], np.int32)
    actual = np.full((3, 512), 0x7fc0, np.uint16)
    run(lib, ids, packed, actual)
    expected = bf16(decoded[ids]); expected[1] = 0
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
@pytest.mark.parametrize('glu', [False, True])
def test_native_projections_use_global_rows_and_output_dtype(tmp_path, encoding, glu):
    packed, decoded = packed_rows(encoding, rows=6)
    up = packed[::-1].copy(); up_decoded = decoded[::-1].copy()
    source = bf16(np.random.default_rng(72).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=4, active_n='3', n_mask='local_n_offsets < 3', k=512,
                weight_encoding=encoding, weight_row_offset=f'(shard_index * 3 + local_n_offsets) * {packed.shape[1]}',
                destination_offset='shard_index * 3 + local_n_offsets')
    if glu:
        call.update(family='matmul_glu', gate_weight='weight', up_weight='up',
                    up_weight_row_offset=call['weight_row_offset'], gate_clamp_max='None', up_clamp='None')
        types['up'] = 'unsigned char'
    types['result'] = 'ftt::bfloat16_t' if glu else 'float'
    lib = library(tmp_path, render(call, types), types)
    actual = np.full(6, 0x7fc0, np.uint16) if glu else np.full(6, np.nan, np.float32)
    run(lib, source, packed, *((up,) if glu else ()), actual)
    expected = decoded @ f32(source)
    if glu:
        expected = expected / (1 + np.exp(-expected)) * (up_decoded @ f32(source))
        np.testing.assert_array_equal(actual, bf16(expected))
    else:
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


def test_quantized_half_decode_preserves_subnormals_and_special_values(tmp_path):
    body = '#include <ftt/quantized_ops.h>'
    types = {}
    extra = '''extern "C" void decode_half(const unsigned char *source, float *output) {
        for (int i=0;i<65536;++i) output[i] = ftt::quantized::load_f16(source + 2*i);
    }'''
    lib = library(tmp_path, body, types, mesh=(1,), phases=(), extra=extra)
    source = np.arange(65536, dtype=np.uint16)
    actual = np.zeros(65536, np.float32)
    lib.decode_half(source.ctypes.data_as(ctypes.c_void_p), actual.ctypes.data_as(ctypes.c_void_p))
    expected = source.view(np.float16).astype(np.float32)
    np.testing.assert_array_equal(actual, expected)


def test_ordinary_embedding_preserves_batched_row_and_local_table_addresses(tmp_path):
    types = {'indices':'int', 'weight':'ftt::bfloat16_t', 'result':'ftt::bfloat16_t'}
    call = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                rows=3, row_active='embedding_row < 3', indices_offset='embedding_row',
                vocab_size=4, padding_idx=0, local_capacity=8, active='7', weight_encoding=None,
                weight_offset='shard_index * 28 + token_id * 7 + local_offsets',
                result_offset='embedding_row * 14 + shard_index * 7 + local_offsets')
    lib = library(tmp_path, render(call,types), types)
    ids = np.array([3,0,1],np.int32)
    canonical = bf16(np.arange(56,dtype=np.float32).reshape(4,14)/16)
    weight = np.stack([canonical[:,:7],canonical[:,7:]])
    result = np.full((3,14),0x7fc0,np.uint16)
    run(lib,ids,weight,result)
    expected = canonical[ids].copy(); expected[1] = 0
    np.testing.assert_array_equal(result,expected)


@pytest.mark.parametrize('encoding',['IQ4_XS','Q4_K','Q4_0','Q4_1','Q6_K'])
def test_native_linear_rounds_at_bf16_destination_only(tmp_path,encoding):
    packed, decoded = packed_rows(encoding,rows=6)
    source = bf16(np.random.default_rng(915).normal(0,0.04,512))
    types = {'value':'ftt::bfloat16_t','weight':'unsigned char','result':'ftt::bfloat16_t'}
    call = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=3, active_n='3', n_mask='local_n_offsets < 3', k=512,
                weight_encoding=encoding, weight_row_offset=f'(shard_index*3+local_n_offsets)*{packed.shape[1]}',
                destination_offset='shard_index*3+local_n_offsets')
    lib = library(tmp_path,render(call,types),types)
    result = np.zeros(6,np.uint16)
    run(lib,source,packed,result)
    np.testing.assert_array_equal(result,bf16(decoded @ f32(source)))


@pytest.mark.parametrize('encoding', ['IQ4_XS', 'Q4_K', 'Q4_0', 'Q4_1', 'Q6_K'])
def test_native_decoders_match_gguf_reference_layout(tmp_path, encoding):
    """gguf-py mirrors llama.cpp: an independent oracle for the on-disk nibble layout."""
    gguf = pytest.importorskip("gguf")
    torch = pytest.importorskip("torch")
    from flagmega.ir.ops.math._quantized import decode_native_rows
    qtype = gguf.GGMLQuantizationType[encoding]
    elements, size = gguf.quants.GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(int(qtype))
    if encoding in ('Q4_0', 'Q4_1'):
        packed = gguf.quants.quantize(rng.normal(0, 0.05, (6, 512)).astype(np.float32), qtype)
    else:
        packed = rng.integers(0, 256, (6, 512 // elements * size), dtype=np.uint8)
        for block in packed.reshape(-1, size):
            block[:2] = np.array([1 / 2048], np.float16).view(np.uint8)
            if encoding == 'Q6_K':
                block[208:210] = block[:2]
            if encoding == 'Q4_K':
                block[2:4] = np.array([1 / 4096], np.float16).view(np.uint8)
    expected = gguf.quants.dequantize(packed.reshape(-1, size), qtype).reshape(6, 512)
    assert np.isfinite(expected).all()
    np.testing.assert_allclose(decode_native_rows(torch.from_numpy(packed), encoding).numpy(), expected, rtol=1e-6, atol=0)
    embedding = dict(family='embedding', variant='decode', indices='indices', weight='weight', result='result',
                     rows=3, row_active='embedding_row < 3', indices_offset='embedding_row', vocab_size=6, padding_idx=0,
                     local_capacity=256, active='256', weight_encoding=encoding, weight_hidden=512,
                     weight_block_bytes=size * 256 // elements, weight_row_bytes=packed.shape[1],
                     global_feature='shard_index * 256 + local_offsets',
                     weight_offset='token_id * 512 + shard_index * 256 + local_offsets',
                     result_offset='embedding_row * 512 + shard_index * 256 + local_offsets')
    types = {'indices': 'int', 'weight': 'unsigned char', 'result': 'ftt::bfloat16_t'}
    ids = np.array([5, 2, 3], np.int32)
    actual = np.full((3, 512), 0x7fc0, np.uint16)
    # Separate directories: dlopen reuses an already-loaded image with the same path.
    run(library(tmp_path / 'embedding', render(embedding, types), types), ids, packed, actual)
    np.testing.assert_array_equal(actual, bf16(expected[ids]))
    projection = dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                      local_n_capacity=3, active_n='3', n_mask='local_n_offsets < 3', k=512,
                      weight_encoding=encoding, weight_row_offset=f'(shard_index*3+local_n_offsets)*{packed.shape[1]}',
                      destination_offset='shard_index*3+local_n_offsets')
    source = bf16(np.random.default_rng(915).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    logits = np.full(6, np.nan, np.float32)
    run(library(tmp_path / 'projection', render(projection, types), types), source, packed, logits)
    np.testing.assert_allclose(logits, expected @ f32(source), rtol=2e-5, atol=2e-6)


def silu(values):
    return values / (1.0 + np.exp(-values))


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding', ['Q4_0', 'Q4_1'])
def test_cpu_worker_moe_gemv_team_matches_scalar_reference(tmp_path, encoding):
    """The fused MoE decode kernel: static router/gate-up partitions and the
    slot-parallel down projection must reproduce the scalar reference."""
    row_size = {'Q4_0': 18, 'Q4_1': 20}[encoding]
    experts, top_k, hidden, intermediate = 8, 3, 256, 256
    gate_packed, gate = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    up_packed, up = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    down_packed, down = packed_rows(encoding, rows=experts * hidden, blocks=intermediate // 256)
    rng = np.random.default_rng(94)
    source = bf16(rng.normal(0, 0.04, hidden))
    router = rng.normal(0, 0.3, (experts, hidden)).astype(np.float32)
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
             'up_weight': 'unsigned char', 'down_weight': 'unsigned char', 'result': 'float'}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
                experts=experts, top_k=top_k, hidden=hidden, intermediate=intermediate,
                gate_row_bytes=hidden // 32 * row_size, down_row_bytes=intermediate // 32 * row_size,
                router_groups=experts // 4, gateup_groups=top_k * intermediate // 4,
                hidden_groups=hidden // 4,
                weight_encoding=encoding, down_weight_encoding=encoding, destination_offset='0')
    lib = worker_library(tmp_path, 'kernels/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja',
                         call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    result = np.full(hidden, np.nan, np.float32)
    args = (source, router.reshape(-1), gate_packed.reshape(-1), up_packed.reshape(-1),
            down_packed.reshape(-1), result)
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
    source_f = f32(source)
    logits = router @ source_f
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    # The kernel scans experts ascending and only a strictly larger score
    # displaces an entry, so ties keep the lowest index: a stable sort on the
    # negated probabilities reproduces exactly that.
    order = np.argsort(-probabilities, kind='stable')[:top_k]
    scores = probabilities[order] / probabilities[order].sum()
    expected = np.zeros(hidden, np.float32)
    for slot, expert in enumerate(order):
        gate_values = gate[expert * intermediate:(expert + 1) * intermediate] @ source_f
        up_values = up[expert * intermediate:(expert + 1) * intermediate] @ source_f
        activated = silu(gate_values) * up_values
        expected += scores[slot] * (down[expert * hidden:(expert + 1) * hidden] @ activated)
    # Kernel and numpy share exact fp32 products but sum them in different
    # orders; against an fp64 reference both sit ~1e-3 from the truth on this
    # seed (silu plus the weighted fold amplify cancellation), so the
    # tolerance covers that noise rather than assuming near-exactness.
    np.testing.assert_allclose(result, expected, rtol=3e-4, atol=3e-6)


def round_bf16(values):
    return f32(bf16(values))


def pack_expert_bank(gate_packed, up_packed, down_packed, experts):
    """Numpy twin of the importer's packed bank: per expert, I (gate_i | up_i)
    row pairs then H down rows."""
    gate = gate_packed.reshape(experts, -1, gate_packed.shape[-1])
    up = up_packed.reshape(experts, -1, up_packed.shape[-1])
    pairs = np.stack((gate, up), axis=2).reshape(experts, -1)
    return np.concatenate((pairs, down_packed.reshape(experts, -1)), axis=1)


def run_moe_shared_kernel(tmp_path, encoding, shared_encoding, shared_down_encoding, top_k, packed, threads=4,
                          env=None):
    """Run the shared-expert MoE kernel once; return (result, numpy oracle).

    `env` pins FTT_MOE_SCHEDULE / FTT_MOE_CHUNK_C / FTT_MOE_CHUNK_D: the
    kernel reads them once per library, at its first call (here, the only
    one).  Default schedule is dynamic; `slot` takes slot-local C->D when
    top_k % threads == 0 and costream otherwise; `packed` reads the
    per-expert bank."""
    row_size = {'Q4_0': 18, 'Q4_1': 20, 'Q6_K': 210}
    experts, hidden, intermediate, shared_intermediate = 8, 256, 256, 256
    gate_packed, gate = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    up_packed, up = packed_rows(encoding, rows=experts * intermediate, blocks=hidden // 256)
    down_packed, down = packed_rows(encoding, rows=experts * hidden, blocks=intermediate // 256)
    shared_gate_packed, shared_gate = packed_rows(shared_encoding, rows=shared_intermediate, blocks=hidden // 256)
    shared_up_packed, shared_up = packed_rows(shared_encoding, rows=shared_intermediate, blocks=hidden // 256)
    shared_down_packed, shared_down = packed_rows(shared_down_encoding, rows=hidden,
                                                  blocks=shared_intermediate // 256)
    rng = np.random.default_rng(95)
    source = bf16(rng.normal(0, 0.04, hidden))
    router = rng.normal(0, 0.3, (experts, hidden)).astype(np.float32)
    gate_row = bf16(rng.normal(0, 0.5, hidden))
    gate_row_bytes = hidden // 32 * row_size[encoding]
    down_row_bytes = intermediate // 32 * row_size[encoding]
    if packed:
        bank = pack_expert_bank(gate_packed, up_packed, down_packed, experts)
        expert_types = {'expert_bank': 'unsigned char'}
        expert_call = dict(packed=True, expert_bank='expert_bank', expert_bytes=bank.shape[1],
                           down_offset=intermediate * 2 * gate_row_bytes)
        expert_args = (bank.reshape(-1), )
    else:
        expert_types = {'gate_weight': 'unsigned char', 'up_weight': 'unsigned char', 'down_weight': 'unsigned char'}
        expert_call = dict(gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight')
        expert_args = (gate_packed.reshape(-1), up_packed.reshape(-1), down_packed.reshape(-1))
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', **expert_types,
             'shared_gate_weight': 'unsigned char', 'shared_up_weight': 'unsigned char',
             'shared_down_weight': 'unsigned char', 'shared_gate_row': 'ftt::bfloat16_t', 'result': 'float'}
    elements = {'Q4_0': 32, 'Q4_1': 32, 'Q6_K': 256}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                **expert_call, result='result',
                experts=experts, top_k=top_k, hidden=hidden, intermediate=intermediate,
                gate_row_bytes=gate_row_bytes, down_row_bytes=down_row_bytes,
                router_groups=experts // 4, gateup_groups=top_k * intermediate // 4,
                hidden_groups=hidden // 4,
                weight_encoding=encoding, down_weight_encoding=encoding, destination_offset='0',
                shared=True, shared_gate_weight='shared_gate_weight', shared_up_weight='shared_up_weight',
                shared_down_weight='shared_down_weight', shared_gate_row='shared_gate_row',
                shared_intermediate=shared_intermediate,
                shared_gate_row_bytes=hidden // elements[shared_encoding] * row_size[shared_encoding],
                shared_down_row_bytes=(shared_intermediate // elements[shared_down_encoding]
                                       * row_size[shared_down_encoding]),
                shared_gateup_groups=shared_intermediate // 4,
                shared_weight_encoding=shared_encoding, shared_down_weight_encoding=shared_down_encoding)
    lib = worker_library(tmp_path, 'kernels/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja',
                         call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',), threads=threads)
    result = np.full(hidden, np.nan, np.float32)
    args = (source, router.reshape(-1), *expert_args, shared_gate_packed.reshape(-1), shared_up_packed.reshape(-1),
            shared_down_packed.reshape(-1), gate_row, result)
    keys = ('FTT_MOE_SCHEDULE', 'FTT_MOE_CHUNK_C', 'FTT_MOE_CHUNK_D', 'FTT_CPU_BALANCE_TAIL')
    saved = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(env or {})
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    source_f = f32(source)
    logits = router @ source_f
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    order = np.argsort(-probabilities, kind='stable')[:top_k]
    scores = probabilities[order] / probabilities[order].sum()
    routed = np.zeros(hidden, np.float32)
    for slot, expert in enumerate(order):
        gate_values = gate[expert * intermediate:(expert + 1) * intermediate] @ source_f
        up_values = up[expert * intermediate:(expert + 1) * intermediate] @ source_f
        routed += scores[slot] * (down[expert * hidden:(expert + 1) * hidden] @ (silu(gate_values) * up_values))
    glu = round_bf16(silu(shared_gate @ source_f) * (shared_up @ source_f))
    scale = round_bf16(1.0 / (1.0 + np.exp(-round_bf16(source_f @ f32(gate_row)))))
    shared = round_bf16(shared_down @ round_bf16(glu * scale))
    expected = round_bf16(routed) + shared
    assert np.abs(shared).max() > 0.1 * np.abs(round_bf16(routed)).max()
    return result, expected


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('schedule', ['dynamic', 'slot'])
@pytest.mark.parametrize('packed', [False, True])
@pytest.mark.parametrize('top_k', [3, 4, 8])
@pytest.mark.parametrize('encoding,shared_encoding,shared_down_encoding',
                         [('Q4_0', 'Q6_K', 'Q6_K'), ('Q4_1', 'Q4_0', 'Q4_1')])
def test_cpu_worker_moe_gemv_team_fuses_shared_expert(tmp_path, encoding, shared_encoding, shared_down_encoding,
                                                      top_k, packed, schedule):
    """The shared expert riding phases A/C/D must reproduce the unfused graph:
    bf16(silu(G x) * (U x)) times bf16(sigmoid(bf16(x . s))), rounded, then the
    BF16 down projection added to the BF16 routed result.  With 4 workers and
    `slot`, top_k 3 takes the co-streamed form and top_k 4/8 the slot-local one."""
    result, expected = run_moe_shared_kernel(tmp_path, encoding, shared_encoding, shared_down_encoding,
                                             top_k, packed, env={'FTT_MOE_SCHEDULE': schedule})
    # Each BF16 boundary can flip one ulp (2^-8 relative) where the kernel's
    # fp32 summation order differs from numpy's, hence a BF16-scale tolerance.
    np.testing.assert_allclose(result, expected, rtol=1.6e-2, atol=1e-4 * np.abs(expected).max())


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('encoding,shared_encoding,shared_down_encoding',
                         [('Q4_0', 'Q6_K', 'Q6_K'), ('Q4_1', 'Q4_0', 'Q4_1')])
def test_cpu_worker_moe_slot_local_and_packed_forms_are_bitwise_identical(
        tmp_path, encoding, shared_encoding, shared_down_encoding):
    """Slot-local C->D (8 workers, one slot each), the co-streamed form (3
    workers), the dynamic chunk queue (any worker count, any valid chunk) and
    the packed bank change only who computes a row and where its bytes live,
    never a row's arithmetic or the slot-major merge order."""
    variants = {
        'costream-t3': (3, False, {'FTT_MOE_SCHEDULE': 'slot'}),
        'slot-t8': (8, False, {'FTT_MOE_SCHEDULE': 'slot'}),
        'slot-t8-packed': (8, True, {'FTT_MOE_SCHEDULE': 'slot'}),
        'costream-t3-packed': (3, True, {'FTT_MOE_SCHEDULE': 'costream'}),
        'dynamic-t8-packed': (8, True, {}),
        'dynamic-t3': (3, False, {}),
        'dynamic-t5-packed-tiny-chunks': (5, True, {'FTT_MOE_CHUNK_C': '4', 'FTT_MOE_CHUNK_D': '4'}),
        'dynamic-t8-packed-big-chunks': (8, True, {'FTT_MOE_CHUNK_C': '128', 'FTT_MOE_CHUNK_D': '256'}),
        'dynamic-t4-invalid-chunks': (4, True, {'FTT_MOE_CHUNK_C': '6', 'FTT_MOE_CHUNK_D': '1000'}),
        # balanced router / shared-expert loops: shared gate/up all in the tail, the rest 30%
        'slot-t8-balanced': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_CPU_BALANCE_TAIL': '30'}),
        'slot-t8-packed-balanced': (8, True, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_CPU_BALANCE_TAIL': '90'}),
        'costream-t3-balanced': (3, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_CPU_BALANCE_TAIL': '15'}),
        'dynamic-t5-balanced': (5, True, {'FTT_CPU_BALANCE_TAIL': '30'}),
        # tailed slot-local: contiguous heads + cross-slot tail pools for the
        # gate/up and down rows (FTT_MOE_TAIL); 100 is out of range and must
        # fall back to the untailed form, tiny chunks shrink the tail unit
        'slot-t8-tail25': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '25'}),
        'slot-t8-packed-tail15-tiny-chunks': (8, True, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '15',
                                                        'FTT_MOE_CHUNK_C': '4', 'FTT_MOE_CHUNK_D': '4'}),
        'slot-t8-packed-tail90': (8, True, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '90'}),
        'slot-t8-tail100-ignored': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '100'}),
        'slot-t8-tail25-balanced': (8, False, {'FTT_MOE_SCHEDULE': 'slot', 'FTT_MOE_TAIL': '25',
                                               'FTT_CPU_BALANCE_TAIL': '30'}),
    }
    runs = {
        name: run_moe_shared_kernel(tmp_path / name, encoding, shared_encoding, shared_down_encoding, 8, packed,
                                    threads, env=env)[0]
        for name, (threads, packed, env) in variants.items()
    }
    reference = runs['costream-t3']
    for key, value in runs.items():
        np.testing.assert_array_equal(value, reference, err_msg=f'threads/packed {key}')


def gdn_fixture(seed, vh_count, kh_count, kd, vd, pdim):
    rng = np.random.default_rng(seed)
    return {
        'vh': vh_count, 'kh': kh_count, 'kd': kd, 'vd': vd, 'pdim': pdim,
        'values': vh_count * vd,
        'b_weight': bf16(rng.normal(0, 0.05, (vh_count, pdim))),
        'a_weight': bf16(rng.normal(0, 0.05, (vh_count, pdim))),
        'a_log': rng.normal(-1.0, 0.2, vh_count).astype(np.float32),
        'dt_bias': rng.normal(0.5, 0.3, vh_count).astype(np.float32),
        'norm_weight': bf16(np.ones(vd) + 0.02 * rng.normal(size=vd)),
        'state': bf16(rng.normal(0, 0.1, (vh_count * vd, kd))),
    }


def gdn_call(fixture, round_qk, scratch_type):
    """Renderer-shaped call with one shard, global == local, every value live."""
    return dict(family='gdn_recurrent', variant='persistent', symbol='kernel',
                arguments=['state', 'qkv', 'z', 'projection_input', 'b_weight', 'a_weight',
                           'a_log', 'dt_bias', 'norm_weight', 'result', 'core_scratch'],
                state='state', qkv='qkv', z='z', projection_input='projection_input',
                b_weight='b_weight', a_weight='a_weight', a_log='a_log', dt_bias='dt_bias',
                norm_weight='norm_weight', result='result', core_scratch='core_scratch',
                z_offset='local_values', result_offset='local_values',
                rows=1, qkv_row='0', projection_row='0',
                local_capacity=fixture['values'], active_values=f"{fixture['values']}",
                global_value='local_values', value_heads=fixture['vh'], key_heads=fixture['kh'],
                key_dim=fixture['kd'], value_dim=fixture['vd'], projection_dim=fixture['pdim'],
                repeats=fixture['vh'] // fixture['kh'], epsilon=1e-6,
                query_scale=1.0 / np.sqrt(fixture['kd']), qk_norm_add=False, qk_norm_epsilon=1e-12,
                round_normalized_qk=round_qk, round_beta=True, round_core=False,
                gate_math_mode='accurate', accurate_norm_silu=False, writer_active='True',
                b_weight_encoding=None, a_weight_encoding=None, tiled_value_heads=True,
                scratch_type=scratch_type)


def gdn_types(scratch_type):
    return {'state': 'ftt::bfloat16_t', 'qkv': 'ftt::bfloat16_t', 'z': 'ftt::bfloat16_t',
            'projection_input': 'ftt::bfloat16_t', 'b_weight': 'ftt::bfloat16_t',
            'a_weight': 'ftt::bfloat16_t', 'a_log': 'float', 'dt_bias': 'float',
            'norm_weight': 'ftt::bfloat16_t', 'result': 'ftt::bfloat16_t',
            'core_scratch': scratch_type}


def gdn_token_reference(fixture, qkv, state, projection_input, z, round_scratch=True):
    """One decode step in the scalar semantics: fp32 math, bf16 exactly where
    the template stores (beta round, state rows, scratch, result). The two
    phases stay separated like the kernel: the norm phase reads the complete
    scratch, never a partially written head."""
    vh, kh, kd, vd, pdim, values = (fixture[key] for key in ('vh', 'kh', 'kd', 'vd', 'pdim', 'values'))
    q_all, k_all, v_all = (f32(qkv[:kh * kd]), f32(qkv[kh * kd:2 * kh * kd]), f32(qkv[2 * kh * kd:]))
    proj_in, b_w, a_w = f32(projection_input), f32(fixture['b_weight']), f32(fixture['a_weight'])
    norm_w, z_f = f32(fixture['norm_weight']), f32(z)
    scratch = np.empty(values, np.uint16 if round_scratch else np.float32)

    def scratch_value(core):
        return bf16(core) if round_scratch else np.float32(core)

    def scratch_read(element):
        return f32(element) if round_scratch else element

    for gv in range(values):
        value_head = gv // vd
        key_head = value_head % kh
        b_proj = f32(bf16(b_w[value_head] @ proj_in))
        beta = f32(bf16(1.0 / (1.0 + np.exp(-b_proj))))
        gate_input = a_w[value_head] @ proj_in + fixture['dt_bias'][value_head]
        softplus = np.log1p(np.exp(gate_input)) if gate_input <= 20.0 else gate_input
        decay = np.exp(-np.exp(fixture['a_log'][value_head]) * softplus)
        q_row = q_all[key_head * kd:(key_head + 1) * kd]
        k_row = k_all[key_head * kd:(key_head + 1) * kd]
        q_inv = 1.0 / max(np.sqrt(np.sum(q_row * q_row)), 1e-12)
        k_inv = 1.0 / max(np.sqrt(np.sum(k_row * k_row)), 1e-12)
        state_row = f32(state[gv])
        k_scaled = k_row * k_inv
        recalled = np.sum((state_row * decay) * k_scaled)
        delta = (v_all[gv] - recalled) * beta
        updated = state_row * decay + k_scaled * delta
        state[gv] = bf16(updated)
        q_scaled = q_row * q_inv * fixture['qscale']
        scratch[gv] = scratch_value(np.sum(updated * q_scaled))
    result = np.empty(values, np.uint16)
    cached_head, inverse = -1, 0.0
    for gv in range(values):
        head = gv // vd
        if head != cached_head:
            row = scratch_read(scratch[head * vd:(head + 1) * vd])
            inverse = 1.0 / np.sqrt(np.sum(row * row) / vd + np.float32(1e-6))
            cached_head = head
        gate = z_f[gv]
        activation = gate / (1.0 + np.exp(-gate))
        result[gv] = bf16(scratch_read(scratch[gv]) * inverse * norm_w[gv % vd] * activation)
    return scratch, result


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('scratch_type', ['ftt::bfloat16_t', 'float'])
def test_cpu_worker_gdn_recurrent_team_matches_reference(tmp_path, scratch_type):
    """The fused GDN recurrent kernel (NEON lanes, hoisted qk norms, cached
    norm-phase inverse RMS) against an independent scalar oracle, over three
    tokens of state evolution."""
    fixture = gdn_fixture(407, vh_count=4, kh_count=2, kd=11, vd=10, pdim=18)
    fixture['qscale'] = 1.0 / np.sqrt(fixture['kd'])
    types = gdn_types(scratch_type)
    lib = worker_library(tmp_path, 'kernels/gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja',
                         gdn_call(fixture, round_qk=False, scratch_type=scratch_type),
                         types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    rng = np.random.default_rng(53)
    state = fixture['state'].copy()
    for token in range(3):
        qkv = bf16(rng.normal(0, 0.05, 2 * fixture['kh'] * fixture['kd'] + fixture['values']))
        z = bf16(rng.normal(0, 1.0, fixture['values']))
        proj_in = bf16(rng.normal(0, 0.5, fixture['pdim']))
        result = np.full(fixture['values'], 0x7fc0, np.uint16)
        scratch = np.zeros(fixture['values'], np.uint16 if scratch_type.endswith('bfloat16_t') else np.float32)
        # The reference evolves its own copy from the same pre-token state,
        # so kernel and oracle take identical inputs and both leave the
        # post-token state behind for the next round.
        ref_state = state.copy()
        _, expected_result = gdn_token_reference(fixture, qkv, ref_state, proj_in, z,
                                                 round_scratch=scratch_type.endswith('bfloat16_t'))
        args = (state, qkv, z, proj_in, fixture['b_weight'], fixture['a_weight'],
                fixture['a_log'], fixture['dt_bias'], fixture['norm_weight'], result, scratch)
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
        # Summation-order and libm noise land inside the bf16 state stores;
        # the result tolerance covers what the round trip does not absorb.
        actual, expected = f32(result), f32(expected_result)
        np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.skipif(platform.machine() not in ('aarch64', 'arm64'), reason='NEON reference build')
@pytest.mark.parametrize('scratch_type', ['ftt::bfloat16_t', 'float'])
@pytest.mark.parametrize('round_qk', [False, True])
def test_cpu_worker_gdn_recurrent_neon_matches_scalar_build(tmp_path, scratch_type, round_qk):
    """The NEON lanes are bitwise the scalar reference forms: same RNE bf16
    narrowing, separately rounded products, pairwise fold, over full tokens
    of state evolution with the round_normalized_qk boundaries on and off."""
    fixture = gdn_fixture(407, vh_count=4, kh_count=2, kd=11, vd=10, pdim=18)
    fixture['qscale'] = 1.0 / np.sqrt(fixture['kd'])
    call = gdn_call(fixture, round_qk=round_qk, scratch_type=scratch_type)
    types = gdn_types(scratch_type)
    template = 'kernels/gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja'
    neon = worker_library(tmp_path, template, call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    scalar = worker_library(tmp_path / 'scalar', template, call, types, arch='FTT_ARCH_CPU',
                            defines=('-std=c++20', '-DFTT_GDN_SCALAR_ONLY'))
    rng = np.random.default_rng(53)
    neon_state = fixture['state'].copy()
    scalar_state = fixture['state'].copy()
    for token in range(3):
        qkv = bf16(rng.normal(0, 0.05, 2 * fixture['kh'] * fixture['kd'] + fixture['values']))
        z = bf16(rng.normal(0, 1.0, fixture['values']))
        proj_in = bf16(rng.normal(0, 0.5, fixture['pdim']))
        scratch_shape = (fixture['values'], np.uint16 if scratch_type.endswith('bfloat16_t') else np.float32)
        states, results = [], []
        for lib, state in ((neon, neon_state), (scalar, scalar_state)):
            result = np.full(fixture['values'], 0x7fc0, scratch_shape[1])
            scratch = np.zeros(scratch_shape[0], scratch_shape[1])
            args = (state, qkv.copy(), z.copy(), proj_in.copy(), fixture['b_weight'], fixture['a_weight'],
                    fixture['a_log'], fixture['dt_bias'], fixture['norm_weight'], result, scratch)
            lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
            states.append(state.copy())
            results.append(result.copy())
        np.testing.assert_array_equal(states[0].view(np.uint16), states[1].view(np.uint16))
        np.testing.assert_array_equal(results[0], results[1])


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
def test_cpu_worker_gdn_recurrent_q4_0_gate_matches_reference(tmp_path):
    """Native Q4_0 GDN gate projections (Qwen4 ssm_beta_alpha) decode exactly like
    the scalar oracle. Regression: the recurrent gate path used to reject Q4_0
    and only native-decode IQ4_XS/Q4_K. Integer codes with d=1.0 keep the decoded
    weights bf16-exact so the oracle and the native dot share identical inputs."""
    pdim = 256
    fixture = gdn_fixture(407, vh_count=4, kh_count=2, kd=11, vd=10, pdim=pdim)
    fixture['qscale'] = 1.0 / np.sqrt(fixture['kd'])
    rng = np.random.default_rng(91)
    b_int = rng.integers(-8, 8, (fixture['vh'], pdim)).astype(np.float32)
    a_int = rng.integers(-8, 8, (fixture['vh'], pdim)).astype(np.float32)
    fixture['b_weight'] = bf16(b_int)
    fixture['a_weight'] = bf16(a_int)

    def pack_q4_0(values):
        blocks = pdim // 32
        packed = np.zeros((fixture['vh'], blocks, 18), np.uint8)
        one = np.frombuffer(np.float16(1.0).tobytes(), np.uint8)
        for row in range(fixture['vh']):
            for block in range(blocks):
                codes = (values[row, block * 32:(block + 1) * 32] + 8).astype(np.uint8)
                packed[row, block, :2] = one
                packed[row, block, 2:] = codes[:16] | (codes[16:] << 4)
        return packed.reshape(fixture['vh'], -1)

    packed_b, packed_a = pack_q4_0(b_int), pack_q4_0(a_int)
    types = gdn_types('float')
    types['b_weight'] = 'unsigned char'
    types['a_weight'] = 'unsigned char'
    call = gdn_call(fixture, round_qk=False, scratch_type='float')
    call['b_weight_encoding'] = 'Q4_0'
    call['a_weight_encoding'] = 'Q4_0'
    lib = worker_library(tmp_path, 'kernels/gdn_recurrent/platforms/cpu_worker/persistent.cpp.jinja',
                         call, types, arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    state = fixture['state'].copy()
    for token in range(3):
        qkv = bf16(rng.normal(0, 0.05, 2 * fixture['kh'] * fixture['kd'] + fixture['values']))
        z = bf16(rng.normal(0, 1.0, fixture['values']))
        proj_in = bf16(rng.normal(0, 0.5, pdim))
        result = np.full(fixture['values'], 0x7fc0, np.uint16)
        scratch = np.zeros(fixture['values'], np.float32)
        ref_state = state.copy()
        _, expected_result = gdn_token_reference(fixture, qkv, ref_state, proj_in, z, round_scratch=False)
        args = (state, qkv, z, proj_in, packed_b, packed_a, fixture['a_log'], fixture['dt_bias'],
                fixture['norm_weight'], result, scratch)
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in args))
        np.testing.assert_allclose(f32(result), f32(expected_result), rtol=1e-2, atol=2e-2)


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
def test_cpu_worker_reduce_sum_local_matches_reference(tmp_path):
    """Owner-local sum over a middle axis (Qwen4 hyper-connection stream mix):
    each output row accumulates `capacity` strided source elements in fp32.
    Regression: reduce_sum/local had no cpu_worker template."""
    capacity, features = 4, 8
    rng = np.random.default_rng(5)
    value = rng.normal(0, 1, (capacity, features)).astype(np.float32)
    types = {'value': 'float', 'result': 'float'}
    call = dict(family='reduce_sum', variant='local', symbol='kernel', arguments=['value', 'result'],
                source='value.to(tl.pointer_type(tl.float32))', result='result.to(tl.pointer_type(tl.float32))',
                source_offset='(_fm_offsets) * 8 + (_fm_row)', result_offset='(_fm_row)',
                rows=features, capacity=capacity, tile=4,
                active='((_fm_offsets) < (4)) & ((_fm_row) < (8))',
                outer_active='((_fm_row) < (8))', writer_active='True', identity=False, scalar_value=None)
    lib = worker_library(tmp_path, 'kernels/reduce_sum/platforms/cpu_worker/local.cpp.jinja', call, types,
                         arch='FTT_ARCH_CPU', defines=('-std=c++20',))
    result = np.full(features, np.nan, np.float32)
    lib.run_team(value.ctypes.data_as(ctypes.c_void_p), result.ctypes.data_as(ctypes.c_void_p))
    np.testing.assert_allclose(result, value.sum(axis=0), rtol=1e-5, atol=1e-6)


def _pack_k_major_n8_k16(weight):
    """Scatter a logical [N, K] weight into the k_major_n8_k16 BF16 payload order."""
    n, k = weight.shape
    k_stride = ((n + 7) // 8) * 128
    packed = np.zeros(((k + 15) // 16) * k_stride, np.uint16)
    bits = bf16(weight)
    for row in range(n):
        for col in range(k):
            offset = (col // 16) * k_stride + (row // 8) * 128 + (row % 8) * 16 + (col % 16)
            packed[offset] = bits[row, col]
    return packed


def _dense_multi_row_call(m, n, k):
    k_stride = ((n + 7) // 8) * 128
    return dict(
        family='dense_matmul', variant='packed_k_major_gemv',
        source='value', weight='weight', result='result',
        local_m_capacity=m, local_n_capacity=n, local_k_capacity=k,
        global_n='dense_local_n_offsets', global_k='dense_local_k_offsets',
        weight_offset=(f'((dense_global_k // 16) * {k_stride}) + ((dense_global_n // 8) * 128)'
                       f' + ((dense_global_n % 8) * 16) + (dense_global_k % 16)'),
        source_offset=f'(dense_local_m * {k}) + dense_local_k_offsets',
        result_offset=f'(dense_local_m * {n}) + dense_local_n_offsets',
        result_active=f'(dense_local_m < {m}) and (dense_local_n_offsets < {n})',
        source_active=f'(dense_local_m < {m}) and (dense_local_k_offsets < {k})',
        weight_k_lane=16, k_predicate_redundant=False,
    )


@pytest.mark.skipif(platform.machine().lower() not in {'arm64', 'aarch64'},
                    reason='The packed lane dot needs AArch64 NEON')
@pytest.mark.parametrize('m,n,k', [(8, 16, 32), (5, 13, 48)])
def test_cpu_worker_dense_matmul_multi_row_uses_packed_dot(tmp_path, m, n, k):
    """The multi-token BF16 GEMV must reuse each 4-row weight group across all
    token rows through the packed vector dot, not re-read the weight per token
    in a scalar element loop (the qwen4 output_hc mixer prefill bottleneck)."""
    template = 'kernels/dense_matmul/platforms/cpu_worker/packed_k_major_gemv.cpp.jinja'
    call = _dense_multi_row_call(m, n, k)
    types = {'value': 'ftt::bfloat16_t', 'weight': 'ftt::bfloat16_t', 'result': 'ftt::bfloat16_t'}
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert 'PackedDot' in body
    assert 'cpu_bf16_mul_rno' not in body

    rng = np.random.default_rng(7)
    weight = rng.normal(0, 0.05, (n, k)).astype(np.float32)
    source = rng.normal(0, 0.5, (m, k)).astype(np.float32)
    packed = _pack_k_major_n8_k16(weight)
    value = bf16(source)
    result = np.full(m * n, 0x7fc0, np.uint16)
    lib = worker_library(tmp_path, template, call, types, arch='FTT_ARCH_CPU',
                         defines=('-std=c++20', '-march=armv8-a', '-ffp-contract=off', '-DFTT_CPU_NO_SVE_DOT'))
    lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (value, packed, result)))
    expected = f32(value).astype(np.float64) @ f32(bf16(weight)).astype(np.float64).T
    np.testing.assert_allclose(f32(result).reshape(m, n), expected, rtol=3e-2, atol=3e-2)



@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('template,call,types', [
    ('kernels/block_fp8/platforms/cpu_worker/simt.cpp.jinja',
     dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
          local_n_capacity=32, active_n='32', n_mask='local_n_offsets < 32', k=512,
          weight_encoding='Q4_0', weight_row_offset='local_n_offsets * 288',
          destination_offset='local_n_offsets'),
     {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}),
    ('kernels/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja',
     dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
          gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
          experts=8, top_k=4, hidden=256, intermediate=256,
          gate_row_bytes=144, down_row_bytes=144,
          router_groups=2, gateup_groups=256, hidden_groups=64,
          weight_encoding='Q4_0', down_weight_encoding='Q4_0', destination_offset='0'),
     {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
      'up_weight': 'unsigned char', 'down_weight': 'unsigned char', 'result': 'float'}),
], ids=['block_fp8_gemv', 'quantized_moe_gemv'])
def test_cpu_worker_weight_stream_prefetch_distance_is_tunable(template, call, types):
    """The weight-row prefetches must take their distance from
    ftt::quantized::prefetch_distance() (FTT_PF_BYTES, default the measured
    8 KiB recovery point), not the hardcoded 4 KiB that leaves the file
    mapping's DRAM latency and page walks exposed."""
    body = CppTemplateRegistry().render(template, {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert 'prefetch_distance()' in body
    assert re.search(r'prefetch_bytes\([^)]*\+ *4096', body) is None


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.skipif(platform.machine() != 'aarch64', reason='NEON int8 build')
@pytest.mark.parametrize('r', [2, 4])
def test_native_dot_rows_q6_k_is_bitwise_per_row_dot(tmp_path, r):
    """dot_rows interleaves the rows' accumulator chains for ILP; per row the
    superblock order and the two per-lane fp32 accumulators stay dot()'s, so a
    group's outputs must equal that row's dot() bit for bit."""
    packed, _ = packed_rows('Q6_K', rows=8)
    source = bf16(np.random.default_rng(71).normal(0, 0.04, 512))
    types = {'source': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'rows': 'float', 'scalar': 'float'}
    body = f'''#include <ftt/quantized_ops.h>
static void kernel(ftt::bfloat16_t *source, unsigned char *weight, float *rows, float *scalar) {{
    const auto prepared = ftt::quantized::prepare<ftt::quantized::encoding::q6_k>(source, 512LL);
    ftt::quantized::dot_rows<ftt::quantized::encoding::q6_k, {r}>(
        prepared, weight, 420LL, 512LL, rows);
    for (int row = 0; row < {r}; ++row)
        scalar[row] = ftt::quantized::dot<ftt::quantized::encoding::q6_k>(
            prepared, weight + row * 420LL, 512LL);
}}'''
    lib = library(tmp_path, body, types, mesh=(1,), flags=('-DFTT_CPU_INT8_ACTIVATIONS',))
    got = np.full(r, np.nan, np.float32)
    want = np.full(r, np.nan, np.float32)
    lib.run(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed.reshape(-1), got, want)))
    np.testing.assert_array_equal(got, want)


def _projection_call(n, encoding, row_bytes):
    return dict(family='block_fp8', variant='simt', value='value', weight='weight', result='result',
                local_n_capacity=n, active_n=str(n), n_mask=f'local_n_offsets < {n}', k=512,
                weight_encoding=encoding, weight_row_offset=f'local_n_offsets * {row_bytes}',
                destination_offset='local_n_offsets')


@pytest.mark.parametrize('n,encoding,cursor', [
    (41, 'Q4_0', 'local_n_offsets_cursor'),       # scalar decode rows (qkv / z / out_proj / hc sites)
    (65536, 'Q6_K', 'ftt_bfp_group_cursor'),      # 4-row groups (the logits site)
], ids=['scalar_rows', 'q6_k_groups'])
def test_cpu_worker_decode_projection_uses_balanced_loop(n, encoding, cursor):
    """Decode (m=1) projection rows go through ftt::balanced::cursor so the
    tail of every event is drained by the faster cores instead of waiting for
    the 2.2 GHz pair under a fixed static split."""
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    body = CppTemplateRegistry().render('kernels/block_fp8/platforms/cpu_worker/simt.cpp.jinja', {
        'render_calls': [dict(_projection_call(n, encoding, 288), symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 4, 'distributed_entry': False,
    })
    assert '#include <ftt/balanced_loop.h>' in body
    assert f'ftt::balanced::cursor {cursor}(' in body
    assert 'schedule(static)' not in body


@pytest.mark.skipif(platform.system() == 'Windows', reason='OpenMP host build')
@pytest.mark.parametrize('tail', ['0', '50', '90'])
@pytest.mark.parametrize('encoding', ['Q4_0', 'Q6_K'])
def test_cpu_worker_balanced_projection_covers_every_row_each_launch(tmp_path, monkeypatch, encoding, tail):
    """With a shared tail the team must still write every row, and the tail
    word must restart on the next launch of the same site (epoch), not stay
    drained from the previous one."""
    monkeypatch.setenv('FTT_CPU_BALANCE_TAIL', tail)
    packed, decoded = packed_rows(encoding, rows=41)
    source = bf16(np.random.default_rng(73).normal(0, 0.04, 512))
    types = {'value': 'ftt::bfloat16_t', 'weight': 'unsigned char', 'result': 'float'}
    lib = worker_library(tmp_path, 'kernels/block_fp8/platforms/cpu_worker/simt.cpp.jinja',
                         _projection_call(41, encoding, packed.shape[1]), types)
    expected = decoded @ f32(source)
    first = None
    for _launch in range(3):
        actual = np.full(41, np.nan, np.float32)
        lib.run_team(*(a.ctypes.data_as(ctypes.c_void_p) for a in (source, packed, actual)))
        assert not np.isnan(actual).any(), f'rows left unwritten: {np.flatnonzero(np.isnan(actual))}'
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)
        if first is None:
            first = actual.copy()
        np.testing.assert_array_equal(actual, first)


def test_cpu_worker_moe_router_and_shared_expert_use_balanced_loops():
    """Slot-local workers finish their own expert at different times (cores
    binned 2.2-2.6 GHz), so the router and the shared expert's gate/up and
    down rows are claimed through ftt::balanced::cursor; the shared gate/up
    site puts its whole range in the tail (site share 100) as the absorber."""
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
             'up_weight': 'unsigned char', 'down_weight': 'unsigned char',
             'shared_gate_weight': 'unsigned char', 'shared_up_weight': 'unsigned char',
             'shared_down_weight': 'unsigned char', 'shared_gate_row': 'ftt::bfloat16_t', 'result': 'float'}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
                experts=8, top_k=8, hidden=256, intermediate=256, gate_row_bytes=144, down_row_bytes=144,
                router_groups=2, gateup_groups=512, hidden_groups=64,
                weight_encoding='Q4_0', down_weight_encoding='Q4_0', destination_offset='0',
                shared=True, shared_gate_weight='shared_gate_weight', shared_up_weight='shared_up_weight',
                shared_down_weight='shared_down_weight', shared_gate_row='shared_gate_row',
                shared_intermediate=256, shared_gate_row_bytes=144, shared_down_row_bytes=144,
                shared_gateup_groups=64, shared_weight_encoding='Q4_0', shared_down_weight_encoding='Q4_0')
    body = CppTemplateRegistry().render('kernels/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja', {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 8, 'distributed_entry': False,
    })
    assert '#include <ftt/balanced_loop.h>' in body
    for site in ('local_router_group', 'local_shared_group', 'local_shared_hidden_group'):
        assert f'ftt::balanced::cursor {site}_cursor(' in body, site
    assert re.search(r'local_shared_group_tail_epoch,\s*100\);', body)


def test_cpu_worker_moe_slot_local_tail_pool():
    """FTT_MOE_TAIL hands each expert's last rows to a cross-slot pool: the
    slot-local heads stay contiguous, the tails are claimed through the same
    atomic counters the dynamic form uses (reset before the B barrier), and
    the routed down rows move behind the section barrier that publishes the
    stolen C-tail rows -- a down row needs its slot's whole activated vector."""
    types = {'value': 'ftt::bfloat16_t', 'router_weight': 'float', 'gate_weight': 'unsigned char',
             'up_weight': 'unsigned char', 'down_weight': 'unsigned char',
             'shared_gate_weight': 'unsigned char', 'shared_up_weight': 'unsigned char',
             'shared_down_weight': 'unsigned char', 'shared_gate_row': 'ftt::bfloat16_t', 'result': 'float'}
    call = dict(family='quantized_moe_decode', variant='gemv', value='value', router_weight='router_weight',
                gate_weight='gate_weight', up_weight='up_weight', down_weight='down_weight', result='result',
                experts=8, top_k=8, hidden=256, intermediate=256, gate_row_bytes=144, down_row_bytes=144,
                router_groups=2, gateup_groups=512, hidden_groups=64,
                weight_encoding='Q4_0', down_weight_encoding='Q4_0', destination_offset='0',
                shared=True, shared_gate_weight='shared_gate_weight', shared_up_weight='shared_up_weight',
                shared_down_weight='shared_down_weight', shared_gate_row='shared_gate_row',
                shared_intermediate=256, shared_gate_row_bytes=144, shared_down_row_bytes=144,
                shared_gateup_groups=64, shared_weight_encoding='Q4_0', shared_down_weight_encoding='Q4_0')
    body = CppTemplateRegistry().render('kernels/quantized_moe_decode/platforms/cpu_worker/gemv.cpp.jinja', {
        'render_calls': [dict(call, symbol='kernel', arguments=list(types))],
        'argument_types': {name: {'type': typ, 'pointer': True} for name, typ in types.items()},
        'mesh_hierarchy': [1], 'block_threads': 8, 'distributed_entry': False,
    })
    assert 'std::getenv("FTT_MOE_TAIL")' in body
    assert 'ftt_moe_slot_local && !ftt_moe_tailed' in body
    assert 'ftt_moe_tailed = ftt_moe_slot_local &&' in body
    # two claim pools (C and D) on the shared counters, next to the dynamic form's own
    assert body.count('ftt_moe_next_c.value.fetch_add') >= 2
    assert body.count('ftt_moe_next_d.value.fetch_add') >= 2
    # the C tail pool runs before the section barrier, the tailed down rows only after it
    assert body.index('ftt_moe_tail_units') < body.index('FTT_MOE_PHASE_MARK(2)') < body.index('ftt_moe_tail_d_units')
