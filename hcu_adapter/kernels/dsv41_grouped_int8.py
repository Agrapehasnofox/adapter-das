# SPDX-License-Identifier: Apache-2.0
"""Grouped channel-INT8 output projection for cached gfx938 prefill."""
from functools import lru_cache

import torch
import triton
import triton.language as tl

from .indexer_topk_post_triton import _supported_device


@triton.jit
def _grouped_int8(codes, weight, row_scale, channel_scale, out, rows,
                  pitch: tl.constexpr, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr):
    m = tl.program_id(0) * bm + tl.arange(0, bm)
    n = tl.program_id(1) * bn + tl.arange(0, bn)
    group = tl.program_id(2)
    k = tl.arange(0, bk)
    a = codes + (m[:, None] * 8 + group) * pitch + k[None, :]
    b = weight + (group * 1024 + n[None, :]) * 4096 + k[:, None]
    acc = tl.full((bm, bn), 0, tl.int32)
    for _ in range(4096 // bk):
        acc = tl.dot(tl.load(a, m[:, None] < rows, other=0), tl.load(b), acc)
        a += bk
        b += bk
    xs = tl.load(row_scale + m * 8 + group, m < rows, other=0)
    ws = tl.load(channel_scale + group * 1024 + n)
    v = acc.to(tl.float32) * xs[:, None] * ws[None, :]
    tl.store(out + (m[:, None] * 8 + group) * 1024 + n[None, :], v, m[:, None] < rows)


@lru_cache(maxsize=1)
def _quantizer():
    try:
        from lightop._lmslim_native.layers.gemm.int8_utils import _per_token_quant_int8
    except ImportError:
        return None
    if (not isinstance(_per_token_quant_int8, triton.runtime.JITFunction)
            or _per_token_quant_int8.arg_names != ['x_ptr', 'xq_ptr', 'scale_ptr', 'stride_x',
                                                   'stride_xq', 'N', 'BLOCK']):
        return None
    return _per_token_quant_int8


def try_grouped_projection(x, weight, scale):
    if (not x.is_cuda or x.ndim != 3 or x.shape[1:] != (8, 4096)
            or not 128 <= x.shape[0] <= 16384 or not x.is_contiguous()
            or x.dtype != torch.bfloat16 or weight.shape != (8192, 4096)
            or weight.dtype != torch.int8 or not weight.is_contiguous()
            or scale.shape != (8192, 1) or scale.dtype != torch.float32 or not scale.is_contiguous()
            or x.device != weight.device or x.device != scale.device
            or not _supported_device(x.device.index)):
        return None
    quantize = _quantizer()
    if quantize is None:
        return None
    rows = x.shape[0]
    # The 64-byte pad breaks the 32 KiB row stride on full prefill batches.
    pitch = 4160 if rows >= 2048 else 4096
    codes = torch.empty((rows * 8, pitch), dtype=torch.int8, device=x.device)
    scales = torch.empty(rows * 8, dtype=torch.float32, device=x.device)
    quantize[(rows * 8,)](x, codes, scales, 4096, pitch, 4096, 4096,
                          num_warps=8, num_stages=1)
    out = x.new_empty((rows, 8, 1024))
    _grouped_int8[(triton.cdiv(rows, 128), 4, 8)](
        codes, weight, scales, scale, out, rows, pitch, 128, 256, 64,
        num_warps=8, matrix_instr_nonkdim=16)
    return out
