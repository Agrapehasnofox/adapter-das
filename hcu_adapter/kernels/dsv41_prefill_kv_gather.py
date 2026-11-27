# SPDX-License-Identifier: Apache-2.0
"""Gather paged, block-scaled FP8 KV rows into a BF16 prefill workspace."""
import torch
import triton
import triton.language as tl

from .indexer_topk_post_triton import _supported_device


@triton.jit(do_not_specialize=['cache', 'out'])
def _gather_fp8_rows(out, cache, lengths, block_table, out_batch_stride, out_row_stride,
                     page_stride, table_stride, offset, page_size: tl.constexpr,
                     tile_rows: tl.constexpr):
    batch = tl.program_id(1)
    rows = tl.program_id(0) * tile_rows + tl.arange(0, tile_rows)
    live = rows < tl.load(lengths + batch)
    block = tl.load(block_table + batch * table_stride + rows // page_size, live, other=0)
    # Paged pools can exceed the ROCm 32-bit buffer offset limit.
    page = cache + block.to(tl.int64) * page_stride
    slot = rows % page_size
    data = page + slot * 576
    cols = tl.arange(0, 512)
    raw = tl.load(data[:, None] + cols[None, :], live[:, None], other=0)
    fp8 = raw.to(tl.float8e4nv, bitcast=True)
    scales = tl.load((page + page_size * 576 + slot * 8)[:, None] + tl.arange(0, 8)[None, :],
                     live[:, None], other=127)
    values = tl.reshape(fp8.to(tl.float32), (tile_rows, 8, 64))
    values *= tl.exp2(scales.to(tl.float32) - 127.0)[:, :, None]
    dest = out + batch.to(tl.int64) * out_batch_stride + (offset + rows.to(tl.int64)) * out_row_stride
    tl.store(dest[:, None] + cols[None, :], tl.reshape(values, (tile_rows, 512)),
             live[:, None] & (cols < 448)[None, :])
    tail = tl.arange(0, 64)
    bf16 = tl.load((data + 448).to(tl.pointer_type(tl.bfloat16))[:, None] + tail[None, :],
                   live[:, None], other=0.0)
    tl.store(dest[:, None] + 448 + tail[None, :], bf16, live[:, None])


def try_gather_compressed_prefill(out, cache, lengths, table, page_size, offset, max_len):
    if (max_len is None or max_len < 512 or lengths.numel() == 0
            or cache.ndim != 3 or cache.shape[1:] != (page_size, 584)
            or cache.stride(-1) != 1 or cache.stride(0) < page_size * 584
            or cache.dtype != torch.uint8 or not cache.is_cuda
            or out.ndim != 3 or out.shape[0] != lengths.numel() or out.shape[-1] != 512
            or out.stride(-1) != 1 or out.dtype != torch.bfloat16
            or offset < 0 or offset + max_len > out.shape[1]
            or lengths.ndim != 1 or lengths.dtype != torch.int32 or not lengths.is_contiguous()
            or table.ndim != 2 or table.dtype != torch.int32 or table.stride(1) != 1
            or any(t.device != cache.device for t in (out, lengths, table))
            or not _supported_device(cache.device.index)):
        return False
    _gather_fp8_rows[(triton.cdiv(max_len, 16), lengths.numel())](
        out, cache, lengths, table, out.stride(0), out.stride(1), cache.stride(0),
        table.stride(0), offset, page_size, 16, num_warps=4)
    return True
