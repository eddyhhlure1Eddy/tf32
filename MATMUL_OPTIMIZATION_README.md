# Matrix Multiplication Optimization (Fused QKV Release)

## Files

- matmul_optimizer.py
- nodes_sampler.py (patch instructions only)
- MATMUL_OPTIMIZATION_README.md

## What changed

- Added fused QKV projection to WanSelfAttention.qkv_fn
- Added sampler options: use_tf32, use_cublas_gemm, force_contiguous_tensors, fuse_qkv_projections
- Patched CustomLinear.forward to enforce contiguous when enabled

## Verify it is active

- Console should print:
  - MatMul optimization enabled: TF32=..., cuBLAS=..., Contiguous=..., FuseQKV=...
  - WanSelfAttention.qkv_fn patched for fused QKV
- Stack trace during errors will include matmul_optimizer.py:fused_qkv_fn / fused_qkv_projection

## How to use

Enable in WanVideoSampler:
- use_tf32: True
- use_cublas_gemm: True
- force_contiguous_tensors: True
- fuse_qkv_projections: True

## Notes

- For FP8 weights, fused_qkv_projection uses torch._scaled_mm per head to preserve scale; otherwise uses a single F.linear with concatenated weights.
- Extremely long sequence lengths are dominated by attention O(L^2); consider sparse/windowed attention for large speedups.

**Author**: eddy
**Date**: 2025-10-04 05:45 PT

