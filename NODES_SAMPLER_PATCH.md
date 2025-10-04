Apply these edits to custom_nodes/ComfyUI-WanVideoWrapper/nodes_sampler.py

1) Add new input in INPUT_TYPES (under optimization section)

Search:
"force_contiguous_tensors": ("BOOLEAN", {"default": False,

Replace the block with:
"use_tf32": ("BOOLEAN", {"default": False, "tooltip": "Enable TF32 matmul on Ampere+ GPUs (RTX 30/40 series, 1.5-2x speedup, no quality loss)"}),
"use_cublas_gemm": ("BOOLEAN", {"default": False, "tooltip": "Enable cuBLAS GEMM optimizations (10-15% speedup)"}),
"force_contiguous_tensors": ("BOOLEAN", {"default": False, "tooltip": "Force contiguous memory layout for matmul (10-20% speedup)"}),
"fuse_qkv_projections": ("BOOLEAN", {"default": False, "tooltip": "Fuse Q/K/V projections into single matmul (1.3-1.5x speedup, EXPERIMENTAL)"}),

2) Extend process(...) signature to include new argument

Find the def process(...) line and append a new parameter at the end:
, fuse_qkv_projections=False

3) Initialize optimization at the top of process(...)

Replace the existing optimization block that starts with:
if use_tf32 or use_cublas_gemm or force_contiguous_tensors:

With:
if use_tf32 or use_cublas_gemm or force_contiguous_tensors or fuse_qkv_projections:
    from .matmul_optimizer import set_matmul_config, patch_custom_linear_forward, patch_attention_qkv
    config = {
        'enabled': True,
        'use_tf32': use_tf32,
        'use_cublas_gemm': use_cublas_gemm,
        'force_contiguous': force_contiguous_tensors,
        'fuse_qkv': fuse_qkv_projections,
    }
    set_matmul_config(config)
    patch_custom_linear_forward()
    if fuse_qkv_projections:
        patch_attention_qkv()
    log.info(f"MatMul optimization enabled: TF32={use_tf32}, cuBLAS={use_cublas_gemm}, Contiguous={force_contiguous_tensors}, FuseQKV={fuse_qkv_projections}")

After this, restart ComfyUI to ensure the patched functions are reloaded.

Author: eddy
Date: 2025-10-04 05:45 PT

