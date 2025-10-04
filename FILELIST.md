Files modified for fused QKV optimization:

1) custom_nodes/ComfyUI-WanVideoWrapper/matmul_optimizer.py
   - New: fused_qkv_projection with FP8 handling and F.linear fused path
   - New: patch_attention_qkv() to monkey-patch WanSelfAttention.qkv_fn
   - Patched: optimized_linear and patch_custom_linear_forward

2) custom_nodes/ComfyUI-WanVideoWrapper/nodes_sampler.py
   - Added inputs: use_tf32, use_cublas_gemm, force_contiguous_tensors, fuse_qkv_projections
   - process(...) signature now includes fuse_qkv_projections
   - On process start, calls set_matmul_config, patch_custom_linear_forward, and patch_attention_qkv when enabled

3) custom_nodes/ComfyUI-WanVideoWrapper/MATMUL_OPTIMIZATION_README.md
   - Readme describing what changed and how to enable

Included full copies here:
- releases/fused_qkv_v1/matmul_optimizer.py
- releases/fused_qkv_v1/MATMUL_OPTIMIZATION_README.md

nodes_sampler.py is large; see NODES_SAMPLER_PATCH.md for exact patch instructions to reproduce the changes.

Author: eddy
Date: 2025-10-04 05:45 PT

