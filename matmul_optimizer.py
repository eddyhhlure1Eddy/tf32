import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import log

_MATMUL_CONFIG = {
    'enabled': False,
    'use_tf32': False,
    'use_cublas_gemm': False,
    'force_contiguous': True,
    'fuse_qkv': False,
}

_FUSED_QKV_CACHE = {}

def set_matmul_config(config):
    global _MATMUL_CONFIG
    _MATMUL_CONFIG.update(config)

    if config.get('use_tf32', False) and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        log.info("TF32 enabled for matmul")

    if config.get('use_cublas_gemm', False):
        torch.backends.cudnn.benchmark = True
        log.info("cuBLAS GEMM optimization enabled")

    if config.get('fuse_qkv', False):
        log.info("QKV fusion enabled")

def get_matmul_config():
    return _MATMUL_CONFIG

@torch.compiler.disable()
def fused_qkv_projection(x, q_weight, k_weight, v_weight, q_bias=None, k_bias=None, v_bias=None, q_scale=None, k_scale=None, v_scale=None):
    batch, seq_len, dim = x.shape
    out_dim = q_weight.shape[0]

    is_fp8 = (q_weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or
               k_weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) or
               v_weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2))

    if is_fp8:
        input_dtype = x.dtype
        x_flat = x.reshape(-1, dim)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        scale_a = torch.ones((), device=x_flat.device, dtype=torch.float32)
        x_fp8 = torch.clamp(x_flat, min=-448, max=448).to(torch.float8_e4m3fn)
        q_scale = q_scale if q_scale is not None else torch.ones((), device=x_flat.device, dtype=torch.float32)
        k_scale = k_scale if k_scale is not None else torch.ones((), device=x_flat.device, dtype=torch.float32)
        v_scale = v_scale if v_scale is not None else torch.ones((), device=x_flat.device, dtype=torch.float32)
        try:
            q = torch._scaled_mm(x_fp8, q_weight.t(), out_dtype=input_dtype, bias=q_bias, scale_a=scale_a, scale_b=q_scale)
            k = torch._scaled_mm(x_fp8, k_weight.t(), out_dtype=input_dtype, bias=k_bias, scale_a=scale_a, scale_b=k_scale)
            v = torch._scaled_mm(x_fp8, v_weight.t(), out_dtype=input_dtype, bias=v_bias, scale_a=scale_a, scale_b=v_scale)
        except RuntimeError:
            q = torch.matmul(x_flat.to(input_dtype), q_weight.to(input_dtype).t())
            k = torch.matmul(x_flat.to(input_dtype), k_weight.to(input_dtype).t())
            v = torch.matmul(x_flat.to(input_dtype), v_weight.to(input_dtype).t())
            if q_bias is not None:
                q = q + q_bias
                k = k + k_bias
                v = v + v_bias
        q = q.reshape(batch, seq_len, out_dim)
        k = k.reshape(batch, seq_len, out_dim)
        v = v.reshape(batch, seq_len, out_dim)
        return q, k, v

    cache_key = (id(q_weight), id(k_weight), id(v_weight))
    if cache_key not in _FUSED_QKV_CACHE:
        qkv_weight = torch.cat([q_weight.to(x.dtype), k_weight.to(x.dtype), v_weight.to(x.dtype)], dim=0).contiguous()
        _FUSED_QKV_CACHE[cache_key] = qkv_weight
    else:
        qkv_weight = _FUSED_QKV_CACHE[cache_key]

    x_flat = x.reshape(-1, dim)
    if not x_flat.is_contiguous():
        x_flat = x_flat.contiguous()

    qkv_bias = None
    if q_bias is not None and k_bias is not None and v_bias is not None:
        qkv_bias = torch.cat([q_bias.to(x.dtype), k_bias.to(x.dtype), v_bias.to(x.dtype)], dim=0)

    qkv = torch.nn.functional.linear(x_flat, qkv_weight, bias=qkv_bias)

    q, k, v = qkv.split([out_dim, out_dim, out_dim], dim=-1)

    q = q.reshape(batch, seq_len, out_dim)
    k = k.reshape(batch, seq_len, out_dim)
    v = v.reshape(batch, seq_len, out_dim)

    return q, k, v

@torch.compiler.disable()
def optimized_linear(input, weight, bias=None):
    if not _MATMUL_CONFIG['enabled']:
        return torch.nn.functional.linear(input, weight, bias)

    if _MATMUL_CONFIG['force_contiguous']:
        if not input.is_contiguous():
            input = input.contiguous()
        if not weight.is_contiguous():
            weight = weight.contiguous()

    return torch.nn.functional.linear(input, weight, bias)
    
def patch_attention_qkv():
    try:
        from .wanvideo.modules import model as model_module
        WanSelfAttention = model_module.WanSelfAttention

        if not hasattr(WanSelfAttention, '_original_qkv_fn'):
            WanSelfAttention._original_qkv_fn = WanSelfAttention.qkv_fn

        @torch.compiler.disable()
        def fused_qkv_fn(self, x):
            if not _MATMUL_CONFIG.get('fuse_qkv', False):
                return WanSelfAttention._original_qkv_fn(self, x)

            b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim
            q_weight = self.q.weight
            k_weight = self.k.weight
            v_weight = self.v.weight
            q_bias = self.q.bias if getattr(self.q, 'bias', None) is not None else None
            k_bias = self.k.bias if getattr(self.k, 'bias', None) is not None else None
            v_bias = self.v.bias if getattr(self.v, 'bias', None) is not None else None
            q_scale = getattr(self.q, 'scale_weight', None)
            k_scale = getattr(self.k, 'scale_weight', None)
            v_scale = getattr(self.v, 'scale_weight', None)

            q, k, v = fused_qkv_projection(x, q_weight, k_weight, v_weight, q_bias, k_bias, v_bias, q_scale, k_scale, v_scale)

            q = self.norm_q(q).view(b, s, n, d)
            k = self.norm_k(k).view(b, s, n, d)
            v = v.view(b, s, n, d)
            return q, k, v

        WanSelfAttention.qkv_fn = fused_qkv_fn
        log.info("WanSelfAttention.qkv_fn patched for fused QKV")
    except Exception as e:
        log.warning(f"Failed to patch WanSelfAttention.qkv_fn: {e}")

def patch_custom_linear_forward():
    try:
        from . import custom_linear as custom_linear_module

        if not hasattr(custom_linear_module.CustomLinear, '_original_forward'):
            custom_linear_module.CustomLinear._original_forward = custom_linear_module.CustomLinear.forward

        @torch.compiler.disable()
        def optimized_custom_linear_forward(self, input):
            weight, bias = custom_linear_module.cast_bias_weight(self, input)

            if self.scale_weight is not None:
                if weight.numel() < input.numel():
                    weight = weight * self.scale_weight
                else:
                    input = input * self.scale_weight

            if self.lora is not None:
                weight = self.apply_lora(weight).to(self.compute_dtype)

            if _MATMUL_CONFIG['enabled'] and _MATMUL_CONFIG['force_contiguous']:
                if not input.is_contiguous():
                    input = input.contiguous()
                if not weight.is_contiguous():
                    weight = weight.contiguous()

            return torch.nn.functional.linear(input, weight, bias)

        custom_linear_module.CustomLinear.forward = optimized_custom_linear_forward
        log.info("CustomLinear forward patched for matmul optimization")
    except Exception as e:
        log.warning(f"Failed to patch CustomLinear: {e}")

def unpatch_custom_linear_forward():
    try:
        from . import custom_linear as custom_linear_module
        if hasattr(custom_linear_module.CustomLinear, '_original_forward'):
            custom_linear_module.CustomLinear.forward = custom_linear_module.CustomLinear._original_forward
            log.info("CustomLinear forward unpatched")
    except Exception as e:
        log.warning(f"Failed to unpatch CustomLinear: {e}")


