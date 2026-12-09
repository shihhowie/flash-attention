"""SM75 benchmark check: FA2 varlen+paged-KV vs. pyTorch XFormer.

Covers the varlen prefill and decode on dim128

    CUDA_VISIBLE_DEVICES=<rtx8000> python tests/sm75_paged_numerics.py

Since we are directly comparing two variants I created a dedicated wheel
that has 2 precompiled .so files with different module names.
Copied flash_attn_varlen_func from vllm_flash_attn/flash_attn_interface.py
with some minor modification for special import.
"""
import os
import sys
from typing import Optional, Union, Tuple, List
import argparse 

import torch
import torch.nn.functional as F

from einops import rearrange
from triton.testing import do_bench

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vllm_flash_attn import _vllm_fa2_C  # noqa: F401
from vllm_flash_attn import _vllm_fa2_C_v2  # noqa: F401


torch.manual_seed(1234)
dev = "cuda:0"

NUM_Q_HEADS, NUM_KV_HEADS, HEAD = 8, 2, 128
BLOCK_SIZE = 16

def maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x

def flash_attn_varlen_func(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None, # only used for non-paged prefill
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size: Optional[List[int]] = None,
    softcap=0.0, # 0.0 means deactivated
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    # FA3 Only
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    num_splits: int = 0,
    # Version selector
    fa_version: int = 2,
    s_aux=None,
    cp_world_size=1,
    cp_rank=0,
    cp_tot_seqused_k=None,
    variant="v1"
):
    
    assert cu_seqlens_k is not None or seqused_k is not None, \
        "cu_seqlens_k or seqused_k must be provided"
    assert cu_seqlens_k is None or seqused_k is None, \
        "cu_seqlens_k and seqused_k cannot be provided at the same time"
    assert block_table is None or seqused_k is not None, \
        "seqused_k must be provided if block_table is provided"
    
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    # custom op does not support non-tuple input
    real_window_size: Tuple[int, int]
    if window_size is None:
        real_window_size = (-1, -1)
    else:
        assert len(window_size) == 2
        real_window_size = (window_size[0], window_size[1])
    q, k, v = [maybe_contiguous(x) for x in (q, k, v)]
    
    dummy_cu_seqlens_k = torch.empty_like(cu_seqlens_q)
    
    if scheduler_metadata is not None and q_descale is not None \
        and k_descale is not None and v_descale is not None:
            raise NotImplementedError(
                "FA2 does not support scheduler_metadata, q_descale, "
                "k_descale, v_descale"
            )
    if s_aux is not None:
        raise NotImplementedError("FA2 does not support s_aux")
    if num_splits > 1:
        raise NotImplementedError("FA2 does not support num_splits > 1")

    if variant == "v1":
        varlen_fwd = torch.ops._vllm_fa2_C.varlen_fwd
    elif variant == "v2":
        varlen_fwd = torch.ops._vllm_fa2_C_v2.varlen_fwd
    out, softmax_lse = varlen_fwd(
        q, k, v,
        out,
        cu_seqlens_q,
        # cu_seqlens_k not used since we use seqused_k, but flash_api.cpp 
        # still wants it so we pass all zeros
        dummy_cu_seqlens_k if cu_seqlens_k is None else cu_seqlens_k,
        seqused_k,
        None,
        block_table,
        alibi_slopes,
        max_seqlen_q,
        max_seqlen_k,
        dropout_p,
        softmax_scale,
        False,
        causal,
        real_window_size[0],
        real_window_size[1],
        softcap,
        return_softmax_lse and dropout_p > 0,
        num_splits,
        None,
    )
    return (out, softmax_lse) if return_softmax_lse else out

def flops(
    batch,
    nheads,
    seqlen_q,
    seqlen_k,
    headdim,
    headdim_v,
    causal=False,
    window_size=(None, None),
    has_qv=False,
):
    if causal:
        avg_seqlen = (max(0, seqlen_k - seqlen_q) + seqlen_k) / 2
    else:
        if window_size == (None, None):
            avg_seqlen = seqlen_k
        else:
            row_idx = torch.arange(seqlen_q, device="cuda")
            col_left = (
                torch.maximum(row_idx + seqlen_k - seqlen_q - window_size[0], torch.tensor(0))
                if window_size[0] is not None
                else torch.zeros_like(row_idx)
            )
            col_right = (
                torch.minimum(
                    row_idx + seqlen_k - seqlen_q + window_size[1], torch.tensor(seqlen_k - 1)
                )
                if window_size[1] is not None
                else torch.full_like(row_idx, seqlen_k - 1)
            )
            avg_seqlen = (col_right - col_left + 1).float().mean().item()
    eff_headdim = headdim + headdim_v if has_qv else headdim
    return batch * nheads * 2 * seqlen_q * avg_seqlen * (eff_headdim + headdim_v)

def bandwidth_fwd_bytes(
    batch,
    nheads,
    nheads_kv,
    seqlen_q,
    seqlen_k,
    headdim,
    headdim_v,
    dtype_bytes=2,
    has_qv=False,
    shared_kv=False,
):
    """HBM traffic for one attention pass: read Q,K,V + write O."""
    q = batch * nheads * seqlen_q * headdim
    qv = batch * nheads * seqlen_q * headdim_v if has_qv else 0
    k = batch * nheads_kv * seqlen_k * headdim
    v = batch * nheads_kv * seqlen_k * headdim_v if not shared_kv else 0
    o = batch * nheads * seqlen_q * headdim_v
    return (q + qv + k + v + o) * dtype_bytes

def xformer_attn(q, k, v, causal=False, softmax_scale=None):
    """xformer varlen attention"""
    q_torch = q.permute(0,2,1,3).contiguous().clone()
    k_torch = k.permute(0,2,1,3).contiguous().clone()
    v_torch = v.permute(0,2,1,3).contiguous().clone()

    nheads_q = q_torch.size(1)
    nheads_k = k_torch.size(1)
    gqa = nheads_q != nheads_k

    seqlen_q = q_torch.size(2)
    seqlen_k = k_torch.size(2)

    is_causal = False
    attn_mask = None
    if causal:
        if seqlen_q == seqlen_k:
            is_causal = True
        else:
            diagonal_offset = seqlen_k - seqlen_q
            attn_mask = torch.trill(
                torch.ones((seqlenq, seqlen_k), dtype=torch.bool, device=q_torch.device),
                diagonal=diagonal_offset
            )
    output_torch = F.scaled_dot_product_attention(q_torch, k_torch, v_torch,
        attn_mask=attn_mask, is_causal=is_causal, scale=softmax_scale)
    
    return output_torch


def varlen_fwd_ref(ctx, softmax_scale=None):
    seqlens_q = ctx["cu_seqlens_q"][1:]-ctx["cu_seqlens_q"][:-1]
    seqlens_k = ctx["cu_seqlens_k"][1:]-ctx["cu_seqlens_k"][:-1]

    def run():
        output_ref = []
        for i, (seqlen_q, seqlen_k) in enumerate(zip(seqlens_q, seqlens_k)):
            q_i = ctx["q"][i:i+1, :seqlen_q]
            k_i = ctx["k"][i:i+1, :seqlen_k]
            v_i = ctx["v"][i:i+1, :seqlen_k]

            out_i = xformer_attn(q_i, k_i, v_i, causal=ctx["causal"], softmax_scale=softmax_scale)

            output_ref.append(out_i.squeeze(0))
        output = torch.cat(output_ref, dim=0)
        return output
    return run

def varlen_fwd(ctx, variant="v1"):
    causal = ctx["causal"]
    window_size = (-1,-1)
    dropout_p = 0.0
    softcap = 0.0

    qu, ku, vu = ctx["q_unpad"], ctx["k_unpad"], ctx["v_unpad"]
    csq, csk, sq, sk = ctx["cu_seqlens_q"], ctx["cu_seqlens_k"], ctx["seqlen_q"], ctx["seqlen"]
    block_table = ctx.get("page_table", None)
    # sk = None #
    def run():
        if block_table is not None:
            k_paged, v_paged, seqused_k = ctx["k_paged"], ctx["v_paged"], ctx["seqused_k"]
            output = flash_attn_varlen_func(qu, k_paged, v_paged, sq, csq, sk, seqused_k=seqused_k, 
                                        variant=variant, block_table=block_table)
        else:
            output = flash_attn_varlen_func(qu, ku, vu, sq, csq, sk, cu_seqlens_k=csk, 
                                        variant=variant, block_table=block_table)
        return output
    return run

def prepare_ctx(batch_size, seqlen_q, seqlen, nheads, nheads_kv, headdim, headdim_v, 
                causal=False, page_size=None):
    dtype = torch.float16
    device = "cuda"
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device=device, dtype=dtype, requires_grad=False)
    k = torch.randn(batch_size, seqlen, nheads_kv, headdim, device=device, dtype=dtype, requires_grad=False)
    v = torch.randn(batch_size, seqlen, nheads_kv, headdim_v, device=device, dtype=dtype, requires_grad=False)
    q_unpad, k_unpad, v_unpad = [rearrange(x.detach(), "b s h d -> (b s) h d").requires_grad_(False) for x in [q,k,v]]
    cu_seqlens_q = torch.arange(batch_size+1, device=device, dtype=torch.int32)*seqlen_q
    cu_seqlens_k = torch.arange(batch_size+1, device=device, dtype=torch.int32)*seqlen
    seqused_k = torch.ones(batch_size, device=device, dtype=torch.int32)*seqlen
    max_blocks = (seqlen + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = sum((seqlen + BLOCK_SIZE - 1) // BLOCK_SIZE
                     for s in range(batch_size)) + 1
    page_table = None
    k_paged = v_paged = None
    if page_size is not None:
        assert seqlen % page_size == 0
        k_paged, v_paged = [rearrange(x, "b (n p) h d -> (b n) p h d", p=page_size) for x in [k, v]]
        page_table = rearrange(torch.arange(batch_size * seqlen // page_size, device=device, 
                                dtype=torch.int32), "(b s) -> b s", s=seqlen // page_size)
    ctx = dict(
        q=q, k=k, v=v, causal=causal,
        headdim=headdim, headdim_v=headdim_v, dtype=dtype,
        q_unpad=q_unpad, k_unpad=k_unpad, v_unpad=v_unpad,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqlen_q=seqlen_q, seqlen=seqlen, device=device,
        page_table=page_table, k_paged=k_paged, v_paged=v_paged, 
        seqused_k=seqused_k
    )

    return ctx


def bench_varlen_fwd(ctx):
    headdim, seqlen, causal = ctx["headdim"], ctx["seqlen"], ctx["causal"]
    fwd = varlen_fwd(ctx, variant="v1")
    fwd_v2 = varlen_fwd(ctx, variant="v2")
    ms = do_bench(fwd, warmup=5, rep=10)*1e-3
    cfg = (headdim, seqlen, causal)
    time_f[cfg, "flash_attn"] = ms
    ms = do_bench(fwd_v2, warmup=5, rep=10)*1e-3
    time_f[cfg, "flash_attn_v2"] = ms
    if ctx["page_table"] is None:
        fwd_ref = varlen_fwd_ref(ctx)
        ms = do_bench(fwd_ref, warmup=5, rep=10)*1e-3
        time_f[cfg, "xformer"] = ms


time_f = {}
BACKENDS = ["flash_attn", "flash_attn_v2", "xformer"]

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headdim", type=int, default=128)
    parser.add_argument("--page_size", type=int, default=None)
    parser.add_argument("--causal", action='store_true')
    parser.add_argument("--gqa", action='store_true')

    return parser.parse_args()

def main():
    args = parse_args()

    seqlens = [512, 1024, 2048, 4096, 8192, 16384]
    batch_size = 4
    nheads = nheads_kv = 16
    if args.gqa:
        nheads_kv = 4
    headdim = headdim_v = args.headdim
    causal = args.causal
    page_size = args.page_size
    for seqlen in seqlens:
        seqlen_q = seqlen
        ctx = prepare_ctx(batch_size, seqlen_q, seqlen, nheads, nheads_kv, 
                            headdim, headdim_v, causal, page_size)
        bench_varlen_fwd(ctx)
    
    col_label = "ms / TFLOPS"
    header = f"{'hdim':>9} {'seqlen':>6} {'causal':>6}"
    for b in BACKENDS:
        header += f" {b:>16}"
    print(f"\n{'=' * len(header)}")
    print(f".  forward({col_label})")
    print(f"{'=' * len(header)}")
    print(header)
    print("-" * len(header))
    configs = sorted(set(k[0] for k in time_f))
    for cfg in configs:
        headdim, seqlen, causal= cfg
        nbytes = bandwidth_fwd_bytes(
                batch_size,
                nheads,
                nheads_kv,
                seqlen_q,
                seqlen,
                headdim,
                headdim_v,
                dtype_bytes=2,
                has_qv=False,
                shared_kv=False,
            )
        nFLOPS = flops(
                batch_size,
                nheads,
                seqlen_q,
                seqlen,
                headdim,
                headdim_v,
                causal=causal,
                window_size=(None, None),
                has_qv=False,
            )
        hdim_str = str(headdim)
        row = f"{hdim_str:>9} {str(seqlen):>6} {str(causal):>6}"
        for b in BACKENDS:
            if b == "xformer" and page_size is not None:
                ms = 0
                tflops = 0
            else:
                t = time_f.get((cfg, b))
                ms = t*1e3
                tflops = nFLOPS / t * 1e-12
            cell = f"{ms:.3f}/{tflops:.1f}"
            row += f" {cell:>16}"
        print(row)
    


if __name__ == "__main__":
    sys.exit(main())
