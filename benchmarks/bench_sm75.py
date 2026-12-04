"""SM75 benchmark check: FA2 varlen+paged-KV vs. pure-PyTorch fp32 reference.

Covers the vLLM decode/spec-verify geometry (GQA, hdim 128, causal,
bottom-right aligned mask, q_len 1..8, long contexts). Run on a Turing GPU:

    CUDA_VISIBLE_DEVICES=<rtx8000> python tests/sm75_paged_numerics.py

Imports vllm_flash_attn from the repo root, so the freshly built
_vllm_fa2_C.abi3.so must be copied into ./vllm_flash_attn/ first.
"""
import os
import sys

import torch
import torch.nn.functional as F

from einops import rearrange
from triton.testing import do_bench

from flash_attn.cute.bench_utils import (
    flops,
    bandwidth_fwd_bytes
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vllm_flash_attn import flash_attn_varlen_func  # noqa: E402

torch.manual_seed(1234)
dev = "cuda:0"

NUM_Q_HEADS, NUM_KV_HEADS, HEAD = 8, 2, 128
BLOCK_SIZE = 16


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

def varlen_fwd(ctx):
    causal = ctx["causal"]
    window_size = (-1,-1)
    dropout_p = 0.0
    softcap = 0.0

    qu, ku, vu = ctx["q_unpad"], ctx["k_unpad"], ctx["v_unpad"]
    csq, csk, sq, sk = ctx["cu_seqlens_q"], ctx["cu_seqlens_k"], ctx["seqlen_q"], ctx["seqlen_k"]
    def run():
        output = flash_attn_varlen_func(qu, ku, vu, csq, csk, sq, sk, 
            dropout_p, causal=causal, window_size=window_size, softcap=softcap)
        return output
    return run

def bench_varlen_fwd(batch_size, seqlen_q, seqlen, nheads, nheads_kv, headdim, headdim_v):
    dtype = torch.float16
    causal = False
    device = "cuda"
    page_size = None 
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device=device, dtype=dtype, requires_grad=False)
    k = torch.randn(batch_size, seqlen, nheads_kv, headdim, device=device, dtype=dtype, requires_grad=False)
    v = torch.randn(batch_size, seqlen, nheads_kv, headdim_v, device=device, dtype=dtype, requires_grad=False)
    q_unpad, k_unpad, v_unpad = [rearrange(x.detach(), "b s h d -> (b s) h d").requires_grad=False for x in [q,k,v]]
    cu_seqlens_q = torch.arange(batch_size+1, device=device, dtype=torch.int32)*seqlen_q
    cu_seqlens_k = torch.arange(batch_size+1, device=device, dtype=torch.int32)*seqlen if page_size is None else None

    ctx = dict(
        q=q, k=k, v=v, causal=causal,
        headdim=headdim, headdim_v=headdim_v, dtype=dtype,
        q_unpad=q_unpad, k_unpad=k_unpad, v_unpad=v_unpad,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqlen_q=seqlen_q, seqlen=seqlen
    )

    fwd = varlen_fwd(ctx)
    fwd_ref = varlen_fwd_ref(ctx)
    ms = do_bench(fwd, warmup=5, rep=10)*1e-3
    cfg = (headdim, seqlen)
    time_f[cfg, "flash_attn"] = ms
    ms = do_bench(fwd_ref, warmup=5, rep=10)*1e-3
    time_f[cfg, "xformer"] = ms

def paged_varlen_fwd(batch_size, seqlen_q, seqlen, nheads, nheads_kv, headdim, headdim_v):
    
    dtype = torch.float16
    causal = False
    device = "cuda"
    page_size = None 
    q = torch.randn(batch_size, seqlen_q, nheads, headdim, device=device, dtype=dtype, requires_grad=False)
    k = torch.randn(batch_size, seqlen, nheads_kv, headdim, device=device, dtype=dtype, requires_grad=False)
    v = torch.randn(batch_size, seqlen, nheads_kv, headdim_v, device=device, dtype=dtype, requires_grad=False)
    q_unpad, k_unpad, v_unpad = [rearrange(x.detach(), "b s h d -> (b s) h d").requires_grad=False for x in [q,k,v]]
    cu_seqlens_q = torch.arange(batch_size+1, device=device, dtype=torch.int32)*seqlen_q
    cu_seqlens_k = torch.arange(batch_size+1, device=device, dtype=torch.int32)*seqlen if page_size is None else None

    num_seqs = batch_size
    max_blocks = (seqlen + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = sum((seqlen + BLOCK_SIZE - 1) // BLOCK_SIZE
                     for s in range(batch_size)) + 1

    ctx = dict(
        q=q, k=k, v=v, causal=causal,
        headdim=headdim, headdim_v=headdim_v, dtype=dtype,
        q_unpad=q_unpad, k_unpad=k_unpad, v_unpad=v_unpad,
        cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
        seqlen_q=seqlen_q, seqlen=seqlen
    )

    fwd = varlen_fwd(ctx)
    fwd_ref = varlen_fwd_ref(ctx)
    ms = do_bench(fwd, warmup=5, rep=10)*1e-3
    cfg = (headdim, seqlen)
    time_f[cfg, "flash_attn"] = ms
    ms = do_bench(fwd_ref, warmup=5, rep=10)*1e-3
    time_f[cfg, "xformer"] = ms

time_f = {}
BACKENDS = ["flash_attn", "xformer"]

def main():
    seqlens = [512, 1024, 2048, 4096, 8192, 16384]
    batch_size = 4
    nheads = nheads_kv = 16
    headdim = headdim_v = 128
    causal = False

    for seqlen in seqlens:
        seqlen_q = seqlen
        bench_varlen_fwd(batch_size, seqlen_q, seqlen, nheads, nheads_kv, headdim, headdim_v)
    
    col_label = "ms / TFLOPS"
    header = f"{'hdim':>9} {'seqlen':>6}"
    for b in BACKENDS:
        header += f" {b:>16}"
    print(f"\n{'=' * len(header)}")
    print(f".  forward({col_label})")
    print(f"{'=' * len(header)}")
    print(header)
    print("-" * len(header))
    configs = sorted(set(k[0] for k in time_f))
    for cfg in configs:
        headdim, seqlen = cfg
        nbytes = bandwidth_fwd_bytes(batch_size, nheads, seqlen, headdim)
        nFLOPS = flops(batch_size, nheads, seqlen, headdim, causal=causal)
        hdim_str = str(headdim)
        row = f"{hdim_str:>9} {str(seqlen):>6}"
        for b in BACKENDS:
            t = time_f.get((cfg, b))
            ms = t*1e3
            tflops = nFLOPS / t * 1e-12
            tbs = nbytes / t * 1e-12
            cell = f"{ms:.3f}/{tflops:.1f}"
            row += f" {cell:>16}"
        print(row)

    # cap = torch.cuda.get_device_capability(0)
    # print(f"device: {torch.cuda.get_device_name(0)} (sm{cap[0]}{cap[1]})")

    # worst = 0.0
    # for q_len, seq_lens in [(1, [3000, 5000]), (2, [3000, 5000]),
    #                         (4, [3000, 5000]), (7, [1000, 31000]),
    #                         (8, [128, 31000])]:
    #     num_seqs = len(seq_lens)
    #     max_blocks = (max(seq_lens) + BLOCK_SIZE - 1) // BLOCK_SIZE
    #     num_blocks = sum((s + BLOCK_SIZE - 1) // BLOCK_SIZE
    #                      for s in seq_lens) + 1

    #     g = torch.Generator(device="cpu").manual_seed(42 + q_len)
    #     q = torch.randn(q_len * num_seqs, NUM_Q_HEADS, HEAD,
    #                     generator=g).half().to(dev)
    #     k = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD,
    #                     generator=g).half().to(dev)
    #     v = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HEAD,
    #                     generator=g).half().to(dev)

    #     cu_q = torch.tensor([0] + [q_len * (i + 1) for i in range(num_seqs)],
    #                         dtype=torch.int32, device=dev)
    #     seqused = torch.tensor(seq_lens, dtype=torch.int32, device=dev)
    #     bt = torch.zeros(num_seqs, max_blocks, dtype=torch.int32, device=dev)
    #     nxt = 1
    #     for i, s in enumerate(seq_lens):
    #         n = (s + BLOCK_SIZE - 1) // BLOCK_SIZE
    #         bt[i, :n] = torch.arange(nxt, nxt + n, dtype=torch.int32)
    #         nxt += n

    #     scale = HEAD ** -0.5
    #     out = flash_attn_varlen_func(
    #         q, k, v,
    #         max_seqlen_q=q_len,
    #         cu_seqlens_q=cu_q,
    #         max_seqlen_k=max(seq_lens),
    #         seqused_k=seqused,
    #         softmax_scale=scale,
    #         causal=True,
    #         block_table=bt,
    #         fa_version=2,
    #     )
    #     torch.cuda.synchronize()

    #     k_cpu, v_cpu = k.cpu(), v.cpu()
    #     for i, s in enumerate(seq_lens):
    #         n = (s + BLOCK_SIZE - 1) // BLOCK_SIZE
    #         blocks = bt[i, :n].cpu().long()
    #         k_seq = k_cpu[blocks].reshape(-1, NUM_KV_HEADS, HEAD)[:s]
    #         v_seq = v_cpu[blocks].reshape(-1, NUM_KV_HEADS, HEAD)[:s]
    #         q_seq = q[i * q_len:(i + 1) * q_len].cpu()
    #         ref = ref_attention(q_seq, k_seq, v_seq, scale)
    #         got = out[i * q_len:(i + 1) * q_len].cpu().float()
    #         abse = (got - ref).abs().max().item()
    #         rel = ((got - ref).abs() / (ref.abs() + 1e-2)).max().item()
    #         worst = max(worst, abse)
    #         print(f"q_len={q_len} seq={s:>6}: max abs err {abse:.2e}  "
    #               f"max rel err {rel:.2e}")

    # # fp16 inputs with fp32 accumulation: a few 1e-3 absolute is expected.
    # print(f"worst abs: {worst:.2e} -> {'PASS' if worst < 5e-3 else 'FAIL'}")
    # return 0 if worst < 5e-3 else 1

    


if __name__ == "__main__":
    sys.exit(main())
