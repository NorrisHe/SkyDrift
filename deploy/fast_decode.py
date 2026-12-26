"""Fused MoE prefill/decode & GQA Flash-Decode for Qwen3-Omni (BF16 or W8A16 INT8)."""

import torch
import triton
import triton.language as tl
from transformers import StaticCache
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    apply_rotary_pos_emb,
)


@triton.jit
def _gemv(
    x,
    weights,
    experts,
    out,
    M: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    SHARED: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(experts + slot).to(tl.int64)
    rows = tl.program_id(0) * B + tl.arange(0, B)
    cols = tl.arange(0, triton.next_power_of_2(K))
    w = tl.load(
        weights + expert * M * K + rows[:, None] * K + cols[None, :],
        cols[None, :] < K,
        0.0,
    )
    v = tl.load(x + (0 if SHARED else slot * K) + cols, cols < K, 0.0)
    result = tl.sum(w.to(tl.float32) * v[None, :].to(tl.float32), axis=1)
    tl.store(out + slot * M + rows, result)


@triton.jit
def _gemv_int8(
    x,
    qweights,
    scales,
    experts,
    out,
    M: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    SHARED: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(experts + slot).to(tl.int64)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    w_base = qweights + expert * M * K + rows[:, None] * K
    x_base = x + (0 if SHARED else slot * K)
    acc = tl.zeros((BM,), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BK):
        cols = k0 + tl.arange(0, BK)
        mask = cols < K
        w = tl.load(w_base + cols[None, :], mask=mask[None, :], other=0).to(tl.float32)
        v = tl.load(x_base + cols, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(w * v[None, :], axis=1)
    sc = tl.load(scales + expert * M + rows).to(tl.float32)
    tl.store(out + slot * M + rows, (acc * sc).to(tl.bfloat16))


def project(x, weights, ids, shared):
    _, m, k = weights.shape
    out = x.new_empty((ids.numel(), m))
    _gemv[(m // 8, ids.numel())](x, weights, ids, out, m, k, 8, shared, num_warps=8)
    return out


def project_int8(x, qweights, scales, ids, shared):
    _, m, k = qweights.shape
    out = x.new_empty((ids.numel(), m))
    bk = 512 if k >= 1024 else 256
    _gemv_int8[(m // 16, ids.numel())](
        x, qweights, scales, ids, out, m, k, 16, bk, shared, num_warps=4
    )
    return out


def _quantize_rows(weight):
    w = weight.detach().float()
    scale = w.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = (
        torch.round(w / scale.unsqueeze(-1))
        .clamp(-127, 127)
        .to(torch.int8)
        .contiguous()
    )
    return q, scale.to(torch.bfloat16).contiguous()


@triton.jit
def _build_moe_blocks(
    counts,
    offsets,
    block_offsets,
    block_expert,
    block_start,
    block_len,
    BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0)
    c = tl.load(counts + e)
    if c == 0:
        return
    start = tl.load(offsets + e)
    b0 = tl.load(block_offsets + e)
    nb = (c + BLOCK_M - 1) // BLOCK_M
    for b in range(nb):
        off = b * BLOCK_M
        rem = c - off
        ln = tl.minimum(BLOCK_M, rem)
        tl.store(block_expert + b0 + b, e)
        tl.store(block_start + b0 + b, start + off)
        tl.store(block_len + b0 + b, ln)


@triton.jit
def _moe_grouped_gemm(
    A,
    B,
    B_s,
    C,
    perm,
    block_expert,
    block_start,
    block_len,
    total_blocks_ptr,
    N: tl.constexpr,
    K_dim: tl.constexpr,
    stride_am,
    stride_ak,
    stride_be,
    stride_bn,
    stride_bk,
    stride_se,
    stride_sn,
    stride_cm,
    stride_cn,
    DIV_K: tl.constexpr,
    IS_INT8: tl.constexpr,
    MUL_W: tl.constexpr,
    topk_weights,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.load(total_blocks_ptr)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    if pid >= num_pid_m * num_pid_n:
        return
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    e = tl.load(block_expert + pid_m).to(tl.int64)
    bstart = tl.load(block_start + pid_m)
    blen = tl.load(block_len + pid_m)

    offs_m = tl.arange(0, BLOCK_M)
    tmask = offs_m < blen
    tok = tl.load(perm + bstart + offs_m, mask=tmask, other=0).to(tl.int64)

    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    nmask = offs_bn < N
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)

    a_ptrs = A + (tok[:, None] // DIV_K) * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = (
        B + e * stride_be + offs_bn[None, :] * stride_bn + offs_k[:, None] * stride_bk
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(tl.cdiv(K_dim, BLOCK_K)):
        kmask = offs_k < (K_dim - k * BLOCK_K)
        a = tl.load(a_ptrs, mask=tmask[:, None] & kmask[None, :], other=0.0)
        if IS_INT8:
            b = tl.load(b_ptrs, mask=kmask[:, None] & nmask[None, :], other=0).to(
                tl.bfloat16
            )
        else:
            b = tl.load(b_ptrs, mask=kmask[:, None] & nmask[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if IS_INT8:
        sc = tl.load(
            B_s + e * stride_se + offs_bn * stride_sn, mask=nmask, other=0.0
        ).to(tl.float32)
        acc = acc * sc[None, :]
    if MUL_W:
        w = tl.load(topk_weights + tok, mask=tmask, other=0.0).to(tl.float32)
        acc = acc * w[:, None]

    c_ptrs = C + tok[:, None] * stride_cm + offs_bn[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=tmask[:, None] & nmask[None, :])


def _grouped_moe(x, ids, scores, w_gu, s_gu, w_dn, s_dn, act_fn, is_int8):
    t_len = x.size(0)
    if t_len == 0:
        return x.clone()
    num_experts, n_gu, h_dim = w_gu.shape
    i_dim = n_gu // 2
    top_k = ids.size(1)
    m_total = t_len * top_k
    bm, bn, bk = 32, 64, 64

    flat_e = ids.reshape(-1)
    sorted_e, perm = torch.sort(flat_e)
    counts = torch.bincount(sorted_e, minlength=num_experts).to(torch.int32)
    offsets = torch.zeros(num_experts, dtype=torch.int32, device=x.device)
    offsets[1:] = counts[:-1].cumsum(0)
    nblocks = (counts + bm - 1) // bm
    boff = torch.zeros(num_experts + 1, dtype=torch.int32, device=x.device)
    boff[1:] = nblocks.cumsum(0)
    total_blocks_ptr = boff[num_experts:]
    # Exact upper bound on total blocks avoids a GPU-to-CPU synchronization per layer.
    max_blocks = (m_total + bm - 1) // bm + num_experts

    block_expert = torch.empty(max_blocks, dtype=torch.int32, device=x.device)
    block_start = torch.empty(max_blocks, dtype=torch.int32, device=x.device)
    block_len = torch.empty(max_blocks, dtype=torch.int32, device=x.device)
    _build_moe_blocks[(num_experts,)](
        counts,
        offsets,
        boff,
        block_expert,
        block_start,
        block_len,
        BLOCK_M=bm,
    )

    inter = x.new_empty((m_total, n_gu))
    grid1 = (max_blocks * triton.cdiv(n_gu, bn),)
    _moe_grouped_gemm[grid1](
        x,
        w_gu,
        s_gu,
        inter,
        perm,
        block_expert,
        block_start,
        block_len,
        total_blocks_ptr,
        n_gu,
        h_dim,
        x.stride(0),
        x.stride(1),
        w_gu.stride(0),
        w_gu.stride(1),
        w_gu.stride(2),
        s_gu.stride(0),
        s_gu.stride(1),
        inter.stride(0),
        inter.stride(1),
        top_k,
        is_int8,
        False,
        scores,
        bm,
        bn,
        bk,
        8,
        num_warps=4,
        num_stages=3,
    )
    gate, up = inter.chunk(2, dim=-1)
    hidden = (act_fn(gate) * up).contiguous()
    out_k = x.new_empty((m_total, h_dim))
    flat_scores = scores.reshape(-1).contiguous()
    grid2 = (max_blocks * triton.cdiv(h_dim, bn),)
    _moe_grouped_gemm[grid2](
        hidden,
        w_dn,
        s_dn,
        out_k,
        perm,
        block_expert,
        block_start,
        block_len,
        total_blocks_ptr,
        h_dim,
        i_dim,
        hidden.stride(0),
        hidden.stride(1),
        w_dn.stride(0),
        w_dn.stride(1),
        w_dn.stride(2),
        s_dn.stride(0),
        s_dn.stride(1),
        out_k.stride(0),
        out_k.stride(1),
        1,
        is_int8,
        True,
        flat_scores,
        bm,
        bn,
        bk,
        8,
        num_warps=4,
        num_stages=3,
    )
    return out_k.view(t_len, top_k, h_dim).sum(dim=1)


@triton.jit
def _fused_gate_up_silu_bf16(
    x,
    w_gu,
    experts,
    hidden_out,
    I_dim: tl.constexpr,
    H_dim: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    slot = tl.program_id(1)
    expert = tl.load(experts + slot).to(tl.int64)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    w_base = w_gu + expert * (2 * I_dim) * H_dim
    g_base = w_base + rows[:, None] * H_dim
    u_base = w_base + (rows[:, None] + I_dim) * H_dim
    acc_g = tl.zeros((BM,), dtype=tl.float32)
    acc_u = tl.zeros((BM,), dtype=tl.float32)
    for k0 in tl.static_range(0, H_dim, BK):
        cols = k0 + tl.arange(0, BK)
        mask = cols < H_dim
        v = tl.load(x + cols, mask=mask, other=0.0).to(tl.float32)
        wg = tl.load(g_base + cols[None, :], mask=mask[None, :], other=0.0).to(
            tl.float32
        )
        wu = tl.load(u_base + cols[None, :], mask=mask[None, :], other=0.0).to(
            tl.float32
        )
        acc_g += tl.sum(wg * v[None, :], axis=1)
        acc_u += tl.sum(wu * v[None, :], axis=1)
    silu_g = acc_g * tl.sigmoid(acc_g)
    tl.store(hidden_out + slot * I_dim + rows, (silu_g * acc_u).to(tl.bfloat16))


@triton.jit
def _fused_down_reduce_bf16(
    hidden,
    w_dn,
    experts,
    scores,
    out,
    H_dim: tl.constexpr,
    I_dim: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    total = tl.zeros((BM,), dtype=tl.float32)
    for slot in tl.static_range(0, TOP_K):
        expert = tl.load(experts + slot).to(tl.int64)
        sc = tl.load(scores + slot).to(tl.float32)
        w_base = w_dn + expert * H_dim * I_dim + rows[:, None] * I_dim
        h_base = hidden + slot * I_dim
        acc = tl.zeros((BM,), dtype=tl.float32)
        for k0 in tl.static_range(0, I_dim, BK):
            cols = k0 + tl.arange(0, BK)
            mask = cols < I_dim
            v = tl.load(h_base + cols, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_base + cols[None, :], mask=mask[None, :], other=0.0).to(
                tl.float32
            )
            acc += tl.sum(w * v[None, :], axis=1)
        total += acc * sc
    tl.store(out + rows, total.to(tl.bfloat16))


def _install_bf16(model):
    device = next(model.parameters()).device
    dummy_scale = torch.empty((1, 1), device=device, dtype=torch.bfloat16)
    first_exp = model.layers[0].mlp.experts
    n_gu, h_dim = first_exp.gate_up_proj.shape[1], first_exp.gate_up_proj.shape[2]
    i_dim = n_gu // 2
    use_fused_silu = (
        i_dim % 8 == 0
        and h_dim % 8 == 0
        and getattr(model.config, "hidden_act", "") == "silu"
    )
    for layer in model.layers:
        experts = layer.mlp.experts

        def forward(
            x,
            ids,
            scores,
            experts=experts,
            dummy=dummy_scale,
            fused=use_fused_silu,
            i_dim=i_dim,
            h_dim=h_dim,
        ):
            if x.size(0) == 1:
                if fused:
                    top_k = ids.numel()
                    hid = x.new_empty((top_k, i_dim))
                    out = x.new_empty((1, h_dim))
                    _fused_gate_up_silu_bf16[(i_dim // 8, top_k)](
                        x,
                        experts.gate_up_proj,
                        ids,
                        hid,
                        i_dim,
                        h_dim,
                        8,
                        512,
                        num_warps=8,
                    )
                    _fused_down_reduce_bf16[(h_dim // 8,)](
                        hid,
                        experts.down_proj,
                        ids,
                        scores.reshape(-1),
                        out,
                        h_dim,
                        i_dim,
                        top_k,
                        8,
                        256,
                        num_warps=8,
                    )
                    return out
                gate, up = project(x, experts.gate_up_proj, ids, True).chunk(2, -1)
                hidden = experts.act_fn(gate) * up
                down = project(hidden, experts.down_proj, ids, False)
                return (down * scores.view(-1, 1)).sum(dim=0, keepdim=True)
            return _grouped_moe(
                x,
                ids,
                scores,
                experts.gate_up_proj,
                dummy,
                experts.down_proj,
                dummy,
                experts.act_fn,
                False,
            )

        experts.forward = forward


def _install_int8(model):
    for layer in model.layers:
        experts = layer.mlp.experts
        q_gu, s_gu = _quantize_rows(experts.gate_up_proj)
        q_dn, s_dn = _quantize_rows(experts.down_proj)
        del experts._parameters["gate_up_proj"]
        del experts._parameters["down_proj"]
        experts.register_buffer("q_gu", q_gu, persistent=False)
        experts.register_buffer("s_gu", s_gu, persistent=False)
        experts.register_buffer("q_dn", q_dn, persistent=False)
        experts.register_buffer("s_dn", s_dn, persistent=False)

        def forward(x, ids, scores, experts=experts):
            if x.size(0) == 1:
                gate, up = project_int8(x, experts.q_gu, experts.s_gu, ids, True).chunk(
                    2, -1
                )
                hidden = experts.act_fn(gate) * up
                down = project_int8(hidden, experts.q_dn, experts.s_dn, ids, False)
                return (down * scores.view(-1, 1)).sum(dim=0, keepdim=True)
            return _grouped_moe(
                x,
                ids,
                scores,
                experts.q_gu,
                experts.s_gu,
                experts.q_dn,
                experts.s_dn,
                experts.act_fn,
                True,
            )

        experts.forward = forward
    torch.cuda.empty_cache()


@triton.jit
def _gqa_splitk_stage1(
    Q,
    K,
    V,
    Out_part,
    LSE_part,
    SeqLen,
    scale,
    stride_qh,
    stride_kh,
    stride_kt,
    stride_vh,
    stride_vt,
    stride_oh,
    stride_os,
    stride_lh,
    stride_ls,
    GROUPS: tl.constexpr,
    HDIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NSPLITS: tl.constexpr,
):
    kv_h = tl.program_id(0)
    sp = tl.program_id(1)
    seq_len = tl.load(SeqLen)
    ntiles = (seq_len + BLOCK_T - 1) // BLOCK_T
    tiles_per_split = (ntiles + NSPLITS - 1) // NSPLITS
    t_start = sp * tiles_per_split * BLOCK_T
    t_end = tl.minimum(seq_len, (sp + 1) * tiles_per_split * BLOCK_T)

    offs_g = tl.arange(0, GROUPS)
    offs_d = tl.arange(0, HDIM)
    q_ptrs = Q + (kv_h * GROUPS + offs_g[:, None]) * stride_qh + offs_d[None, :]
    q = tl.load(q_ptrs).to(tl.float32) * scale

    m_i = tl.full((GROUPS,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((GROUPS,), dtype=tl.float32)
    acc = tl.zeros((GROUPS, HDIM), dtype=tl.float32)

    if t_start < t_end:
        k_base = K + kv_h * stride_kh
        v_base = V + kv_h * stride_vh
        t = t_start
        while t < t_end:
            offs_t = t + tl.arange(0, BLOCK_T)
            mask_t = offs_t < t_end
            k = tl.load(
                k_base + offs_t[:, None] * stride_kt + offs_d[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            scores = tl.dot(q, tl.trans(k), allow_tf32=False)
            scores = tl.where(mask_t[None, :], scores, float("-inf"))
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                v_base + offs_t[:, None] * stride_vt + offs_d[None, :],
                mask=mask_t[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha[:, None] + tl.dot(p, v, allow_tf32=False)
            m_i = m_new
            t += BLOCK_T

    lse = tl.where(l_i > 0.0, m_i + tl.log(l_i), float("-inf"))
    o_norm = tl.where(l_i[:, None] > 0.0, acc / l_i[:, None], 0.0)
    o_ptrs = (
        Out_part
        + (kv_h * GROUPS + offs_g[:, None]) * stride_oh
        + sp * stride_os
        + offs_d[None, :]
    )
    l_ptrs = LSE_part + (kv_h * GROUPS + offs_g) * stride_lh + sp * stride_ls
    tl.store(o_ptrs, o_norm)
    tl.store(l_ptrs, lse)


@triton.jit
def _gqa_splitk_stage2(
    Out_part,
    LSE_part,
    Out,
    stride_oh,
    stride_os,
    stride_lh,
    stride_ls,
    stride_fh,
    HDIM: tl.constexpr,
    NSPLITS: tl.constexpr,
):
    h = tl.program_id(0)
    offs_s = tl.arange(0, NSPLITS)
    offs_d = tl.arange(0, HDIM)
    lse = tl.load(LSE_part + h * stride_lh + offs_s * stride_ls)
    m = tl.max(lse, axis=0)
    w = tl.exp(lse - m)
    w = tl.where(lse == float("-inf"), 0.0, w)
    w = w / tl.sum(w, axis=0)
    part = tl.load(
        Out_part + h * stride_oh + offs_s[:, None] * stride_os + offs_d[None, :]
    )
    out = tl.sum(part * w[:, None], axis=0)
    tl.store(Out + h * stride_fh + offs_d, out.to(tl.bfloat16))


def _install_gqa_decode(model):
    cfg = model.config
    h_q = cfg.num_attention_heads
    h_kv = cfg.num_key_value_heads
    hdim = cfg.head_dim
    groups = h_q // h_kv
    nsplits = 16
    if h_q % h_kv or groups not in (4, 8, 16) or hdim not in (64, 128):
        return
    device = next(model.parameters()).device
    out_part = torch.empty((h_q, nsplits, hdim), device=device, dtype=torch.float32)
    lse_part = torch.empty((h_q, nsplits), device=device, dtype=torch.float32)
    out_buf = torch.empty((1, 1, h_q, hdim), device=device, dtype=torch.bfloat16)

    for layer in model.layers:
        attn = layer.self_attn
        original = attn.forward

        def forward(
            hidden_states,
            position_embeddings,
            attention_mask,
            past_key_values=None,
            attn=attn,
            original=original,
            **kwargs,
        ):
            if (
                hidden_states.shape[:2] != (1, 1)
                or not isinstance(past_key_values, StaticCache)
                or attn.training
            ):
                return original(
                    hidden_states,
                    position_embeddings,
                    attention_mask,
                    past_key_values=past_key_values,
                    **kwargs,
                )
            q = attn.q_norm(attn.q_proj(hidden_states).view(1, 1, h_q, hdim)).transpose(
                1, 2
            )
            k = attn.k_norm(
                attn.k_proj(hidden_states).view(1, 1, h_kv, hdim)
            ).transpose(1, 2)
            v = attn.v_proj(hidden_states).view(1, 1, h_kv, hdim).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_all, v_all = past_key_values.update(k, v, attn.layer_idx)
            seq_len = past_key_values.layers[attn.layer_idx].cumulative_length
            _gqa_splitk_stage1[(h_kv, nsplits)](
                q,
                k_all,
                v_all,
                out_part,
                lse_part,
                seq_len,
                attn.scaling,
                q.stride(1),
                k_all.stride(1),
                k_all.stride(2),
                v_all.stride(1),
                v_all.stride(2),
                out_part.stride(0),
                out_part.stride(1),
                lse_part.stride(0),
                lse_part.stride(1),
                GROUPS=groups,
                HDIM=hdim,
                BLOCK_T=64,
                NSPLITS=nsplits,
                num_warps=4,
            )
            _gqa_splitk_stage2[(h_q,)](
                out_part,
                lse_part,
                out_buf,
                out_part.stride(0),
                out_part.stride(1),
                lse_part.stride(0),
                lse_part.stride(1),
                out_buf.stride(2),
                HDIM=hdim,
                NSPLITS=nsplits,
                num_warps=4,
            )
            return attn.o_proj(out_buf.view(1, 1, h_q * hdim)), None

        attn.forward = forward


def install(model, *, int8=False):
    align = 16 if int8 else 8
    for layer in model.layers:
        for w in (layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj):
            if not w.is_contiguous() or w.shape[1] % align or w.dtype != torch.bfloat16:
                raise ValueError("Unsupported MoE weight layout")
    if int8:
        _install_int8(model)
    else:
        _install_bf16(model)
    _install_gqa_decode(model)


class GreedyGraph:
    """One serialized batch-one decode graph with a private fixed KV arena."""

    capacity = 4096

    def __init__(self, thinker):
        self.model = thinker
        self.host = torch.empty(1, 1, dtype=torch.long, pin_memory=True)
        self.copied = torch.cuda.Event()
        self.cache = StaticCache(
            config=thinker.model.config, max_cache_len=self.capacity
        )
        self.token = torch.zeros((1, 1), dtype=torch.long, device="cuda")
        self.pos = torch.zeros((4, 1, 1), dtype=torch.long, device="cuda")
        self.index = torch.arange(self.capacity, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)

    def step(self):
        hidden = self.model.model(
            input_ids=self.token,
            position_ids=self.pos,
            attention_mask=None,
            past_key_values=self.cache,
            use_cache=True,
        ).last_hidden_state
        self.token.copy_(self.model.lm_head(hidden).argmax(-1))
        self.pos.add_(1)

    def start(self, cache, first, positions, max_new_tokens=256):
        n = int(cache.get_seq_length())
        if n + max_new_tokens > self.capacity:
            raise ValueError("Prompt exceeds graph capacity")
        for src, dst in zip(cache.layers, self.cache.layers, strict=True):
            dst.keys[:, :, :n].copy_(src.keys)
            dst.values[:, :, :n].copy_(src.values)
            dst.cumulative_length.fill_(n)
        self.pos.copy_(positions[..., -1:] + 1)
        self.token.copy_(first)

    def decode(self, cache, first, positions, stop, eos, max_new_tokens=256):
        self.start(cache, first, positions, max_new_tokens=max_new_tokens)
        ids = []
        last_step = max_new_tokens - 1
        for i in range(max_new_tokens):
            # Queue one speculative step behind the copy. CPU JSON parsing
            # overlaps GPU execution, but only verified tokens are returned.
            self.host.copy_(self.token, non_blocking=True)
            self.copied.record()
            if i < last_step:
                self.graph.replay()
            self.copied.synchronize()
            token = self.host.item()
            ids.append(token)
            if token == eos or (stop is not None and stop.check(ids)) or i == last_step:
                break
        return torch.tensor([ids], device=first.device)
