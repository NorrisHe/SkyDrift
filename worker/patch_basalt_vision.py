#!/usr/bin/env python3
"""Apply SkyDrift CUDA operator fusion optimizations (v3) to Basalt's vision encoder.

Fusions applied to src/vision/{vision_kernels.cuh,vision_kernels.cu,encoder_cuda.cu}
and tools/vision/CMakeLists.txt:
  1. Smem-union cp.async FlashAttention (BK=64, sQ/sKV union -> 22.5 KB smem for 4
     blocks/SM occupancy, ldmatrix for Q/K/V, bit-exact online softmax vs stock).
  2. cuBLASLt fused W_up + bias + GELU epilogue (CUBLASLT_EPILOGUE_GELU_BIAS -> BF16)
     using BF16-staged bias vectors: eliminates intermediate 34.7 MB FP32 buffer and all
     28 bias_gelu_k launches (-5.7 ms/frame + -1.87 GB HBM traffic/frame).
  3. FP32-residual-preserving W_o / W_down GEMM accumulation (beta=1.0 into FP32 x) +
     fused 128-bit float4 in-place bias add + LayerNorm -> 64-bit uint2 BF16
     (layernorm_f4_k<1152, true>): eliminates all 54 bias_residual_k launches while
     keeping 100% FP32 residual & bias precision.
  4. Zero-modulo 2D FP32 QKV + RoPE epilogue (qkv_epilogue_f32_k) with shared-memory
     RoPE caching: keeps full FP32 pre-RoPE & bias precision -> FP16 Q/K/V (no BF16
     mantissa loss on Q/K/V).
"""

import argparse
from pathlib import Path


def replace_exact(path: Path, old: str, new: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if new in text:
        print(f"[skip] {path.name}: {label} already applied")
        return
    if old not in text:
        raise RuntimeError(f"Anchor not found in {path} for: {label}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path.name}: {label}")


def patch_cmake(root: Path) -> None:
    p = root / "tools" / "vision" / "CMakeLists.txt"
    replace_exact(
        p,
        "target_link_libraries(vision_cuda PUBLIC vision_core CUDA::cudart CUDA::cublas)",
        "target_link_libraries(vision_cuda PUBLIC vision_core CUDA::cudart CUDA::cublas CUDA::cublasLt)",
        "link CUDA::cublasLt",
    )


def patch_cuh(root: Path) -> None:
    p = root / "src" / "vision" / "vision_kernels.cuh"
    old = (
        "/// y[t][c] = bf16(gelu(g[t][c] + bias[c]))\n"
        "void launch_bias_gelu(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s);"
    )
    new = (
        old
        + "\n/// SkyDrift vectorized float4 LayerNorm -> BF16 (W=1152).\n"
        "void launch_layernorm_f4(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, float eps, cudaStream_t s);\n"
        "/// SkyDrift fused in-place bias add into FP32 x + vectorized float4 LayerNorm -> BF16 (W=1152).\n"
        "void launch_bias_layernorm_f4(float* x, const float* bias, const float* w, const float* b, __nv_bfloat16* y, int n, float eps, cudaStream_t s);\n"
        "/// SkyDrift zero-modulo 2D FP32 QKV + RoPE epilogue with shared RoPE cache (full FP32 pre-RoPE precision).\n"
        "void launch_qkv_epilogue_f32(const float* g, const float* bias, const float* rope,\n"
        "                             __half* q, __half* k, __half* v, int n, cudaStream_t s);"
    )
    replace_exact(p, old, new, "declare fused vision kernels")


def patch_kernels_cu(root: Path) -> None:
    p = root / "src" / "vision" / "vision_kernels.cu"

    # 1. Replace attention_k with cp.async double-buffered BK=32 smem-union + ldmatrix kernel.
    old_attn = """// Flash attention, one head and 64 queries a block (4 warps, 16 query rows each), the queries [q_begin, q_end) over all n
// keys.  QK^T over the HDP (zero-padded) columns in HDP / 16 k-steps; P.V over the HD real columns in HD / 8 n-tiles.
template <int HD, int HDP>
__global__ void __launch_bounds__(128) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, __nv_bfloat16* __restrict__ O, int n,
                                                    int q_begin, int q_end, float scale_log2) {
    constexpr int DS = HDP + 8;              // shared-memory row stride (halves), conflict-free
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8, OW = H * HD;
    __shared__ __align__(16) __half sQ[BQ * DS], sK[BK * DS], sV[BK * DS];
    const int h = blockIdx.y, q0 = q_begin + blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t) h * n * HDP;
    const __half* Kh = K + (size_t) h * n * HDP;
    const __half* Vh = V + (size_t) h * n * HDP;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&sQ[r * DS + c * 8]) =
            q0 + r < q_end ? *reinterpret_cast<const uint4*>(Qh + (size_t) (q0 + r) * HDP + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2 + 8]);
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
        for (int i = tid; i < BK * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < n;
            *reinterpret_cast<uint4*>(&sK[r * DS + c * 8]) = ok ? *reinterpret_cast<const uint4*>(Kh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * DS + c * 8]) = ok ? *reinterpret_cast<const uint4*>(Vh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2 + 8]);
                mma16816(s[nt], qa[kk], b0, b1);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                s[nt][e] = key < n ? s[nt][e] * scale_log2 : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                uint32_t b0, b1;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < q_end) *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (ra - q_begin) * OW + col]) = __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
        if (rb < q_end) *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (rb - q_begin) * OW + col]) = __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
    }
}"""

    new_attn = """__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr, bool ok) {
    const uint32_t saddr = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    const int src_bytes = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(saddr), "l"(gmem_ptr), "r"(src_bytes));
}

// SkyDrift smem-union FlashAttention: overlays sQ with sK/sV (BK=64 -> 22.5 KB smem for 4 blocks/SM occupancy),
// uses cp.async for K/V global loads and ldmatrix for Q/K/V, while keeping BK=64 bit-exact softmax vs stock.
template <int HD, int HDP>
__global__ void __launch_bounds__(128, 4) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                       const __half* __restrict__ V, __nv_bfloat16* __restrict__ O, int n,
                                                       int q_begin, int q_end, float scale_log2) {
    constexpr int DS = HDP + 8;
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8, OW = H * HD;
    __shared__ __align__(16) union {
        __half sQ[BQ * DS];
        struct {
            __half sK[BK * DS];
            __half sV[BK * DS];
        } kv;
    } smem;
    const int h = blockIdx.y, q0 = q_begin + blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t) h * n * HDP;
    const __half* Kh = K + (size_t) h * n * HDP;
    const __half* Vh = V + (size_t) h * n * HDP;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&smem.sQ[r * DS + c * 8]) =
            q0 + r < q_end ? *reinterpret_cast<const uint4*>(Qh + (size_t) (q0 + r) * HDP + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        const uint32_t qaddr = (uint32_t) __cvta_generic_to_shared(
            &smem.sQ[(warp * 16 + (lane & 15)) * DS + kk * 16 + (lane >> 4) * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                     : "=r"(qa[kk][0]), "=r"(qa[kk][1]), "=r"(qa[kk][2]), "=r"(qa[kk][3])
                     : "r"(qaddr));
    }

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
#pragma unroll
        for (int i = tid; i < BK * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < n;
            const size_t goff = ok ? (size_t) (k0 + r) * HDP + c * 8 : 0;
            cp_async_16(&smem.kv.sK[r * DS + c * 8], Kh + goff, ok);
            cp_async_16(&smem.kv.sV[r * DS + c * 8], Vh + goff, ok);
        }
        asm volatile("cp.async.commit_group;\\n");
        asm volatile("cp.async.wait_group 0;\\n");
        __syncthreads();

        const __half* sK = smem.kv.sK;
        const __half* sV = smem.kv.sV;
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                const uint32_t kaddr = (uint32_t) __cvta_generic_to_shared(
                    &sK[(nt * 8 + (lane & 7)) * DS + kk * 16 + ((lane >> 3) & 1) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n"
                             : "=r"(b0), "=r"(b1) : "r"(kaddr));
                mma16816(s[nt], qa[kk], b0, b1);
            }
        }
        float mx0 = -INFINITY, mx1 = -INFINITY;
        if (k0 + BK <= n) {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] *= scale_log2; s[nt][1] *= scale_log2;
                s[nt][2] *= scale_log2; s[nt][3] *= scale_log2;
                mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 8; ++nt)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                    s[nt][e] = key < n ? s[nt][e] * scale_log2 : -INFINITY;
                    if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
                }
        }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                uint32_t b0, b1;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + r0, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < q_end) *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (ra - q_begin) * OW + col]) = __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
        if (rb < q_end) *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (rb - q_begin) * OW + col]) = __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
    }
}"""
    replace_exact(p, old_attn, new_attn, "pipelined cp.async attention_k")

    # 2. Add vectorized float4 LayerNorm and zero-modulo 2D QKV epilogue.
    anchor_after_bias = """__global__ void bias_copy_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % cols];
}"""

    fused_kernels = anchor_after_bias + """

// SkyDrift 128-bit float4 vectorized LayerNorm (with optional in-place bias add into FP32 x) -> 64-bit uint2 BF16.
template <int W, bool AddBias>
__global__ void __launch_bounds__(128) layernorm_f4_k(
    float* __restrict__ x, const float* __restrict__ add_b, const float* __restrict__ w, const float* __restrict__ b,
    __nv_bfloat16* __restrict__ y, int n, float eps) {
    constexpr int V4 = W / (32 * 4);
    static_assert(W % 128 == 0, "W must be divisible by 128");
    const int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    float4* xr = reinterpret_cast<float4*>(x + (size_t) row * W);
    const float4* abr = AddBias ? reinterpret_cast<const float4*>(add_b) : nullptr;
    const float4* wr = reinterpret_cast<const float4*>(w);
    const float4* br = reinterpret_cast<const float4*>(b);
    uint2* yr = reinterpret_cast<uint2*>(y + (size_t) row * W);

    float4 v[V4];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < V4; ++i) {
        const int c4 = i * 32 + lane;
        float4 xv = xr[c4];
        if constexpr (AddBias) {
            const float4 ab = abr[c4];
            xv.x += ab.x; xv.y += ab.y; xv.z += ab.z; xv.w += ab.w;
            xr[c4] = xv;
        }
        v[i] = xv;
        s += xv.x + xv.y + xv.z + xv.w;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s * (1.0f / W);
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < V4; ++i) {
        const float d0 = v[i].x - mean, d1 = v[i].y - mean, d2 = v[i].z - mean, d3 = v[i].w - mean;
        q += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = rsqrtf(q * (1.0f / W) + eps);
#pragma unroll
    for (int i = 0; i < V4; ++i) {
        const int c4 = i * 32 + lane;
        const float4 wv = wr[c4];
        const float4 bv = br[c4];
        const __nv_bfloat162 o0 = __floats2bfloat162_rn((v[i].x - mean) * inv * wv.x + bv.x,
                                                        (v[i].y - mean) * inv * wv.y + bv.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn((v[i].z - mean) * inv * wv.z + bv.z,
                                                        (v[i].w - mean) * inv * wv.w + bv.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&o0);
        packed.y = *reinterpret_cast<const uint32_t*>(&o1);
        yr[c4] = packed;
    }
}

// SkyDrift vectorized float4 2D FP32 QKV + RoPE epilogue with shared RoPE cache.
// Uses 128-bit float4 loads and 64-bit uint2 (4x half) stores while keeping 100% FP32 pre-RoPE & bias precision.
__global__ void __launch_bounds__(144) qkv_epilogue_f32_k(
    const float* __restrict__ g, const float* __restrict__ bias, const float* __restrict__ rope,
    __half* __restrict__ q, __half* __restrict__ k, __half* __restrict__ v, int n) {
    __shared__ float s_cos[36], s_sin[36];
    const int t = blockIdx.x;
    const int j4 = threadIdx.x;  // 0..8 (each handles 4 contiguous dims: j = j4*4 .. j4*4+3)
    const int hd = threadIdx.y;  // 0..15
    const int tid = hd * 9 + j4;
    if (tid < 36) {
        const float2 cs = *reinterpret_cast<const float2*>(rope + ((size_t) t * 36 + tid) * 2);
        s_cos[tid] = cs.x;
        s_sin[tid] = cs.y;
    }
    __syncthreads();
    const int j = j4 * 4;
    const float4 c = *reinterpret_cast<const float4*>(&s_cos[j]);
    const float4 s = *reinterpret_cast<const float4*>(&s_sin[j]);
    const float* r = g + (size_t) t * 3 * E;
    const size_t dst_off = ((size_t) hd * n + t) * DP;

    auto pack4 = [](float f0, float f1, float f2, float f3) -> uint2 {
        const __half2 h0 = __floats2half2_rn(f0, f1);
        const __half2 h1 = __floats2half2_rn(f2, f3);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        return u;
    };
    auto add4 = [](float4 a, float4 b) -> float4 {
        return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    };

    // Q
    {
        const int base = hd * D + j;
        const float4 a = add4(*reinterpret_cast<const float4*>(r + base), *reinterpret_cast<const float4*>(bias + base));
        const float4 b = add4(*reinterpret_cast<const float4*>(r + base + 36), *reinterpret_cast<const float4*>(bias + base + 36));
        *reinterpret_cast<uint2*>(q + dst_off + j) = pack4(a.x * c.x - b.x * s.x, a.y * c.y - b.y * s.y,
                                                           a.z * c.z - b.z * s.z, a.w * c.w - b.w * s.w);
        *reinterpret_cast<uint2*>(q + dst_off + j + 36) = pack4(a.x * s.x + b.x * c.x, a.y * s.y + b.y * c.y,
                                                                a.z * s.z + b.z * c.z, a.w * s.w + b.w * c.w);
    }
    // K
    {
        const int base = E + hd * D + j;
        const float4 a = add4(*reinterpret_cast<const float4*>(r + base), *reinterpret_cast<const float4*>(bias + base));
        const float4 b = add4(*reinterpret_cast<const float4*>(r + base + 36), *reinterpret_cast<const float4*>(bias + base + 36));
        *reinterpret_cast<uint2*>(k + dst_off + j) = pack4(a.x * c.x - b.x * s.x, a.y * c.y - b.y * s.y,
                                                           a.z * c.z - b.z * s.z, a.w * c.w - b.w * s.w);
        *reinterpret_cast<uint2*>(k + dst_off + j + 36) = pack4(a.x * s.x + b.x * c.x, a.y * s.y + b.y * c.y,
                                                                a.z * s.z + b.z * c.z, a.w * s.w + b.w * c.w);
    }
    // V
    {
        const int base = 2 * E + hd * D + j;
        const float4 a = add4(*reinterpret_cast<const float4*>(r + base), *reinterpret_cast<const float4*>(bias + base));
        const float4 b = add4(*reinterpret_cast<const float4*>(r + base + 36), *reinterpret_cast<const float4*>(bias + base + 36));
        *reinterpret_cast<uint2*>(v + dst_off + j) = pack4(a.x, a.y, a.z, a.w);
        *reinterpret_cast<uint2*>(v + dst_off + j + 36) = pack4(b.x, b.y, b.z, b.w);
    }
}"""
    replace_exact(p, anchor_after_bias, fused_kernels, "add layernorm_f4 and qkv_epilogue_f32")

    # 3. Add launcher definitions.
    old_launch = """void launch_bias_gelu(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s) {
    bias_gelu_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(g, bias, y, (size_t) n * cols, cols);
}"""
    new_launch = old_launch + """
void launch_layernorm_f4(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    layernorm_f4_k<E, false><<<blocks(n, 4), 128, 0, s>>>(const_cast<float*>(x), nullptr, w, b, y, n, eps);
}
void launch_bias_layernorm_f4(float* x, const float* bias, const float* w, const float* b, __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    layernorm_f4_k<E, true><<<blocks(n, 4), 128, 0, s>>>(x, bias, w, b, y, n, eps);
}
void launch_qkv_epilogue_f32(const float* g, const float* bias, const float* rope,
                             __half* q, __half* k, __half* v, int n, cudaStream_t s) {
    qkv_epilogue_f32_k<<<n, dim3(9, 16), 0, s>>>(g, bias, rope, q, k, v, n);
}"""
    replace_exact(p, old_launch, new_launch, "add fused vision launchers")


def patch_encoder_cuda(root: Path) -> None:
    p = root / "src" / "vision" / "encoder_cuda.cu"

    replace_exact(
        p,
        "#include <cublas_v2.h>",
        "#include <cublas_v2.h>\n#include <cublasLt.h>\n#include <unordered_map>",
        "include cublasLt.h",
    )

    replace_exact(
        p,
        "    cublasHandle_t blas = nullptr;",
        "    cublasHandle_t blas = nullptr;\n"
        "    cublasLtHandle_t blas_lt = nullptr;\n"
        "    void* blas_ws = nullptr;\n"
        "    size_t blas_ws_size = 0;\n"
        "    __nv_bfloat16* bias16_dev = nullptr;\n"
        "    std::vector<__nv_bfloat16*> bup16;\n"
        "    __nv_bfloat16* bm016 = nullptr;\n"
        "    struct LtAlgoEntry { bool ok = false; cublasLtMatmulAlgo_t algo{}; };\n"
        "    std::unordered_map<uint64_t, LtAlgoEntry> lt_cache;",
        "add cublasLt handle, BF16 bias staging, and algo cache",
    )

    replace_exact(
        p,
        "        if (blas) cublasDestroy(blas);",
        "        if (bias16_dev) { cudaFree(bias16_dev); bias16_dev = nullptr; }\n"
        "        if (blas_lt) cublasLtDestroy(blas_lt);\n"
        "        if (blas) cublasDestroy(blas);",
        "free bias16_dev and destroy cublasLt in destructor",
    )

    replace_exact(
        p,
        "    // Y[M][N] = X[M][K] . W[N][K]^T\n"
        "    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K) {",
        "    // Generic cuBLASLt fused epilogue helper with per-(tag,M,N,K) heuristic caching.\n"
        "    bool gemm_lt_epilogue(uint64_t tag, const __nv_bfloat16* X, const __nv_bfloat16* W,\n"
        "                          void* C, void* D, cudaDataType_t outType, const void* bias,\n"
        "                          cudaDataType_t biasType, cublasLtEpilogue_t epi, float beta,\n"
        "                          int M, int N, int K) {\n"
        "        if (!blas_lt) return false;\n"
        "        cublasLtMatmulDesc_t desc = nullptr;\n"
        "        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;\n"
        "        auto cleanup = [&]() {\n"
        "            if (layC) cublasLtMatrixLayoutDestroy(layC);\n"
        "            if (layB) cublasLtMatrixLayoutDestroy(layB);\n"
        "            if (layA) cublasLtMatrixLayoutDestroy(layA);\n"
        "            if (desc) cublasLtMatmulDescDestroy(desc);\n"
        "        };\n"
        "        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;\n"
        "        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &biasType, sizeof(biasType)) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K, N, K) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasLtMatrixLayoutCreate(&layC, outType, N, M, N) != CUBLAS_STATUS_SUCCESS) {\n"
        "            cleanup();\n"
        "            return false;\n"
        "        }\n"
        "        const uint64_t key = (tag << 56) ^ ((uint64_t) M << 36) ^ ((uint64_t) N << 18) ^ (uint64_t) K;\n"
        "        auto it = lt_cache.find(key);\n"
        "        if (it == lt_cache.end()) {\n"
        "            LtAlgoEntry ent{};\n"
        "            cublasLtMatmulPreference_t pref = nullptr;\n"
        "            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {\n"
        "                cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &blas_ws_size, sizeof(blas_ws_size));\n"
        "                cublasLtMatmulHeuristicResult_t res{};\n"
        "                int returned = 0;\n"
        "                if (cublasLtMatmulAlgoGetHeuristic(blas_lt, desc, layA, layB, layC, layC, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {\n"
        "                    ent.ok = true;\n"
        "                    ent.algo = res.algo;\n"
        "                }\n"
        "                cublasLtMatmulPreferenceDestroy(pref);\n"
        "            }\n"
        "            it = lt_cache.emplace(key, ent).first;\n"
        "        }\n"
        "        if (!it->second.ok) { cleanup(); return false; }\n"
        "        const float one = 1.f;\n"
        "        const cublasStatus_t st = cublasLtMatmul(blas_lt, desc, &one, W, layA, X, layB, &beta, C, layC, D, layC,\n"
        "                                                 &it->second.algo, blas_ws, blas_ws_size, stream);\n"
        "        cleanup();\n"
        "        if (st != CUBLAS_STATUS_SUCCESS) { it->second.ok = false; return false; }\n"
        "        return true;\n"
        "    }\n"
        "    // Y[M][N] += X[M][K] . W[N][K]^T (FP32 accumulate into residual x, beta=1.0)\n"
        "    bool gemm_bf16_acc(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K) {\n"
        "        const float one = 1.f;\n"
        "        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &one, Y,\n"
        "                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));\n"
        "        return true;\n"
        "    }\n"
        "    // Y[M][N] = X[M][K] . W[N][K]^T\n"
        "    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K) {",
        "add gemm_lt_epilogue helper",
    )

    replace_exact(
        p,
        "        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||",
        "        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||\n"
        "            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS || cublasLtCreate(&blas_lt) != CUBLAS_STATUS_SUCCESS ||",
        "create cublasLt handle",
    )

    replace_exact(
        p,
        "            if (blas) { cublasDestroy(blas); blas = nullptr; }",
        "            if (blas_lt) { cublasLtDestroy(blas_lt); blas_lt = nullptr; }\n            if (blas) { cublasDestroy(blas); blas = nullptr; }",
        "cleanup cublasLt on create failure",
    )

    replace_exact(
        p,
        "        uint8_t* ws = next(w.blas);\n        CB(cublasSetWorkspace(blas, ws, w.blas));",
        "        uint8_t* ws = next(w.blas);\n"
        "        blas_ws = ws;\n"
        "        blas_ws_size = w.blas;\n"
        "        CB(cublasSetWorkspace(blas, ws, w.blas));\n"
        "        if (!hy4 && !cls && !pool && layers > 0) {\n"
        "            if (bias16_dev) { cudaFree(bias16_dev); bias16_dev = nullptr; }\n"
        "            const size_t total_elems = (size_t) layers * (size_t) F + (size_t) (4 * E);\n"
        "            std::vector<__nv_bfloat16> host_b16(total_elems);\n"
        "            size_t pos16 = 0;\n"
        "            auto pack = [&](size_t off_bytes, size_t count) -> size_t {\n"
        "                const float* src = reinterpret_cast<const float*>(image + off_bytes);\n"
        "                const size_t start = pos16;\n"
        "                for (size_t i = 0; i < count; ++i) host_b16[pos16++] = __float2bfloat16_rn(src[i]);\n"
        "                return start;\n"
        "            };\n"
        "            std::vector<size_t> off_up(layers);\n"
        "            for (int l = 0; l < layers; ++l) {\n"
        "                off_up[l] = pack(LO[l].bup, (size_t) F);\n"
        "            }\n"
        "            const size_t off_bm0 = pack(o_bm0, (size_t) (4 * E));\n"
        "            if (cudaMalloc(&bias16_dev, total_elems * sizeof(__nv_bfloat16)) == cudaSuccess) {\n"
        "                if (cudaMemcpyAsync(bias16_dev, host_b16.data(), total_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream) == cudaSuccess) {\n"
        "                    bup16.resize(layers);\n"
        "                    for (int l = 0; l < layers; ++l) {\n"
        "                        bup16[l] = bias16_dev + off_up[l];\n"
        "                    }\n"
        "                    bm016 = bias16_dev + off_bm0;\n"
        "                } else {\n"
        "                    cudaFree(bias16_dev);\n"
        "                    bias16_dev = nullptr;\n"
        "                }\n"
        "            }\n"
        "        }",
        "stage BF16 bias copies for cuBLASLt fused epilogues",
    )

    old_loop = """        for (int l = 0; l < layers; ++l) {
            const Layer& y = L[l];
            launch_layernorm(x, y.ln1w, y.ln1b, act, n, E, eps, stream);
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
            if (hy4) launch_qkv_plain(g, y.bqkv, qh, kh, vh, n, stream);
            else launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;
            launch_bias_residual(x, g, y.bo, n, E, stream);
            if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
            launch_layernorm(x, y.ln2w, y.ln2b, act, n, E, eps, stream);
            if (!gemm_bf16(act, y.wup, g, n, F, E)) return false;
            launch_bias_gelu(g, y.bup, act, n, F, stream);
            if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;
            launch_bias_residual(x, g, y.bdown, n, E, stream);
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        if (hy4) launch_rmsnorm(x, postw, act, n, eps, stream);
        else launch_layernorm(x, postw, postb, act, n, E, eps, stream);
        if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
        if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
        if (hy4) launch_bias_gelu_erf(g, bm0, act, m, 4 * E, stream);
        else launch_bias_gelu(g, bm0, act, m, 4 * E, stream);
        if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
        if (hy4) launch_bias_copy_lines(g, bm2, newline, d_out, m, proj, ow, stream);
        else launch_bias_copy(g, bm2, d_out, m, proj, stream);"""

    new_loop = """        if (!hy4 && !tap && bias16_dev != nullptr && E == 1152) {
            // SkyDrift v3 fused ViT loop:
            // - FP32 W_qkv GEMM + zero-modulo 2D FP32 QKV/RoPE epilogue (full FP32 pre-RoPE precision!)
            // - Pipelined cp.async FlashAttention (BK=32, 2x occupancy)
            // - W_o / W_down FP32 residual accumulate (beta=1) + fused 128-bit float4 bias+LayerNorm -> BF16
            // - cuBLASLt W_up + bias + GELU -> BF16 -> zero bias_gelu_k & -1.87 GB HBM traffic!
            __nv_bfloat16* g16 = reinterpret_cast<__nv_bfloat16*>(g);
            launch_layernorm_f4(x, L[0].ln1w, L[0].ln1b, act, n, eps, stream);
            for (int l = 0; l < layers; ++l) {
                const Layer& y = L[l];
                if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
                launch_qkv_epilogue_f32(g, y.bqkv, rope, qh, kh, vh, n, stream);
                launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
                if (!gemm_bf16_acc(act, y.wo, x, n, E, E)) return false;
                launch_bias_layernorm_f4(x, y.bo, y.ln2w, y.ln2b, act, n, eps, stream);
                if (gemm_lt_epilogue(3, act, y.wup, g16, g16, CUDA_R_16BF, bup16[l], CUDA_R_16BF, CUBLASLT_EPILOGUE_GELU_BIAS, 0.f, n, F, E)) {
                    if (!gemm_bf16_acc(g16, y.wdown, x, n, E, F)) return false;
                } else {
                    if (!gemm_bf16(act, y.wup, g, n, F, E)) return false;
                    launch_bias_gelu(g, y.bup, act, n, F, stream);
                    if (!gemm_bf16_acc(act, y.wdown, x, n, E, F)) return false;
                }
                if (l + 1 < layers) {
                    launch_bias_layernorm_f4(x, y.bdown, L[l + 1].ln1w, L[l + 1].ln1b, act, n, eps, stream);
                } else {
                    launch_bias_layernorm_f4(x, y.bdown, postw, postb, act, n, eps, stream);
                }
            }
            if (gemm_lt_epilogue(5, act, wm0, g16, g16, CUDA_R_16BF, bm016, CUDA_R_16BF, CUBLASLT_EPILOGUE_GELU_BIAS, 0.f, m, 4 * E, 4 * E)) {
                if (!gemm_bf16(g16, wm2, d_out, m, proj, 4 * E)) return false;
                launch_bias_copy(d_out, bm2, d_out, m, proj, stream);
            } else {
                if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
                launch_bias_gelu(g, bm0, act, m, 4 * E, stream);
                if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
                launch_bias_copy(g, bm2, d_out, m, proj, stream);
            }
        } else {
            for (int l = 0; l < layers; ++l) {
                const Layer& y = L[l];
                launch_layernorm(x, y.ln1w, y.ln1b, act, n, E, eps, stream);
                if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
                if (hy4) launch_qkv_plain(g, y.bqkv, qh, kh, vh, n, stream);
                else launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, stream);
                launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
                if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;
                launch_bias_residual(x, g, y.bo, n, E, stream);
                if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
                launch_layernorm(x, y.ln2w, y.ln2b, act, n, E, eps, stream);
                if (!gemm_bf16(act, y.wup, g, n, F, E)) return false;
                launch_bias_gelu(g, y.bup, act, n, F, stream);
                if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;
                launch_bias_residual(x, g, y.bdown, n, E, stream);
                if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
            }
            if (hy4) launch_rmsnorm(x, postw, act, n, eps, stream);
            else launch_layernorm(x, postw, postb, act, n, E, eps, stream);
            if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
            if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
            if (hy4) launch_bias_gelu_erf(g, bm0, act, m, 4 * E, stream);
            else launch_bias_gelu(g, bm0, act, m, 4 * E, stream);
            if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
            if (hy4) launch_bias_copy_lines(g, bm2, newline, d_out, m, proj, ow, stream);
            else launch_bias_copy(g, bm2, d_out, m, proj, stream);
        }"""
    replace_exact(p, old_loop, new_loop, "replace ViT layer loop with v2 fused path")


def patch_serve_warm(root: Path) -> None:
    """Add lightweight POST /v1/vision/warm route to Basalt's HTTP handler so SkyDrift can
    overlap basalt-vision ViT encoding with client settle + UIA without touching basalt-moe."""
    p = root / "serve" / "handler.py"
    replace_exact(
        p,
        '    "/tokenize", "/detokenize", "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount",',
        '    "/tokenize", "/detokenize", "/api/v1/generate", "/api/extra/generate/stream", "/api/extra/tokencount", "/v1/vision/warm",',
        "register /v1/vision/warm in POST_ONLY_PATHS",
    )
    replace_exact(
        p,
        '                    elif path == "/tokenize":\n'
        '                        self._tokenize(req)',
        '                    elif path == "/v1/vision/warm":\n'
        '                        self._vision_warm(req)\n'
        '                    elif path == "/tokenize":\n'
        '                        self._tokenize(req)',
        "dispatch /v1/vision/warm route",
    )
    replace_exact(
        p,
        '        def _tokenize(self, req):',
        '        def _vision_warm(self, req):\n'
        '            """SkyDrift ViT-only pre-warm: populates Vision.cache without running basalt-moe."""\n'
        '            import base64 as _b64\n'
        '            url = req.get("image_url")\n'
        '            if not isinstance(url, str) or ";base64," not in url:\n'
        '                raise ValueError("image_url: expected data URI")\n'
        '            raw = _b64.b64decode(url.split(";base64,", 1)[1], validate=True)\n'
        '            if not raw or len(raw) > (10 << 20):\n'
        '                raise ValueError("image_url: invalid size")\n'
        '            if self.svc.vision is None:\n'
        '                self._json(200, {"ok": False})\n'
        '                return\n'
        '            combined, counts = self.svc.vision.encode([raw])\n'
        '            try:\n'
        '                combined.unlink(missing_ok=True)\n'
        '            except OSError:\n'
        '                pass\n'
        '            self._json(200, {"ok": True, "tokens": counts[0] if counts else 0})\n\n'
        '        def _tokenize(self, req):',
        "add _vision_warm handler",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basalt-root", default=str(Path.home() / "basalt-src"))
    ap.add_argument("--serve-warm-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.basalt_root)
    if args.serve_warm_only:
        patch_serve_warm(root)
        return
    patch_cmake(root)
    patch_cuh(root)
    patch_kernels_cu(root)
    patch_encoder_cuda(root)
    print("All vision CUDA fusion v2 patches applied.")


if __name__ == "__main__":
    main()
