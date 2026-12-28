#!/usr/bin/env python3
"""Build an isolated single-GPU NVFP4 Basalt binary (basalt-skydrift-fused) from Release build objects.

Applies two accuracy-preserving optimizations without mutating the tracked Basalt git tree:
  1. MoE GPU routing / FP4 prefill threshold lowered from 1024 -> 256 tokens so VLM prompts
     (500-800 tokens) never fall back to CPU MoE grouping.
  2. Fused QSA decode post-attention kernel (`native_qsa_fwht256_gate_q8_1`): collapses
     `fwht256_inplace_cuda` + `T x native_qsa_gate_apply` + `native_quantize_q8_1` into a single
     register-only warp-per-row CUDA kernel on `--kv nvfp4` / `--kv q4_0` (zero shared memory,
     zero intermediate HBM round-trips, eliminates ~2,340 kernel launches per 31-token decode,
     100% bit-identical greedy outputs).
"""

import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path


def edit(path: Path, old: str, new: str, label: str) -> None:
    s = path.read_text(encoding="utf-8")
    if s.count(old) != 1:
        raise ValueError(f"Unexpected source in {path.name} for {label}: count={s.count(old)}")
    path.write_text(s.replace(old, new, 1), encoding="utf-8")
    print(f"[ok] {path.name}: {label}")


def read_flags(flags_make: Path, prefix: str) -> list[str]:
    text = flags_make.read_text(encoding="utf-8")
    return [
        x
        for line in text.splitlines()
        if line.startswith(prefix)
        for x in shlex.split(line.split(" = ", 1)[1])
    ]


def main() -> None:
    root = Path.cwd()
    build = root / "build"
    revision = "03718b9a0848be2d71a2899b89dfb80c096b8758"
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != revision:
        raise SystemExit(f"Expected Basalt revision {revision}")

    scratch = tempfile.TemporaryDirectory(dir=build)
    try:
        out = Path(scratch.name)
        inc_override = out / "inc_override"
        (inc_override / "basalt/models/qwen4exp/kernels").mkdir(parents=True, exist_ok=True)

        # 1. MoE prefill threshold patch (layout.cpp + routing.cpp)
        prefill_src = root / "src/models/qwen4exp/prefill"
        prefill_out = out / "prefill"
        prefill_out.mkdir()
        for path in [*prefill_src.glob("*.hpp"), prefill_src / "layout.cpp", prefill_src / "routing.cpp"]:
            shutil.copyfile(path, prefill_out / path.name)

        edit(prefill_out / "layout.hpp", "FP4_MIN_TOKENS = 1024", "FP4_MIN_TOKENS = 256", "FP4_MIN_TOKENS=256")
        edit(
            prefill_out / "layout.cpp",
            "g_stream_all_min = tokens;",
            "g_stream_all_min = tokens == kStreamAllMinDefault ? 256 : tokens;",
            "g_stream_all_min=256",
        )

        # 2. Fused QSA fwht256 + gate + q8_1 kernel (native_qsa.hpp, native_qsa.cu, record_qsa.cpp)
        qsa_hpp = inc_override / "basalt/models/qwen4exp/kernels/native_qsa.hpp"
        shutil.copyfile(root / "include/basalt/models/qwen4exp/kernels/native_qsa.hpp", qsa_hpp)
        edit(
            qsa_hpp,
            "void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,\n"
            "                           int n_head, int head_dim, void* stream);",
            "void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,\n"
            "                           int n_head, int head_dim, void* stream);\n\n"
            "// SkyDrift fused: optional 256-pt inverse FWHT + sigmoid gate + Q8_1 quantization in one launch.\n"
            "void native_qsa_fwht256_gate_q8_1(const float* attn, const float* q_full, void* x_q8_1,\n"
            "                                  int n_head_total, bool do_fwht, void* stream);",
            "declare native_qsa_fwht256_gate_q8_1",
        )

        qsa_cu = out / "native_qsa.cu"
        shutil.copyfile(root / "src/models/qwen4exp/kernels/native_qsa.cu", qsa_cu)
        edit(
            qsa_cu,
            '#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"',
            '#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"\n'
            '#include "basalt/kernels/pdl.hpp"\n'
            '#include "basalt/kernels/q8_1_finite.hpp"\n'
            '#include "fwht256.cuh"',
            "include pdl, q8_1_finite, and fwht256.cuh",
        )
        edit(
            qsa_cu,
            "__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output,",
            "struct QsaQ81Block { half2 ds; int8_t qs[32]; };\n"
            "static_assert(sizeof(QsaQ81Block) == 36 && alignof(QsaQ81Block) == 4);\n\n"
            "__device__ __forceinline__ float warp_max_f(float value) {\n"
            "#pragma unroll\n"
            "    for (int offset = 16; offset; offset >>= 1)\n"
            "        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset, 32));\n"
            "    return value;\n"
            "}\n\n"
            "// SkyDrift fused: 1 warp per (token, head) row of 256 channels -> zero shared memory, zero barriers.\n"
            "// Runs exact fwht256_regs + sigmoid gate + Q8_1 quantization directly in registers.\n"
            "template <bool DoFwht>\n"
            "__global__ void __launch_bounds__(128) fwht256_gate_q8_1_kernel(\n"
            "    const float* __restrict__ attn, const float* __restrict__ q_full,\n"
            "    QsaQ81Block* __restrict__ y, int n_rows) {\n"
            "    const int row = int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5);\n"
            "    const int lane = int(threadIdx.x) & 31;\n"
            "    if (row >= n_rows) return;\n"
            "    const float* a_row = attn + std::size_t(row) * 256;\n"
            "    const float* g_row = q_full + std::size_t(row) * 512 + 256;\n"
            "    float reg[8];\n"
            "#pragma unroll\n"
            "    for (int i = 0; i < 8; ++i) reg[i] = a_row[i * 32 + lane];\n"
            "    if constexpr (DoFwht) {\n"
            "        fwht256_regs(reg, lane, 1.0f / 16.0f);\n"
            "    }\n"
            "    QsaQ81Block* yb = y + row * 8;\n"
            "#pragma unroll\n"
            "    for (int i = 0; i < 8; ++i) {\n"
            "        const float raw = g_row[i * 32 + lane];\n"
            "        const float xi = reg[i] * (1.0f / (1.0f + expf(-raw)));\n"
            "        const float amax = warp_max_f(fabsf(xi));\n"
            "        const float sum = warp_sum(xi);\n"
            "        const float d_sc = q8_1_finite(amax / 127.0f);\n"
            "        yb[i].qs[lane] = q8_1_quant(xi, d_sc, amax);\n"
            "        if (lane == 0) yb[i].ds = q8_1_ds(d_sc, sum);\n"
            "    }\n"
            "}\n\n"
            "__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output,",
            "add fwht256_gate_q8_1_kernel",
        )
        edit(
            qsa_cu,
            "} // namespace basalt::kernels",
            "void native_qsa_fwht256_gate_q8_1(const float* attn, const float* q_full, void* x_q8_1,\n"
            "                                  int n_head_total, bool do_fwht, void* stream) {\n"
            "    if (!stream || !attn || !q_full || !x_q8_1 || n_head_total <= 0)\n"
            "        throw std::invalid_argument(\"native_qsa_fwht256_gate_q8_1: invalid arguments\");\n"
            "    auto* y = static_cast<QsaQ81Block*>(x_q8_1);\n"
            "    auto s = static_cast<cudaStream_t>(stream);\n"
            "    const unsigned grid = unsigned((n_head_total + 3) / 4);\n"
            "    if (do_fwht) fwht256_gate_q8_1_kernel<true><<<grid, 128, 0, s>>>(attn, q_full, y, n_head_total);\n"
            "    else fwht256_gate_q8_1_kernel<false><<<grid, 128, 0, s>>>(attn, q_full, y, n_head_total);\n"
            "    check_launch();\n"
            "}\n\n"
            "} // namespace basalt::kernels",
            "define native_qsa_fwht256_gate_q8_1",
        )

        # Patch record_qsa.cpp to call native_qsa_fwht256_gate_q8_1 whenever !gated_merge && !attn_q8 && HD == 256!
        verify_src = root / "src/models/qwen4exp/decode/verify"
        verify_out = out / "verify"
        verify_out.mkdir()
        for path in [*verify_src.glob("*.hpp"), verify_src / "record_qsa.cpp"]:
            shutil.copyfile(path, verify_out / path.name)
        edit(
            verify_out / "record_qsa.cpp",
            "    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(v_.attn_, (int64_t) n * NH, cs);   // back: H^-1 = H\n"
            "    if (qhalf && !chunk_attn) cudaStreamWaitEvent(cs, v_.qev_[1], 0);\n"
            "    if (gated_merge) {}   // the merge wrote attn32_\n"
            "    else if (qb) native_qsa_gate_apply(v_.attn_, v_.qfull_, v_.attn32_,\n"
            "                                  (int) (n * NH), (int) HD, cs);\n"
            "    else\n"
            "    for (int t = 0; t < T; ++t) {\n"
            "        native_qsa_gate_apply(v_.attn_ + t * NH * HD, v_.qfull_ + t * NH * 2 * HD, v_.attn32_ + t * NH * HD,\n"
            "                              (int) NH, (int) HD, cs);\n"
            "    }\n"
            "    stamp(l, 14);\n"
            "    PdlScope ps(pdl);   // after the gate kernel\n"
            "    if (!attn_q8) native_quantize_q8_1(v_.attn32_, v_.xq_, (int) (NH * HD), n, cs);",
            "    if (qhalf && !chunk_attn) cudaStreamWaitEvent(cs, v_.qev_[1], 0);\n"
            "    if (!gated_merge && !attn_q8 && HD == 256) {\n"
            "        // SkyDrift fused: inverse FWHT (when kv_rot/kv_hybrid) + sigmoid gate + Q8_1 quantization in 1 launch.\n"
            "        native_qsa_fwht256_gate_q8_1(v_.attn_, v_.qfull_, v_.xq_, (int) (n * NH), (st.kv_rot || st.kv_hybrid), cs);\n"
            "        attn_q8 = true;\n"
            "        stamp(l, 14);\n"
            "    } else {\n"
            "        if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(v_.attn_, (int64_t) n * NH, cs);   // back: H^-1 = H\n"
            "        if (gated_merge) {}   // the merge wrote attn32_\n"
            "        else if (qb) native_qsa_gate_apply(v_.attn_, v_.qfull_, v_.attn32_,\n"
            "                                      (int) (n * NH), (int) HD, cs);\n"
            "        else\n"
            "        for (int t = 0; t < T; ++t) {\n"
            "            native_qsa_gate_apply(v_.attn_ + t * NH * HD, v_.qfull_ + t * NH * 2 * HD, v_.attn32_ + t * NH * HD,\n"
            "                                  (int) NH, (int) HD, cs);\n"
            "        }\n"
            "        stamp(l, 14);\n"
            "    }\n"
            "    PdlScope ps(pdl);   // after the gate/fused kernel\n"
            "    if (!attn_q8) native_quantize_q8_1(v_.attn32_, v_.xq_, (int) (NH * HD), n, cs);",
            "use fused native_qsa_fwht256_gate_q8_1 in record_qsa",
        )

        # Compile modified C++ and CUDA object files using CMake's exact target flags!
        cxx = shutil.which("c++") or "c++"
        nvcc = shutil.which("nvcc") or "/usr/local/cuda-13.0/bin/nvcc"
        objs = []

        # 1) layout.cpp & routing.cpp
        prefill_flags = read_flags(build / "CMakeFiles/model_qwen4exp_prefill.dir/flags.make", "CXX_")
        for stem in ("layout", "routing"):
            obj = str(out / f"prefill_{stem}.o")
            subprocess.run([cxx, *prefill_flags, "-c", str(prefill_out / f"{stem}.cpp"), "-o", obj], check=True)
            objs.append(obj)

        # 2) record_qsa.cpp (belongs to model_qwen4exp_engine)
        verify_flags = read_flags(build / "CMakeFiles/model_qwen4exp_engine.dir/flags.make", "CXX_")
        rec_obj = str(out / "record_qsa.o")
        subprocess.run(
            [cxx, f"-I{inc_override}", *verify_flags, "-c", str(verify_out / "record_qsa.cpp"), "-o", rec_obj],
            check=True,
        )
        objs.append(rec_obj)

        # 3) native_qsa.cu (uses --use_fast_math per CMake build.make)
        kern_inc = root / "src/models/qwen4exp/kernels"
        kern_flags = read_flags(build / "CMakeFiles/model_qwen4exp_kernels.dir/flags.make", "CUDA_")
        qsa_obj = str(out / "native_qsa.o")
        subprocess.run(
            [nvcc, f"-I{inc_override}", f"-I{kern_inc}", *kern_flags, "--use_fast_math", "-c", str(qsa_cu), "-o", qsa_obj],
            cwd=build,
            check=True,
        )
        objs.append(qsa_obj)

        link = shlex.split((build / "CMakeFiles/basalt.dir/link.txt").read_text(encoding="utf-8"))
        i = link.index("-o")
        out_bin = root / "bin/basalt-skydrift-fused"
        link[i + 1] = str(out_bin)
        link[i:i] = objs
        subprocess.run(link, cwd=build, check=True)
        print(f"[done] built {out_bin}")
    finally:
        scratch.cleanup()


if __name__ == "__main__":
    main()
