#!/usr/bin/env python3
"""融合 MLP（``gelu(A @ B + bias)``）的 Triton 实现，与 torch 两段式对照。

为什么要写这个：``gpu_bench.py`` 里 ``fused_mlp 1024x512x1024`` 的 ``roofline×`` 是
0.82——离峰值最远的一行，而且它既不是小形状也不是 L2 命中。torch 那边的写法是
``gelu(addmm(bias, a, w), out=out)``，这是**两个 kernel**：addmm 写一遍 ``C``，gelu 再
读一遍写一遍。多出来的那一趟是 ``2 * M * N * 4`` 字节，按 314.7 GB/s 算，1024×1024
是 26 µs，占 191 µs 的 13%。把 epilogue（bias + gelu）搬进 matmul 的循环尾部，这一趟
就不存在了。

这个脚本回答三件事：
1. Triton 版**算得对**（对 fp64 参考量的最大绝对误差，fp32 与 fp16 各一行）；
2. 省掉那一趟**到底值多少**（同形状、同口径下与 torch 两段式的比值）；
3. 与 ``device_peak.json`` 的实测分母比，**占峰值多少**（而不是「比谁快」）。

口径：计时用 ``torch.cuda.Event``，先跑若干次热身；峰值从 ``device_peak.json`` 读，
设备名不符或超过 24 h 就拒绝（与 ``gpu_bench.py`` 同一条规矩——换卡不能沿用旧分母）。
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld

OUT_DIR = pathlib.Path(__file__).resolve().parent / "results"
GELU_C = tl.constexpr(0.7978845608028654)   # sqrt(2/pi)；kernel 里只能读 constexpr 全局
GELU_K = tl.constexpr(0.044715)


@triton.jit
def fused_mlp_kernel(
    A, B, BIAS, C,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    IEEE: tl.constexpr,
):
    """``C = gelu(A @ B + bias)``，K 方向整段累加在寄存器里，epilogue 只在最后做一次。"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=m_mask[:, None] & (offs_k[None, :] < K), other=0.0)
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & n_mask[None, :], other=0.0)
        if IEEE:
            acc += tl.dot(a, b, input_precision="ieee")
        else:
            acc += tl.dot(a, b)

    bias = tl.load(BIAS + offs_n, mask=n_mask, other=0.0)
    x = acc + bias[None, :]
    # tanh 近似（与 torch 默认的 gelu 同一条近似公式）
    # Triton 3.8 起 tl.math 里没有 tanh 了（只剩 erf），要显式走 libdevice
    y = 0.5 * x * (1.0 + tld.tanh(GELU_C * (x + GELU_K * x * x * x)))
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], y,
             mask=m_mask[:, None] & n_mask[None, :])


def time_cuda(fn, iters: int = 20, warmup: int = 5) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def flops_matmul(m: int, k: int, n: int) -> int:
    return 2 * m * k * n


def torch_two_pass(a, w, bias, out):
    """torch 的写法：addmm 写 C，gelu 再读一遍写一遍。"""
    torch.nn.functional.gelu(torch.addmm(bias, a, w), out=out)


def run_case(m: int, k: int, n: int, dtype: torch.dtype, peak: dict, iters: int) -> dict:
    dev = torch.device("cuda")
    a = torch.randn(m, k, device=dev, dtype=dtype)
    w = torch.randn(k, n, device=dev, dtype=dtype)
    bias = torch.randn(n, device=dev, dtype=dtype)
    out = torch.empty(m, n, device=dev, dtype=dtype)
    ref = torch.nn.functional.gelu(a.double() @ w.double() + bias.double())

    block_m, block_n, block_k = 64, 64, 32
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    ieee = dtype == torch.float32

    def triton_call():
        fused_mlp_kernel[grid](a, w, bias, out, m, n, k,
                               BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                               IEEE=ieee, num_warps=4, num_stages=3)

    triton_call()
    torch.cuda.synchronize()
    err = float((out.double() - ref).abs().max())

    ms_triton = time_cuda(triton_call, iters)
    ms_torch = time_cuda(lambda: torch_two_pass(a, w, bias, out), iters)

    fl = flops_matmul(m, k, n)
    peak_tflops = peak["fp32_tflops"] if dtype == torch.float32 else peak["fp16_tflops"]
    bw = peak["bandwidth_gbps"] * 1e9
    nbytes = (m * k + k * n + m * n) * a.element_size()          # 权重流量（含 C 一次写）
    roof_s = max(nbytes / bw, fl / (peak_tflops * 1e12))
    return {
        "shape": f"{m}x{k}x{n}",
        "dtype": "fp32" if dtype == torch.float32 else "fp16",
        "triton_ms": round(ms_triton, 5),
        "torch_ms": round(ms_torch, 5),
        "torch/triton": round(ms_torch / ms_triton, 3),
        "triton_tflops": round(fl / (ms_triton / 1e3) / 1e12, 3),
        "triton_pct_of_peak": round(100.0 * fl / (ms_triton / 1e3) / (peak_tflops * 1e12), 1),
        "triton_roofline_x": round(ms_triton / 1e3 / roof_s, 2),
        "extra_pass_ms_est": round(2 * m * n * a.element_size() / bw * 1e3, 4),
        "max_abs_err": float(f"{err:.3g}"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peak-json", type=pathlib.Path,
                    default=OUT_DIR / "device_peak.json", help="已落盘的分母")
    ap.add_argument("--peak-max-age-h", type=float, default=24.0)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("triton_fused_mlp: 没有可用 CUDA 设备（fail-closed，不写结果）", file=sys.stderr)
        return 3
    peak = json.loads(args.peak_json.read_text(encoding="utf-8"))
    name = torch.cuda.get_device_name(0)
    if peak.get("device") != name:
        print(f"分母来自 {peak.get('device')!r}，当前设备是 {name!r}——换卡不能沿用旧分母",
              file=sys.stderr)
        return 2
    age_h = (time.time() - peak["measured_at_unix"]) / 3600.0
    if age_h > args.peak_max_age_h:
        print(f"分母量于 {age_h:.1f} 小时前（上限 {args.peak_max_age_h:.0f} h）："
              f"先跑 device_peak.py 现量", file=sys.stderr)
        return 2

    # 预热：不预热的话头几个形状量的是时钟爬升（见 README「预热这一步是踩出来的」）
    warm = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    time_cuda(lambda: warm @ warm, 20, 3)
    print(f"设备 {name}；Triton {triton.__version__}；分母量于 unix "
          f"{peak['measured_at_unix']}", file=sys.stderr)

    rows = []
    for (m, k, n) in ((64, 32, 48), (512, 512, 512), (1024, 512, 1024), (2048, 2048, 2048)):
        for dtype in (torch.float32, torch.float16):
            rows.append(run_case(m, k, n, dtype, peak, args.iters))
            r = rows[-1]
            print(f"{r['shape']:>16} {r['dtype']:>4}  triton {r['triton_ms']:.5f} ms "
                  f"torch {r['torch_ms']:.5f} ms  比 {r['torch/triton']:.3f}×  "
                  f"{r['triton_tflops']:.3f} TFLOP/s = 峰值 {r['triton_pct_of_peak']:.1f}%  "
                  f"roofline× {r['triton_roofline_x']:.2f}  err {r['max_abs_err']:.3g}",
                  file=sys.stderr)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"device": name, "peak": {k: peak[k] for k in
                                        ("measured_at_unix", "bandwidth_gbps", "fp16_tflops",
                                         "fp32_tflops")}, "rows": rows}
    out_json = OUT_DIR / "triton_fused_mlp.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    head = "| 形状 | dtype | Triton ms | torch ms | torch/Triton | TFLOP/s | 占峰值 | roofline× | 省掉的那趟(ms) | 最大误差 |"
    print(head)
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['shape']} | {r['dtype']} | {r['triton_ms']:.5f} | {r['torch_ms']:.5f} | "
              f"{r['torch/triton']:.2f}× | {r['triton_tflops']:.3f} | "
              f"{r['triton_pct_of_peak']:.1f}% | {r['triton_roofline_x']:.2f} | "
              f"{r['extra_pass_ms_est']:.4f} | {r['max_abs_err']:.3g} |")
    print(f"\n写盘：{out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
