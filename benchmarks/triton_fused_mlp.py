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


CONFIGS = [
    (64, 64, 32, 4, 3),
    (64, 64, 64, 4, 3),
    (128, 64, 32, 4, 3),
    (64, 128, 32, 4, 3),
    (128, 128, 32, 8, 3),
    (128, 64, 32, 8, 3),
    (64, 64, 32, 8, 4),
    (32, 64, 32, 4, 3),
]

def _autotune_configs():
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
                          num_warps=warps, num_stages=stages)
            for (bm, bn, bk, warps, stages) in CONFIGS]


@triton.autotune(configs=_autotune_configs(), key=["M", "N", "K", "PRECISION"])
@triton.jit
def fused_mlp_kernel(
    A, B, BIAS, C,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PRECISION: tl.constexpr,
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
        acc += tl.dot(a, b, input_precision=PRECISION)

    bias = tl.load(BIAS + offs_n, mask=n_mask, other=0.0)
    x = acc + bias[None, :]
    # tanh 近似（与 torch 默认的 gelu 同一条近似公式）
    # Triton 3.8 起 tl.math 里没有 tanh 了（只剩 erf），要显式走 libdevice
    y = 0.5 * x * (1.0 + tld.tanh(GELU_C * (x + GELU_K * x * x * x)))
    tl.store(C + offs_m[:, None] * N + offs_n[None, :], y,
             mask=m_mask[:, None] & n_mask[None, :])


# 最优分块**随形状变**，不只是随 dtype 变：`--tune` 实测 2048³ fp32 上 128×128 比
# 64×64 快 1.66×，但同一套 128×128 在 512³ / 1024×512 上又比 64×64 慢 15–20%（M 小、
# 块大就会空转）。所以默认走下面这张按形状分档的表（扫出来的），而不是写死一个配置。


def pick_config(m: int, k: int, n: int, dtype: torch.dtype) -> tuple[int, int, int, int, int]:
    """这台卡上扫出来的分块表（8 个形状 × 8 配置，数据见 README「融合算子的实测缺口」）。

    为什么默认不用 ``autotune``：本机显卡是共享的（另一个会话常在压 CPU、偶尔也占显存），
    autotune 的 ``do_bench`` 被别人的负载带偏过——2048³ fp16 上它选了 128×128×32/w8
    （同进程 0.9062 ms），而 64×128×32/w4 是 0.8143 ms，差 11%。手选配置是确定的、
    可复现的；换卡就 ``--tune`` 重扫这张表。

    三条阈值都是扫出来的，不是拍的：
    - ``M <= 64``：行维只够一个半块，32 行一档少切一半浪费（64×32×48 上 0.90→1.08×）；
    - ``M*N >= 4e6``（2048² 这一档）：要更宽的 tile 才喂得满张量核，
      fp32 走 128×128/w8、fp16 走 64×128/w4；
    - 其余中小形状 64×64×32/w4 最稳（512³ 到 1024×512×1024 全在 1.07–1.17×）。
    """
    if m <= 64:
        return (32, 64, 32, 4, 3)
    if m * n >= 4_000_000:
        return (128, 128, 32, 8, 3) if dtype == torch.float32 else (64, 128, 32, 4, 3)
    return (64, 64, 32, 4, 3)


def launch_fused(a, w, bias, out, m, k, n, cfg, precision: str = "ieee"):
    """按给定 (BM, BN, BK, warps, stages) 起一次（绕过 autotune，用 ``.fn``）。"""
    bm, bn, bk, warps, stages = cfg
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    fused_mlp_kernel.fn[grid](a, w, bias, out, m, n, k,
                              BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                              PRECISION=precision,
                              num_warps=warps, num_stages=stages)


def launch_best(a, w, bias, out, m, k, n):
    """让 autotune 选配置起一次（按 M/N/K/dtype 缓存）。"""
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(n, meta["BLOCK_N"]))  # noqa: E731
    fused_mlp_kernel[grid](a, w, bias, out, m, n, k,
                           PRECISION=("ieee" if a.dtype == torch.float32 else "ieee"))


def sweep(a, w, bias, out, m, k, n, iters: int):
    """扫分块：把每个配置的耗时都打出来，而不是让 autotune 只报一个数。

    为什么要看全景：`2048³ fp32` 上我们输给 cuBLAS 9%，但不知道是「分块选错」
    还是「IEEE fp32 本来就没有张量核可用」。只有把各配置的耗时摊开，才能判断
    最好的配置离 cuBLAS 差多少——如果最好配置也只是追回一小半，那就是架构问题。
    """
    rows = []
    for cfg in CONFIGS:
        try:
            launch_fused(a, w, bias, out, m, k, n, cfg)
            torch.cuda.synchronize()
        except Exception as exc:                     # noqa: BLE001 - 配置非法/放不下显存
            rows.append((cfg, None, str(exc)[:60]))
            continue
        ms = time_cuda(lambda: launch_fused(a, w, bias, out, m, k, n, cfg), max(3, iters // 4))
        rows.append((cfg, ms, ""))
    return rows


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


def run_case(m: int, k: int, n: int, dtype: torch.dtype, peak: dict, iters: int,
             autotune: bool = False, repeats: int = 3) -> dict:
    dev = torch.device("cuda")
    a = torch.randn(m, k, device=dev, dtype=dtype)
    w = torch.randn(k, n, device=dev, dtype=dtype)
    bias = torch.randn(n, device=dev, dtype=dtype)
    out = torch.empty(m, n, device=dev, dtype=dtype)
    ref = torch.nn.functional.gelu(a.double() @ w.double() + bias.double())

    cfg = pick_config(m, k, n, dtype)

    def triton_call():
        if autotune:
            launch_best(a, w, bias, out, m, k, n)
        else:
            launch_fused(a, w, bias, out, m, k, n, cfg)

    triton_call()
    torch.cuda.synchronize()
    err = float((out.double() - ref).abs().max())

    # 交替计时 + 取最小：本机有别的会话在跑，两次计时前后相隔几秒时钟/负载就会漂；
    # 先量 A 再量 B 会让先跑的那个占便宜（实测同一用例顺序一换就从 0.80× 翻到 1.01×）。
    triton_ms, torch_ms = [], []
    for _ in range(repeats):
        triton_ms.append(time_cuda(triton_call, iters, warmup=2))
        torch_ms.append(time_cuda(lambda: torch_two_pass(a, w, bias, out), iters, warmup=2))
    ms_triton, ms_torch = min(triton_ms), min(torch_ms)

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
        "config": (str(fused_mlp_kernel.best_config) if autotune else
                   "BLOCK_M=%d,BLOCK_N=%d,BLOCK_K=%d,warps=%d,stages=%d" % cfg),
    }


def precision_scan(peak: dict, iters: int = 10) -> list[dict]:
    """fp32 的精度档位扫描：同一条融合 kernel，``ieee``/``tf32``/``tf32x3`` 各量一次。

    为什么值得单独一栏：``2048³`` fp32 上 Triton 输 cuBLAS 9%，扫完 8 个分块只追回 6%
    ——差的是「IEEE fp32 的 ``tl.dot`` 用不上张量核」。TF32 用得上，但尾数只有 10 位。
    所以这一栏必须同时给**耗时**和**相对 fp64 的误差**，只给速度就是耍流氓。

    ``tf32x3`` 是「三次 TF32 拼回 fp32 精度」的补偿算法：误差回到 IEEE 水平，代价是三次
    乘法——这张卡上它是**三档里最慢的**，实测比 IEEE 还慢 2–3 倍，所以只列出来当反例。
    """
    dev = torch.device("cuda")
    rows = []
    for (m, k, n) in ((512, 512, 512), (1024, 512, 1024), (2048, 2048, 2048)):
        a = torch.randn(m, k, device=dev, dtype=torch.float32)
        w = torch.randn(k, n, device=dev, dtype=torch.float32)
        bias = torch.randn(n, device=dev, dtype=torch.float32)
        out = torch.empty(m, n, device=dev, dtype=torch.float32)
        ref = torch.nn.functional.gelu(a.double() @ w.double() + bias.double())
        scale = float(ref.abs().max()) or 1.0
        fl = flops_matmul(m, k, n)
        cfg = pick_config(m, k, n, torch.float32)

        variants: list[tuple[str, object, object]] = [
            ("torch fp32 (IEEE)", None, False),
            ("torch fp32 (TF32)", None, True),
        ]
        for prec in ("ieee", "tf32", "tf32x3"):
            variants.append((f"triton {prec}", prec, None))

        for label, precision, tf32 in variants:
            if precision is None:
                def fn(tf32=tf32):
                    old = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = tf32
                    try:
                        return torch.nn.functional.gelu(torch.addmm(bias, a, w))
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = old
                got = fn()
                torch.cuda.synchronize()
                ms = min(time_cuda(fn, iters, 2) for _ in range(3))
            else:
                def fn(precision=precision):
                    launch_fused(a, w, bias, out, m, k, n, cfg, precision)
                    return out
                got = fn().clone()
                torch.cuda.synchronize()
                ms = min(time_cuda(fn, iters, 2) for _ in range(3))

            err = float((got.double() - ref).abs().max())
            rows.append({
                "shape": f"{m}x{k}x{n}", "variant": label,
                "ms": round(ms, 5),
                "tflops": round(fl / (ms / 1e3) / 1e12, 3),
                # 只有 triton ieee / torch IEEE 的「占峰值」才有意义：分母是 IEEE fp32 的持续峰值
                "frac_of_ieee_peak": round(100 * fl / (ms / 1e3) / (peak["fp32_tflops"] * 1e12), 1),
                "max_abs_err": float(f"{err:.4g}"),
                "rel_err_vs_scale": float(f"{err / scale:.3g}"),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peak-json", type=pathlib.Path,
                    default=OUT_DIR / "device_peak.json", help="已落盘的分母")
    ap.add_argument("--peak-max-age-h", type=float, default=24.0)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--autotune", action="store_true",
                    help="让 triton.autotune 现场选配置（换卡时用；默认走 pick_config）")
    ap.add_argument("--precision-scan", action="store_true",
                    help="fp32 的 ieee/tf32/tf32x3 精度-速度对照（写 triton_precision_scan.json）")
    ap.add_argument("--tune", action="store_true",
                    help="只扫分块（2048³ fp32/fp16），看写死的 64×64×32 差多少")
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

    if args.precision_scan:
        rows = precision_scan(peak, args.iters)
        out_json = OUT_DIR / "triton_precision_scan.json"
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"device": name, "rows": rows},
                                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("| 形状 | 变体 | ms | TFLOP/s | 占 IEEE 峰值 | 最大绝对误差 | 相对误差(÷max|ref|) |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['shape'].replace('x','×')} | {r['variant']} | {r['ms']:.5f} | "
                  f"{r['tflops']:.3f} | {r['frac_of_ieee_peak']:.1f}% | "
                  f"{r['max_abs_err']:.3g} | {r['rel_err_vs_scale']:.3g} |")
        print(f"\n写盘：{out_json}")
        return 0

    if args.tune:
        rc = 0
        for dtype in (torch.float32, torch.float16):
            m = k = n = 2048
            dev = torch.device("cuda")
            a = torch.randn(m, k, device=dev, dtype=dtype)
            w = torch.randn(k, n, device=dev, dtype=dtype)
            bias = torch.randn(n, device=dev, dtype=dtype)
            out = torch.empty(m, n, device=dev, dtype=dtype)
            torch_ms = time_cuda(lambda: torch_two_pass(a, w, bias, out), max(3, args.iters // 4))
            print(f"\n== {m}x{k}x{n} {'fp32' if dtype is torch.float32 else 'fp16'}；"
                  f"torch 两段式 {torch_ms:.4f} ms ==", file=sys.stderr)
            best = None
            for cfg, ms, err in sweep(a, w, bias, out, m, k, n, args.iters):
                if ms is None:
                    print(f"  BM={cfg[0]:>3} BN={cfg[1]:>3} BK={cfg[2]:>2} w={cfg[3]} st={cfg[4]}"
                          f"  失败：{err}", file=sys.stderr)
                    continue
                speed = torch_ms / ms
                print(f"  BM={cfg[0]:>3} BN={cfg[1]:>3} BK={cfg[2]:>2} w={cfg[3]} st={cfg[4]}"
                      f"  {ms:.4f} ms  torch/配置 {speed:.3f}×", file=sys.stderr)
                if best is None or ms < best[1]:
                    best = (cfg, ms)
            if best is None:
                continue
            print(f"  最好 {best[0]}：{best[1]:.4f} ms，比写死的 64×64×32 "
                  f"{torch_ms / best[1]:.3f}×（torch 基准 {torch_ms:.4f} ms）", file=sys.stderr)
            if torch_ms / best[1] < 1.0:
                rc = 1
        return rc

    rows = []
    for (m, k, n) in ((64, 32, 48), (512, 512, 512), (1024, 512, 1024), (2048, 2048, 2048)):
        for dtype in (torch.float32, torch.float16):
            rows.append(run_case(m, k, n, dtype, peak, args.iters, args.autotune))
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
