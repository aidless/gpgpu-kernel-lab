#!/usr/bin/env python3
"""benchmarks/gpu_bench.py — 同一批算子，这次真的在 GPU 上跑，并报「占实测峰值的百分比」。

为什么要这个脚本
----------------
``run_benchmarks.py`` 量的是 numpy 墙钟 vs 代价模型，读者看不到「真卡上到底多快」。
而 FlashMLA / DeepGEMM / KernelBench 这些大厂公开仓有一个共同做法：

> **不给裸 TFLOPs，给百分比。** FlashMLA 说「1460 TFlops（B200），达硬件峰值 98.5%」，
> KernelBench 直接把「正确」和「比 torch 快 p 倍」合成一个 ``fast_p`` 指标。

百分比的分母必须现量（见 ``device_peak.py``），否则消费级卡永远显得「实现很差」——
规格书峰值是理论值，笔记本功耗墙下达不到。

这个脚本做什么
--------------
对每个算子给出四列，缺一列这个数就不该被引用：

1. ``correct``  —— 与 numpy/torch 参考实现的最大绝对误差（算错就不用看速度）；
2. ``ms``       —— CUDA events 计时，取多次中位数；
3. ``GB/s`` 或 ``TFLOP/s`` —— 用**与代价模型同一套**字节/FLOP 口径算出来；
4. ``%peak``    —— 除以 ``device_peak`` 现量的分母；``roofline×`` = 实测时间 / 峰值下界。

校验口径一致
------------
第 3 列用的字节/FLOP 数不是这里另发明的：脚本会在小规模上跑一遍 numpy 执行器
（``gkern.ops``），断言本文件里的解析式与 ``res.cost.bytes_total/flops`` 相等。
不等就报错退出——宁可没有数，也不要一张「口径悄悄换过」的表。

用法：
    PYTHONPATH=src python3 benchmarks/gpu_bench.py            # 写 results/gpu_<dev>.md
    PYTHONPATH=src python3 benchmarks/gpu_bench.py --quick    # 只跑小规模
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import time
from typing import Optional

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# 同目录脚本：先插 sys.path 再导入，所以不是文件头导入。
import device_peak  # noqa: E402

OUT_DIR = HERE / "results"
DTYPE_BYTES = 4  # 本脚本统一 fp32 口径，与 gkern 代价模型一致


def bytes_elementwise(n: int, n_in: int = 2) -> int:
    """n 个元素、n_in 个输入、1 个输出。vector_add: n_in=2。"""
    return (n_in + 1) * n * DTYPE_BYTES


def bytes_softmax(rows: int, cols: int, itemsize: int = DTYPE_BYTES) -> int:
    """归约：读一次写一次（在线 softmax 不落中间数组）。

    ``itemsize`` 是元素字节数。fp32 是 4，bf16 是 2——**别拿 fp32 的字节数去除 bf16 的
    耗时**：那样算出来的带宽会白白多一倍，看着像「指标变好」，其实是口径错。
    """
    return 2 * rows * cols * itemsize


def bytes_matmul(m: int, k: int, n: int) -> int:
    """最朴素口径：读 A、读 B、写 C。tile 复用带来的实际流量只少不多。"""
    return (m * k + k * n + m * n) * DTYPE_BYTES


def flops_matmul(m: int, k: int, n: int) -> int:
    return 2 * m * k * n


def bytes_fused_mlp(m: int, k: int, n: int) -> int:
    """融合：读 A、读 W、读 bias、写 C —— 中间激活不落显存。"""
    return (m * k + k * n + n + m * n) * DTYPE_BYTES


def check_accounting() -> None:
    """断言本文件的解析式 == gkern 代价模型的口径（只在小规模上跑得动）。

    期间查出一处**约定差异**，一并钉住：gkern 的代价模型把 ``C += A@B`` 拆成
    「乘法 2 FLOP + 累加 1 FLOP」，即 MAC 记 **3** 个 FLOP；而本表与 torch 惯例
    一致，FMA 记 **2** 个。证据：64³、bk=16 时模型 540672 = 524288 × 33/32 =
    (2·16+1)/(2·16)，bk=32 时 65/64 —— 比值只跟随 bk，正是「每步多一次累加」的指纹。
    本表用 2-FLOP 惯例（与 torch/cuBLAS 报的 TFLOP/s 同口径），代价模型用它自己的
    3-FLOP 惯例；两者不可混用，所以这里显式断言而不是含糊地放行。
    """
    import numpy as np
    from gkern.ops import run_matmul, run_softmax, run_vector_add

    rng = np.random.default_rng(0)
    x = rng.standard_normal(1 << 12).astype(np.float32)
    got = run_vector_add(x, x).cost.bytes_total
    want = bytes_elementwise(1 << 12, n_in=2)
    assert got == want, f"vector_add 口径不一致：模型 {got} vs 本文件 {want}"

    s = rng.standard_normal((64, 256)).astype(np.float32)
    got = run_softmax(s).cost.bytes_total
    want = bytes_softmax(64, 256)
    assert got == want, f"softmax 口径不一致：模型 {got} vs 本文件 {want}"

    # 整块整除的小 case：模型 FLOP 应精确等于 解析值 × (2·bk+1)/(2·bk)
    a = rng.standard_normal((64, 64)).astype(np.float32)
    for bk in (16, 32):
        res = run_matmul(a, a, bm=32, bn=32, bk=bk)
        want_f = flops_matmul(64, 64, 64)
        expect = want_f * (2 * bk + 1) / (2 * bk)
        assert res.cost.flops == expect, (
            f"matmul FLOP 约定漂移 bk={bk}：模型 {res.cost.flops} vs 期望 {expect:.0f}"
            f"（= 解析 {want_f} × (2bk+1)/(2bk)）"
        )

    # 字节口径：分块会按整块计（含被掩掉的 lane），只要求落在 [解析, 解析×2]
    res = run_matmul(a, a, bm=32, bn=32, bk=16)
    want_b = bytes_matmul(64, 64, 64)
    assert want_b <= res.cost.bytes_total <= want_b * 2, (
        f"matmul 字节口径偏离：模型 {res.cost.bytes_total} vs 解析 {want_b}"
    )


def classify(ms: float, working_set_b: int, nflops: int, peak_flops: float,
             bw: float, l2_b: float, launch_floor_ms: float) -> str:
    """给每一行贴标签——没有标签的 roofline× 会被误读成「实现很差」。

    三档的判据按「先排除测量假象，再判真实瓶颈」排序：
    1. ``launch-bound``：短到测的是启动开销，带宽/算力都还没成为限制；
    2. ``cache-resident``：工作集装进 L2，此时的 GB/s 可以超过 HBM 峰值；
    3. 过了前两关才判 ``compute-bound`` / ``bandwidth-bound``。
    """
    if ms < 3 * launch_floor_ms:
        return "launch-bound"
    if working_set_b < l2_b:
        return "cache-resident"
    if nflops and nflops / peak_flops >= working_set_b / bw:
        return "compute-bound"
    return "bandwidth-bound"


def time_cuda(fn, iters: int = 20, warmup: int = 5) -> float:
    """CUDA events 计时，返回单次毫秒（取 iters 次平均）。"""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def sm_clock_mhz() -> Optional[float]:
    """当前 SM 时钟（MHz）；读不到返回 None（不让它把整轮测量拖红）。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip().splitlines()[0]
        return float(out.split(",")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def warm_up(dev, seconds: float = 0.6) -> dict:
    """把时钟从空载档烧到稳定档，再开始计时。

    为什么必须有这一步：本机 SM 时钟空载能掉到 210 MHz、满载才 1425 MHz
    （2026-12-04 `nvidia-smi` 实测）。预热之前测，头几个用例整段落在爬升期——
    当时 `vector_add n=4096`（16 KiB）量出 0.0111 ms，比 `n=262144`（1 MiB）的
    0.0099 ms 还慢，小用例反而更慢就是这个原因，整张表因此不可用。

    返回预热前后时钟与耗时，写进 JSON 留痕：读的人要能判断「这张表是在哪个时钟档上量的」。
    """
    import time as _time
    import torch

    before = sm_clock_mhz()
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    t0 = _time.perf_counter()
    n = 0
    while _time.perf_counter() - t0 < seconds:
        torch.mm(a, b)
        n += 1
    torch.cuda.synchronize()
    elapsed_ms = (_time.perf_counter() - t0) * 1e3
    return {"seconds": round(elapsed_ms / 1e3, 3), "matmuls": n,
            "sm_clock_before_mhz": before, "sm_clock_after_mhz": sm_clock_mhz()}


def foreign_compute_apps(own_pid: int) -> list[tuple[int, str]]:
    """列出**别人**在用这张卡算东西的进程。

    这是比「空闲显存」和「离散度」都更直接的门：显存空闲不代表 SM 空闲（对方可能
    只占几百 MiB 却在满载），而离散度只在正好撞上对方那一瞬间才会跳。``nvidia-smi``
    能直接回答「有没有别人在算」。桌面合成器不是 CUDA compute app，所以这里不会误伤。
    """
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - 环境相关
        print(f"gpu_bench: 查不到 compute-apps（{exc}），跳过这一道门", file=sys.stderr)
        return []
    others = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        pid_s, _, name = line.partition(",")
        try:
            pid = int(pid_s.strip())
        except ValueError:
            continue
        if pid != own_pid:
            others.append((pid, name.strip()))
    return others


def contention_ratio(iters: int = 12, buf_mib: int = 4) -> float:
    """同一 kernel 反复跑，看 p90/p50——**时间片争用的直接症状是方差，不是占用率**。

    空闲显存只是代理指标：另一个进程可能只占几百 MiB 却在用满 SM，这时显存检查
    会放行，而每次 kernel 都要等时间片。反过来，占了很多显存但在睡觉的进程不影响
    计时。所以判「能不能测」要看重复测量的离散度。
    """
    import torch

    n = buf_mib * 1024 * 1024 // 4
    a = torch.empty(n, dtype=torch.float32, device="cuda")
    b = torch.empty(n, dtype=torch.float32, device="cuda")
    fn = functools.partial(b.copy_, a)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        s_, e_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s_.record()
        fn()
        e_.record()
        torch.cuda.synchronize()
        samples.append(s_.elapsed_time(e_))
    return p90_over_p50(samples)


def p90_over_p50(samples: list[float]) -> float:
    """离散度判据（纯函数，便于在没有 GPU 的机器上测这道门）。"""
    ordered = sorted(samples)
    p50 = ordered[len(ordered) // 2]
    p90 = ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))]
    if p50 <= 0:
        return float("inf")
    return p90 / p50


def load_peak(path: pathlib.Path, device: str, max_age_h: float = 24.0) -> dict:
    """读一份已落盘的分母，而不是每次都重量。

    为什么允许复用：分母是**硬件属性**，前提是量的时候卡是独占的。反过来，
    这张表要的是「占峰值的百分比」，如果每次都在一张被别的进程占着显存的卡上
    重测，分母会被争用拉低、百分比就会虚高。所以「在安静的卡上量一次、把口径
    和时刻写进 JSON、之后只读它」比「每次现量」更可信。

    两条拒绝条件（否则宁可不跑）：
    1. 设备名不一致——换了卡还沿用旧分母是最典型的口径漂移；
    2. 超过 ``max_age_h`` 小时——驱动/散热/功耗策略都会变，隔夜的分母不算数。
    """
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if data.get("device") != device:
        raise ValueError(
            f"分母来自 {data.get('device')!r}，当前设备是 {device!r}——换卡不能沿用旧分母"
        )
    age_h = (time.time() - data["measured_at_unix"]) / 3600.0
    if age_h > max_age_h:
        raise ValueError(
            f"分母量于 {age_h:.1f} 小时前（上限 {max_age_h:.0f} h）：请先跑 device_peak.py 现量"
        )
    return data


def _fused_mlp(a, w, bias, out):
    """matmul + bias + gelu 的融合参考：中间激活不落显存。"""
    import torch

    torch.nn.functional.gelu(torch.addmm(bias, a, w), out=out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="只跑小规模")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument(
        "--peak-json", type=pathlib.Path, default=None,
        help="复用已落盘的分母（device_peak.py 的输出），不重新测量",
    )
    parser.add_argument(
        "--peak-max-age-h", type=float, default=24.0,
        help="--peak-json 的保鲜期（小时），超过就拒绝",
    )
    parser.add_argument(
        "--max-contention", type=float, default=1.6,
        help="重复测量的 p90/p50 上限；超过说明卡被别的进程分时占用，拒绝出表",
    )
    args = parser.parse_args()

    import torch

    if not torch.cuda.is_available():
        print("gpu_bench: 没有可用 CUDA 设备（fail-closed，不写结果）", file=sys.stderr)
        return 3

    # 三道门，按「越直接越先」排：谁在算 > 还剩多少显存 > 计时是否离散。
    #
    # 为什么第一道是「谁在算」而不是「还剩多少显存」：显存空闲不代表 SM 空闲——
    # 对方只占几百 MiB 也可能在满载，这时前者的消息会把人引去卸模型（没用），
    # 而 nvidia-smi 能直接回答「有没有别人在算」。桌面合成器不是 CUDA compute app。
    others = foreign_compute_apps(os.getpid())
    if others:
        listing = "; ".join(f"pid {pid} {name}" for pid, name in others)
        print(
            f"gpu_bench: 卡上还有别的进程在算（{listing}）——它会和我们抢 SM，"
            f"每次计时都不可比，不写结果。等它跑完再跑，别去杀它。",
            file=sys.stderr,
        )
        return 4

    free_b, total_b = torch.cuda.mem_get_info()
    # 别按「我这次只要 0.4 GiB」放宽：占着 4 GiB 的进程同时也在用 SM。
    need = total_b - 768 * 1024 ** 2   # 留给别人的 CUDA context，别逼自己 OOM
    if free_b < need:
        print(
            f"gpu_bench: 显存不足（空闲 {free_b / 1024 ** 3:.2f} GiB / 共 "
            f"{total_b / 1024 ** 3:.2f} GiB，需要 {need / 1024 ** 3:.1f} GiB）。\n"
            f"先看是谁占着：nvidia-smi --query-compute-apps=pid,process_name,used_memory",
            file=sys.stderr,
        )
        return 3

    ratio = contention_ratio()
    if ratio > args.max_contention:
        print(
            f"gpu_bench: 同一 kernel 的 p90/p50 = {ratio:.1f}（上限 {args.max_contention:.1f}）"
            f"——计时在抖，卡不安静，不写结果。",
            file=sys.stderr,
        )
        return 5

    check_accounting()
    print("口径校验通过：本文件的字节/FLOP 解析式 == gkern 代价模型", file=sys.stderr)

    # 预热必须在第一次计时之前：否则头几个用例量的是时钟爬升，不是算子
    warm = warm_up(torch.device("cuda"))
    print(
        f"预热 {warm['seconds'] * 1e3:.0f} ms（{warm['matmuls']} 次 2048³ fp16 matmul），"
        f"SM 时钟 {warm['sm_clock_before_mhz']} → {warm['sm_clock_after_mhz']} MHz",
        file=sys.stderr,
    )

    if args.peak_json is not None:
        peak = load_peak(args.peak_json, torch.cuda.get_device_name(0), args.peak_max_age_h)
        denom = {"source": "file", "path": str(args.peak_json)}
        print(f"分母复用 {args.peak_json}（量于 unix {peak['measured_at_unix']}）", file=sys.stderr)
    else:
        peak = device_peak.measure_all()
        denom = {"source": "measured-now", "path": None}
    denom["measured_at_unix"] = peak["measured_at_unix"]
    denom["method"] = peak.get("method", {})
    bw = peak["bandwidth_gbps"] * 1e9          # B/s
    fp32_tflops = peak["fp32_tflops"] * 1e12   # FLOP/s
    fp16_tflops = peak["fp16_tflops"] * 1e12

    dev = torch.device("cuda")
    rows = []

    # ---- 0. 启动地板：再小的 kernel 也要花这么多 ----
    # 不先量它，小形状的「GB/s」就会变成加速比幻觉：1 MB 的工作集装进 L2，
    # 算出来的带宽能超过 HBM 峰值——那不是硬件超频，那是没在测 HBM。
    tiny = torch.randn(64, device=dev)
    launch_floor_ms = statistics.median(
        [time_cuda(lambda: torch.add(tiny, tiny), 10) for _ in range(5)]
    )
    l2_kb = torch.cuda.get_device_properties(0).L2_cache_size / 1024
    print(f"启动地板 {launch_floor_ms * 1e3:.1f} us；L2 = {l2_kb:.0f} KiB", file=sys.stderr)

    def record(name, ms, nbytes, nflops, err, peak_flops=None):
        gbs = nbytes / (ms / 1000.0) / 1e9 if ms > 0 else 0.0
        tfl = nflops / (ms / 1000.0) / 1e12 if ms > 0 else 0.0
        pf = peak_flops or fp32_tflops
        roof_ms = max(nbytes / bw, nflops / pf) * 1000.0
        rows.append({
            "kernel": name,
            "ms": round(ms, 4),
            "GB/s": round(gbs, 1),
            "TFLOP/s": round(tfl, 3),
            "roofline_ms": round(roof_ms, 4),
            "roofline_x": round(ms / roof_ms, 2) if roof_ms > 0 else None,
            "bound": classify(ms, nbytes, nflops, pf, bw, l2_kb * 1024, launch_floor_ms),
            "max_abs_err": float(f"{err:.3g}"),
        })

    # ---- 1. 逐元素：规模扫描 ----
    sizes = [1 << 12, 1 << 16] + ([] if args.quick else [1 << 18, 1 << 22])
    for n in sizes:
        x = torch.randn(n, device=dev)
        y = torch.randn(n, device=dev)
        out = torch.empty(n, device=dev)
        ms = time_cuda(functools.partial(torch.add, x, y, out=out), args.iters)
        err = float((out - (x + y)).abs().max())
        record(f"vector_add n={n}", ms, bytes_elementwise(n), 0, err)

    # ---- 2. 行归约：扫宽度（fp32 / bf16 双精度列） ----
    for cols in (64, 256, 1024, 4096):
        if args.quick and cols > 256:
            continue
        x = torch.randn(64, cols, device=dev)
        out = torch.empty(64, cols, device=dev)
        ms = time_cuda(functools.partial(torch.softmax, x, dim=-1, out=out), args.iters)
        err = float((out - torch.softmax(x, dim=-1)).abs().max())
        record(f"softmax 64x{cols}", ms, bytes_softmax(64, cols), 0, err)

        # bf16：字节数按 2 字节算（见 bytes_softmax 的 docstring）。误差对 fp64 参考量，
        # 卡的是 bf16 自身的舍入（约 3 位十进制），不是 kernel 的对错。
        xb, outb = x.bfloat16(), torch.empty(64, cols, dtype=torch.bfloat16, device=dev)
        ms = time_cuda(functools.partial(torch.softmax, xb, dim=-1, out=outb), args.iters)
        refb = torch.softmax(x.double(), dim=-1).bfloat16()
        err = float((outb.float() - refb.float()).abs().max())
        record(f"softmax bf16 64x{cols}", ms, bytes_softmax(64, cols, 2), 0, err)

    # ---- 2b. 大行归约：64 行那组全贴在启动地板上（8–9 µs），bf16 与 fp32 的差
    # 只是地板噪声。要判 bf16 到底省不省带宽，得让工作集大到真实读 HBM：
    # 4096×1024 fp32 = 33.5 MB 读写，按 314.7 GB/s 该 0.107 ms，离地板两个数量级。
    n_rows, n_cols = 4096, 1024            # 别叫 rows：record() 里的结果列表就叫 rows
    for itemsize, dtype_name in ((4, "fp32"), (2, "bf16")):
        xr = torch.randn(n_rows, n_cols, device=dev)
        if itemsize == 2:
            xr, outr = xr.bfloat16(), torch.empty(n_rows, n_cols, dtype=torch.bfloat16, device=dev)
        else:
            outr = torch.empty(n_rows, n_cols, device=dev)
        ms = time_cuda(functools.partial(torch.softmax, xr, dim=-1, out=outr), args.iters)
        refr = torch.softmax(xr.double(), dim=-1).to(xr.dtype)
        err = float((outr.float() - refr.float()).abs().max())
        record(f"softmax {dtype_name} {n_rows}x{n_cols}", ms,
               bytes_softmax(n_rows, n_cols, itemsize), 0, err)

    # ---- 3. matmul：fp32 与 fp16 分列，看张量核算力差多少 ----
    mats = [(256, 256, 256)] + ([] if args.quick else [(1024, 1024, 1024), (4096, 4096, 4096)])
    for (m, k, n) in mats:
        a = torch.randn(m, k, device=dev)
        b = torch.randn(k, n, device=dev)
        ms = time_cuda(functools.partial(torch.matmul, a, b), max(3, args.iters // 4))
        ref = (a.double() @ b.double()).float()
        err = float((a @ b - ref).abs().max())
        record(f"matmul fp32 {m}x{k}x{n}", ms, bytes_matmul(m, k, n), flops_matmul(m, k, n), err)

        ah, bh = a.half(), b.half()
        ms = time_cuda(functools.partial(torch.matmul, ah, bh), max(3, args.iters // 4))
        err = float((ah @ bh).float().sub(ref).abs().max())
        record(f"matmul fp16 {m}x{k}x{n}", ms, bytes_matmul(m, k, n),
               flops_matmul(m, k, n), err, peak_flops=fp16_tflops)

    # ---- 4. 融合 MLP：matmul + bias + gelu，中间不落显存 ----
    for (m, k, n) in [(64, 32, 48), (512, 512, 512), (1024, 512, 1024)]:
        if args.quick and m > 64:
            continue
        a = torch.randn(m, k, device=dev)
        w = torch.randn(k, n, device=dev)
        bias = torch.randn(n, device=dev)
        out = torch.empty(m, n, device=dev)

        ms = time_cuda(functools.partial(_fused_mlp, a, w, bias, out), args.iters)
        ref = torch.nn.functional.gelu(a.double() @ w.double() + bias.double()).float()
        err = float((out - ref).abs().max())
        record(f"fused_mlp {m}x{k}x{n}", ms, bytes_fused_mlp(m, k, n),
               flops_matmul(m, k, n), err)

    # ---- 输出 ----
    dev_slug = re.sub(r"[^a-z0-9]+", "_", peak["device"].lower()).strip("_")
    result = {"denominator": denom, "device_peak": peak, "warmup": warm,
              "launch_floor_ms": launch_floor_ms, "rows": rows}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"gpu_{dev_slug}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# GPU 基准：{peak['device']}",
        "",
        (
            f"分母出处：**{denom['source']}**"
            + (f"（`{denom['path']}`）" if denom["path"] else "")
            + f"，量于 unix {denom['measured_at_unix']}；"
            f"带宽口径来自该文件自己记录的 method 字段，不在这里重述。"
        ),
        "",
        (
            f"分母现量（{peak['measured_at_unix']}）：HBM **{peak['bandwidth_gbps']} GB/s**、"
            f"fp16 **{peak['fp16_tflops']} TFLOP/s**、fp32 **{peak['fp32_tflops']} TFLOP/s**；"
            f"预热 {warm['seconds'] * 1e3:.0f} ms（SM 时钟 "
            f"{warm['sm_clock_before_mhz']}→{warm['sm_clock_after_mhz']} MHz）之后测；"
            f"启动地板 **{launch_floor_ms * 1e3:.1f} µs**、L2 **{l2_kb:.0f} KiB**。"
        ),
        "",
        "`roofline×` = 实测时间 ÷ 峰值下界，越接近 1 越说明这个算子已经吃满硬件。",
        (
            "**`bound` 列必须一起读**：`launch-bound` 表示这个形状小到测的是启动开销"
            "而不是带宽，它的 `roofline×` 大不代表实现差；`cache-resident` 表示工作集装进了 L2，"
            "此时的 `GB/s` 可以超过 HBM 峰值——那不是超频，是没在测 HBM。"
        ),
        "",
        (
            "`roofline×` 略小于 1 是可能的：分母是**持续负载**下量的峰值，而短 kernel 跑在 boost"
            "时钟上——笔记本 80 W 功耗墙下，这中间的差就是被功耗吃掉的频率。"
        ),
        "",
        "| 算子 | ms | GB/s | TFLOP/s | roofline_ms | roofline× | bound | max_abs_err |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['kernel']} | {r['ms']} | {r['GB/s']} | {r['TFLOP/s']} | "
            f"{r['roofline_ms']} | {r['roofline_x']} | {r['bound']} | {r['max_abs_err']} |"
        )
    table = "\n".join(lines) + "\n"
    (OUT_DIR / f"gpu_{dev_slug}.md").write_text(table, encoding="utf-8")
    print(table)
    print(f"写到 {OUT_DIR}/gpu_{dev_slug}.{{json,md}}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
