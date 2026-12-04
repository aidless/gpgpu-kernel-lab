#!/usr/bin/env python3
"""benchmarks/device_peak.py — 现量本机 GPU 的「可达到峰值」，给百分比当分母。

为什么要单独一个脚本
--------------------
FlashMLA 报性能的口径是「425 TFlops（98.5% 硬件极限）」——**百分比才是别人
能判断的东西**，裸 TFLOPs 没有参照系。但分母不能抄规格书：

* 规格书峰值是理论值，消费级卡在笔记本功耗墙下永远达不到；
* 用规格书当分母，所有效率数都会系统性偏低，读者会误判为「实现很差」。

所以这里现量三个分母，并把**测量方法**一起写进 JSON，别人可以复算：

1. ``bandwidth_gbps``   —— 大块 ``copy_``，口径 = 2×字节数/时间（读+写）；
2. ``fp16_tflops``      —— 4096³ cuBLAS matmul；
3. ``fp32_tflops``      —— 同上，fp32（不启用 TF32）。

非空性
------
:func:`positive` 是这套脚本的门：任何测量 <= 0 一律抛异常而不是记 0。本机
跑不出 GPU 时脚本以退出码 3 结束（fail-closed），绝不写一份「全 0」的结果
让人误读成「测过了」。``--selftest`` 注入一个 0 证明这道门会红。

用法：
    python3 benchmarks/device_peak.py            # 量并写 results/device_peak.json
    python3 benchmarks/device_peak.py --json     # 只打印
    python3 benchmarks/device_peak.py --selftest # 证明门会红
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import pathlib
import subprocess
import sys
import time

OUT_DIR = pathlib.Path(__file__).resolve().parent / "results"

# 测量口径（写进 JSON，读者可复算）
METHOD = {
    "bandwidth_gbps": (
        "torch Tensor.copy_ on fp32 buffers, sweep 64/256/512/1024 MiB, "
        "take max of 2*bytes/elapsed, CUDA events"
    ),
    "fp16_tflops": "cuBLAS matmul 4096x4096x4096 fp16, 2*n^3/elapsed, CUDA events",
    "fp32_tflops": "cuBLAS matmul 4096x4096x4096 fp32 (TF32 off), 2*n^3/elapsed, CUDA events",
    "clock_state": (
        "nvidia-smi sampled BEFORE and AFTER the load; the SM clock rises under load, "
        "so neither endpoint is the in-run clock"
    ),
}


def positive(value: float, name: str) -> float:
    """测量门：任何非正值都说明这次没测到东西，必须红。"""
    if not isinstance(value, (int, float)) or math.isnan(value) or value <= 0:
        raise ValueError(f"测量 {name} 得到非正值 {value!r}：这次没有真的测到，拒绝写结果")
    return float(value)


def _require_cuda():
    import torch

    if not torch.cuda.is_available():
        print("device_peak: 没有可用 CUDA 设备（fail-closed，不写结果）", file=sys.stderr)
        raise SystemExit(3)
    return torch


def _time_gpu(fn, iters: int, warmup: int = 3) -> float:
    """CUDA events 计时，返回单次秒数。取 iters 次平均。"""
    torch = _require_cuda()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000.0 / iters


def measure_bandwidth_gbps(
    sizes_mib: tuple[int, ...] = (64, 256, 512, 1024),
    iters: int = 20,
) -> float:
    """扫多个工作集取**最大值**——「峰值」的语义就是这套硬件能做到的最好成绩。

    单一尺寸会低估：小尺寸受启动开销压，尺寸过大又会因时钟回落变慢。
    """
    torch = _require_cuda()
    best = 0.0
    for mib in sizes_mib:
        n = mib * 1024 * 1024 // 4
        a = torch.empty(n, dtype=torch.float32, device="cuda")
        b = torch.empty(n, dtype=torch.float32, device="cuda")
        dt = _time_gpu(functools.partial(b.copy_, a), iters)
        best = max(best, 2 * n * 4 / dt / 1e9)
        del a, b
    return positive(best, "bandwidth_gbps")


def measure_matmul_tflops(dtype_name: str = "fp16", n: int = 4096, iters: int = 20) -> float:
    torch = _require_cuda()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype_name]
    if dtype_name == "fp32":
        torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    dt = _time_gpu(lambda: a @ b, iters)
    return positive(2 * n ** 3 / dt / 1e12, f"{dtype_name}_tflops")


def _clock_state() -> dict:
    """记下测量时的时钟/功耗/温度——分母只在同一时钟状态下可比。

    注意：SM 频率在空载时会被压到几百 MHz，满载才升到 boost。所以这里采的
    「前后两个端点」都不是装载期间的频率，别把 937 MHz 误读成「跑的时候只有 937」。
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {"nvidia_smi": "unavailable"}
    sm, mem, power, temp = (p.strip() for p in out.split(","))
    return {"sm_clock_mhz": int(sm), "mem_clock_mhz": int(mem),
            "power_w": float(power), "temperature_c": int(temp)}


def measure_all() -> dict:
    torch = _require_cuda()
    props = torch.cuda.get_device_properties(0)
    result = {
        "device": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "total_memory_mib": round(props.total_memory / 1024 / 1024),
        "torch_version": torch.__version__,
        "measured_at_unix": round(time.time()),
        "method": METHOD,
    }
    result["clock_state_before"] = _clock_state()
    result["bandwidth_gbps"] = round(measure_bandwidth_gbps(), 1)
    result["fp16_tflops"] = round(measure_matmul_tflops("fp16"), 2)
    result["bf16_tflops"] = round(measure_matmul_tflops("bf16"), 2)
    result["fp32_tflops"] = round(measure_matmul_tflops("fp32"), 2)
    result["clock_state_after"] = _clock_state()
    return result


def _selftest() -> int:
    """证明这道门会红：非正值必须抛，且不能悄悄写成 0。"""
    failures = []
    for bad in (0, -1.0, float("nan")):
        try:
            positive(bad, "selftest")
        except ValueError:
            continue
        failures.append(bad)
    if failures:
        print(f"selftest FAILED: 这些值没有被拒绝 {failures}", file=sys.stderr)
        return 1
    # 正路必须过
    if positive(314.5, "selftest") != 314.5:
        print("selftest FAILED: 正常值被误拒", file=sys.stderr)
        return 1
    print("selftest ok: 0 / -1 / nan 全部被拒，正常值放行")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="只打印，不写文件")
    parser.add_argument("--selftest", action="store_true", help="证明测量门会红")
    args = parser.parse_args()

    if args.selftest:
        return _selftest()

    data = measure_all()
    text = json.dumps(data, ensure_ascii=False, indent=2)
    print(text)
    if not args.json:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / "device_peak.json"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"\n写到 {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
