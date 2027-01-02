"""``benchmarks/gpu_bench.py`` 的纯函数测试——不需要 GPU。

为什么这些断言值得存在
----------------------
``gpu_bench`` 的表里每个数都是「bytes ÷ 时间」算出来的，bytes 又是本文件自己
写的解析式。**解析式错了，表会照样漂亮**，只是口径偷偷换了。所以这里钉三件事：

1. 字节/FLOP 解析式的算术是对的（手算几个小 case）；
2. 解析式与 ``gkern`` 代价模型的口径对得上（``check_accounting`` 真跑一遍）；
3. ``classify`` 三档都能被造出来——尤其 ``cache-resident``，否则那段分支是装饰。
"""

from __future__ import annotations

import pathlib
import sys
from unittest.mock import patch

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
# Keep the local triton/ script directory out of PyTorch's package discovery.
with patch.object(sys, "path", [str(ROOT / "benchmarks"), *sys.path]):
    import gpu_bench


def test_bytes_formulas_are_hand_checkable():
    # 1024 个 fp32、2 个输入 1 个输出 → 3 × 1024 × 4
    assert gpu_bench.bytes_elementwise(1024, n_in=2) == 3 * 1024 * 4
    # 归约：读一次写一次
    assert gpu_bench.bytes_softmax(64, 256) == 2 * 64 * 256 * 4
    # 读 A、读 B、写 C
    assert gpu_bench.bytes_matmul(64, 32, 16) == (64 * 32 + 32 * 16 + 64 * 16) * 4
    assert gpu_bench.flops_matmul(64, 32, 16) == 2 * 64 * 32 * 16
    # 融合：中间激活不落显存，只多读一个 bias
    assert gpu_bench.bytes_fused_mlp(8, 4, 2) == (8 * 4 + 4 * 2 + 2 + 8 * 2) * 4


def test_accounting_matches_the_cost_model():
    """解析式与 gkern 代价模型必须同口径——不同就说明有人悄悄改了约定。"""
    gpu_bench.check_accounting()


@pytest.mark.parametrize(
    "ms,working_set_b,nflops,expect",
    [
        (0.005, 4 << 20, 0, "launch-bound"),      # 5 µs < 3×地板(13.5)
        (10.0, 1 << 20, 0, "cache-resident"),      # 1 MiB 装进 3 MiB L2
        (10.0, 64 << 20, 1 << 12, "bandwidth-bound"),  # 几乎不算，纯搬数
        (10.0, 64 << 20, 10 ** 11, "compute-bound"),   # 极重的算力
    ],
)
def test_classify_produces_every_label(ms, working_set_b, nflops, expect):
    got = gpu_bench.classify(
        ms=ms,
        working_set_b=working_set_b,
        nflops=nflops,
        peak_flops=4.5e12,
        bw=3.1e11,
        l2_b=3 * 1024 * 1024,
        launch_floor_ms=0.0135,
    )
    assert got == expect, f"classify 判成 {got}，期望 {expect}"


def test_p90_over_p50_catches_timeslicing():
    """争用门的统计部分：干净卡样本要放行，半数被拖慢的样本要判红。"""
    clean = [0.20, 0.21, 0.20, 0.22, 0.21, 0.20, 0.21, 0.20, 0.22, 0.21, 0.20, 0.21]
    contended = [0.20, 0.21, 0.20, 0.65, 0.21, 1.40, 0.20, 0.22, 0.21, 0.98, 0.20, 0.21]
    assert gpu_bench.p90_over_p50(clean) < 1.6
    assert gpu_bench.p90_over_p50(contended) > 1.6
    # 全零（没测到）不能伪装成「很稳」
    assert gpu_bench.p90_over_p50([0.0, 0.0]) == float("inf")


def test_load_peak_rejects_wrong_device(tmp_path):
    """换卡沿用旧分母是最典型的口径漂移，必须拒绝。"""
    import json
    import time

    p = tmp_path / "peak.json"
    p.write_text(
        json.dumps({"device": "Tesla T4", "measured_at_unix": time.time()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="换卡"):
        gpu_bench.load_peak(p, "NVIDIA GeForce RTX 3060 Laptop GPU")


def test_load_peak_rejects_stale_denominator(tmp_path):
    import json
    import time

    p = tmp_path / "peak.json"
    p.write_text(
        json.dumps({"device": "X", "measured_at_unix": time.time() - 3600 * 48}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="小时前"):
        gpu_bench.load_peak(p, "X", max_age_h=24)
