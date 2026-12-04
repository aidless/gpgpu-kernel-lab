"""边界与漏洞回归（2026-12-04 五问审计第三问产出）。

每条都对应 `notes/five-questions-2026-12-04.md` 里一个带复现的问题：
- `DivergenceReport.efficiency` 曾在 warp_size≠32 时按 32 算分母（少算 4 倍效率）；
- 零宽输入（N=0）曾一路走到执行器才以 IndexError 崩掉，而不是给出定义好的行为。

跑法：``PYTHONPATH=src python3 -m pytest tests/test_edge_cases.py -q``
"""

from __future__ import annotations

import numpy as np
import pytest

import numpy as np

from gkern.gpgpu.device import Device, DeviceInfo
from gkern.gpgpu.kernel import launch
from gkern.gpgpu.warp import DivergenceReport, Warp
from gkern.ops import run_layernorm, run_softmax


def test_divergence_report_efficiency_uses_the_actual_warp_size():
    """warp_size=8 的 warp 全活跃 → 整份报告的效率必须是 1.0，不是 0.25。"""
    dev = Device(DeviceInfo(warp_size=8))
    res = launch(lambda ctx: ctx.warp.op(), {}, grid=(1,), block=(8,), device=dev)
    assert res.report.instructions > 0
    assert res.report.efficiency == pytest.approx(1.0)
    assert res.report.as_dict()["efficiency"] == 1.0


def test_divergence_report_efficiency_matches_warp_trace_for_mixed_warps():
    """报告口径必须等于各 warp trace 的加权平均，与 warp_size 无关。"""
    report = DivergenceReport()
    for size, active in ((8, [1, 1, 0, 0, 0, 0, 0, 0]), (32, [1] * 8 + [0] * 24)):
        w = Warp("w", size=size)
        w.mask = np.asarray(active, dtype=bool)
        w.op()  # 一条指令，活跃 lane = sum(mask)
        w.finish()
        report.add(w.trace)
    # 两个 warp 的「有效 lane 槽 / 发射 lane 槽」都是 0.25，与 size 无关
    assert report.efficiency == pytest.approx(0.25)


def test_softmax_rejects_zero_width_rows():
    with pytest.raises(ValueError, match="N"):
        run_softmax(np.zeros((3, 0), dtype=np.float32))


def test_layernorm_rejects_zero_width_rows():
    with pytest.raises(ValueError, match="N"):
        run_layernorm(np.zeros((3, 0), dtype=np.float32),
                      np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
