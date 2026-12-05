"""追踪缓存：同一形状共用 IR，但**结果必须与不缓存时逐元素相同**。

这是缓存类改动的固定三件：①命中真的省时间；②换一组数据重跑结果不变（缓存只按形状/dtype
建键，不按内容）；③不同形状/dtype/常量不会串（串了就是静默错结果，比慢严重得多）。
"""
import copy

import numpy as np

from gkern import compiler as gc
from gkern import ops


def setup_function(_):
    gc.clear_trace_cache()


def test_same_shape_hits_the_cache_and_returns_the_same_program():
    x = np.ones(4096, np.float32)
    y = np.ones(4096, np.float32)
    r1 = ops.run_vector_add(x, y, 1024)
    r2 = ops.run_vector_add(x, y, 1024)
    assert r1.program is r2.program           # 命中：同一份 IR


def test_cached_ir_reused_with_different_data_gives_the_same_result():
    x1 = np.random.rand(4096).astype(np.float32)
    y1 = np.random.rand(4096).astype(np.float32)
    x2 = np.random.rand(4096).astype(np.float32)
    y2 = np.random.rand(4096).astype(np.float32)
    ops.run_vector_add(x1, y1, 1024)
    got = ops.run_vector_add(x2, y2, 1024).output          # 第二次走缓存里的 IR
    np.testing.assert_array_equal(got, x2 + y2)


def test_different_shapes_and_constexprs_do_not_collide():
    a = ops.run_vector_add(np.ones(1024, np.float32), np.ones(1024, np.float32), 1024)
    b = ops.run_vector_add(np.ones(4096, np.float32), np.ones(4096, np.float32), 1024)
    c = ops.run_vector_add(np.ones(4096, np.float32), np.ones(4096, np.float32), 512)
    assert a.program is not b.program
    assert b.program is not c.program
    np.testing.assert_array_equal(b.output, np.full(4096, 2.0, np.float32))


def test_env_switch_disables_the_cache(monkeypatch):
    x = np.ones(1024, np.float32)
    y = np.ones(1024, np.float32)
    r1 = ops.run_vector_add(x, y, 1024)
    monkeypatch.setenv("GKERN_NO_TRACE_CACHE", "1")
    r2 = ops.run_vector_add(x, y, 1024)
    assert r1.program is not r2.program
