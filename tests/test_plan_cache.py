"""执行计划缓存：放行表 / 释放表 / 批大小跨 execute 复用。

这几样只依赖 program 的指令表和缓冲区的**形状与类型**，与数据内容无关，
却被每次 execute 从头算一遍——2026-12-06 实测在小 kernel 上占 execute 的 8%。
缓存它们有三条正确性前提，三个用例各钉一条。
"""

from __future__ import annotations

import numpy as np

import gkern.compiler.codegen as codegen
from gkern.compiler import compile_kernel
from gkern.ops import elementwise, run_scale_gelu, run_vector_add

BLOCK = 1024


def _program_and_buffers(n: int = 65536):
    x = np.random.RandomState(0).rand(n).astype(np.float32)
    y = np.random.RandomState(1).rand(n).astype(np.float32)
    bufs = {"X": x, "Y": y, "OUT": np.empty_like(x)}
    prog = compile_kernel(
        elementwise.vector_add, bufs, {"n": n}, {"BLOCK": BLOCK}, (n // BLOCK,)
    )
    return prog, bufs


def test_plan_is_reused_across_calls():
    """同一个 program + 同形状的缓冲区 → 计划对象是同一个（真的复用了，不是重算）。"""
    codegen.clear_plan_cache()
    prog, bufs = _program_and_buffers()
    first = codegen._plan(prog, bufs)
    second = codegen._plan(prog, bufs)
    assert first is second, "同 program 同形状应当命中缓存"
    assert first[0] is prog, "缓存里存的必须是这个 program 本身"


def test_new_buffer_layout_rebuilds_the_plan():
    """换了缓冲区形状 → 必须重算：放行表与批大小都依赖它。"""
    codegen.clear_plan_cache()
    prog, bufs = _program_and_buffers()
    same = codegen._plan(prog, bufs)
    big = {k: np.empty(v.size * 2, dtype=v.dtype) for k, v in bufs.items()}
    other = codegen._plan(prog, big)
    assert same is not other, "缓冲区形状变了，计划必须重建"


def test_results_are_identical_with_warm_and_cold_cache():
    """缓存只影响「算多快」，不影响「算成什么」：冷热两次结果逐元素相同。"""
    x = np.random.RandomState(2).rand(65536).astype(np.float32)
    codegen.clear_plan_cache()
    cold = run_scale_gelu(x, 2.0, 256).output
    warm = run_scale_gelu(x, 2.0, 256).output
    assert np.array_equal(cold, warm)
    from gkern.ops.elementwise import reference_scale_gelu
    assert np.allclose(cold, reference_scale_gelu(x, 2.0), atol=1e-6)


def test_dead_set_is_cached_but_keyed_by_the_proven_masks():
    """死代码集合按 (nb, proven) 缓存；proven 变了必须重算。"""
    from gkern.ops import elementwise as el

    codegen.clear_plan_cache()
    n, block = 65536, 256
    x = np.random.RandomState(3).rand(n).astype(np.float32)
    bufs = {"X": x, "OUT": np.empty_like(x)}
    prog = compile_kernel(el.scale_gelu, bufs, {"n": n, "scale": 2.0},
                          {"BLOCK": block}, (n // block,))
    plan = codegen._plan(prog, bufs)
    nb = 256
    proven = codegen._proven_masks(prog, plan[1], bufs, (np.arange(nb),), nb)
    a = codegen._dead_for(plan, prog, nb, proven)
    b = codegen._dead_for(plan, prog, nb, proven)
    assert a is b, "同样的 (nb, proven) 应当复用"
    assert codegen._dead_for(plan, prog, nb, set()) is not a, "proven 不同要重算"
