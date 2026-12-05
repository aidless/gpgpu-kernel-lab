"""编译器子包：Triton 风格 DSL → IR → pass → 执行/代价分析。

对外最常用的两个入口：

.. code-block:: python

    from gkern import compiler as gc

    prog = gc.compile_kernel(my_kernel, buffers, scalars, constexprs, grid=(4,))
    out = gc.run(my_kernel, buffers, scalars, constexprs, grid=(4,))
    cost = gc.costmodel.analyze(prog)
"""

import os
from typing import Any, Dict, Sequence

import numpy as np

from . import codegen, costmodel, dsl, passes
from .dsl import (
    Ptr,
    arange,
    broadcast,
    cast,
    expand_dims,
    zeros,
    constexpr,
    dot,
    exp,
    full,
    jit,
    load,
    log,
    max,          # noqa: A004 - 对齐 Triton 的 tl.max
    maximum,
    program_id,
    rsqrt,
    sqrt,
    store,
    sum,          # noqa: A004
    tanh,
    trace,
    where,
)
from .ir import Program, StoreInstr, Tile
from .passes import TuneResult, autotune, fuse_programs

__all__ = [
    "Ptr", "Tile", "Program", "StoreInstr",
    "jit", "constexpr", "trace",
    "program_id", "arange", "load", "store",
    "exp", "log", "sqrt", "rsqrt", "tanh", "maximum", "where", "full",
    "sum", "max", "dot", "broadcast", "cast", "expand_dims", "zeros",
    "codegen", "costmodel", "passes", "dsl",
    "autotune", "fuse_programs", "TuneResult",
    "compile_kernel", "run", "clear_trace_cache",
]


_TRACE_CACHE: Dict[tuple, Program] = {}
_TRACE_CACHE_LIMIT = 256


def _trace_key(fn, buffers: Dict[str, np.ndarray], scalars: Dict[str, Any],
               constexprs: Dict[str, Any], grid: Sequence[int], num_warps: int) -> tuple:
    """缓存键：kernel 身份 + 每个缓冲区的 (形状, dtype) + 标量 + 常量 + grid。

    **不含缓冲区的内容**——追踪只读形状与 dtype（:func:`trace` 里 ``Ptr`` 就是这么建的），
    所以同一组形状的两次调用可以共用一份 IR。这一点也被测试钉着：同一份 IR 换一组数据
    重新执行，结果必须和重新编译的一致。
    """
    return (
        getattr(fn, "__module__", ""), getattr(fn, "__qualname__", repr(fn)),
        tuple(sorted((name, tuple(np.shape(arr)), np.asarray(arr).dtype.str)
                     for name, arr in buffers.items())),
        tuple(sorted((k, v) for k, v in scalars.items())),
        tuple(sorted((k, repr(v)) for k, v in constexprs.items())),
        tuple(int(g) for g in grid), int(num_warps),
    )


def clear_trace_cache() -> None:
    """清空追踪缓存（测试用）。"""
    _TRACE_CACHE.clear()


def compile_kernel(fn, buffers, scalars=None, constexprs=None,
                   grid=(1,), num_warps: int = 4) -> Program:
    """把一个 DSL kernel 追踪成 IR（不执行）。

    同样的 kernel + 同样的形状/dtype/标量/常量走缓存：追踪一次约 **189 µs**（本机实测），
    而 ``vector_add`` 65536 元素整条调用才 1.3 ms——不缓存等于每次白花 14%。
    小形状上更夸张（4096 元素时追踪比执行还贵）。

    缓存返回的是**同一份 :class:`Program`**：执行阶段只读它（``_fast_tiles``/``_dead_tiles``
    都是当场现算的局部表），所以共用是安全的；反过来，想拿返回的 Program 当草稿改的人
    请自己 ``copy.deepcopy``。``GKERN_NO_TRACE_CACHE=1`` 可关掉缓存（调试用）。
    """
    if os.environ.get("GKERN_NO_TRACE_CACHE"):
        return trace(fn, buffers, scalars or {}, constexprs or {}, grid, num_warps=num_warps)
    scalars = scalars or {}
    constexprs = constexprs or {}
    key = _trace_key(fn, buffers, scalars, constexprs, grid, num_warps)
    hit = _TRACE_CACHE.get(key)
    if hit is not None:
        return hit
    program = trace(fn, buffers, scalars, constexprs, grid, num_warps=num_warps)
    if len(_TRACE_CACHE) >= _TRACE_CACHE_LIMIT:      # 简单的 FIFO 淘汰：键很少见，够用
        _TRACE_CACHE.pop(next(iter(_TRACE_CACHE)))
    _TRACE_CACHE[key] = program
    return program


def run(fn, buffers, scalars=None, constexprs=None, grid=(1,),
        num_warps: int = 4) -> dict:
    """追踪并执行，返回输出缓冲区字典。"""
    program = compile_kernel(fn, buffers, scalars, constexprs, grid, num_warps)
    return codegen.run(program, buffers)
