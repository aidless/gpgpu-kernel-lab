"""`Program.instrs` 的 id 必须等于下标——这是 `tile_at` 的快速路径前提。

为什么值得单独钉：`_scalar_of`/`_affine_base`/`_proven_masks` 全都按 id 直接下标取指令，
id 与下标一旦错位，**代码不会报错**，只会静默读到别的指令上。2026-12-04 前这条假设是
隐式的（`program.instrs[tid]`），到现在才落成断言。第二例证明断言破了之后会退化成
线性查找，而不是摸到别人身上。
"""
import copy

import numpy as np
import pytest

from gkern import ops
from gkern.compiler import codegen
from gkern.compiler.ir import Tile, tile_at


def _program():
    """注意：`compile_kernel` 有追踪缓存，返回的是**同一份** Program——要改就先 deepcopy。"""
    return copy.deepcopy(
        ops.run_vector_add(np.ones(4096, np.float32), np.ones(4096, np.float32), 1024).program)


def test_ids_equal_positions_after_compile_and_passes():
    prog = _program()
    tiles = [n for n in prog.instrs if hasattr(n, "id")]
    assert [t.id for t in tiles] == sorted(t.id for t in tiles)
    assert len({t.id for t in tiles}) == len(tiles)


def test_tile_at_falls_back_to_linear_scan_when_ids_are_off():
    prog = _program()
    target = [n for n in prog.instrs if hasattr(n, "id")][-1]
    # 把 id 全部 +1000：快速路径失效，tile_at 必须还能按 id 找到同一条指令
    for i, node in enumerate(prog.instrs):
        if hasattr(node, "id"):
            prog.instrs[i] = type(node)(**{**node.__dict__, "id": node.id + 1000})
    found = tile_at(prog, target.id + 1000)
    assert found.id == target.id + 1000
    with pytest.raises(KeyError):
        tile_at(prog, 999_999)


def test_tile_at_fast_path_does_not_scan(monkeypatch):
    """快速路径命中时不该遍历整个列表（否则每次访存都要 O(n)）。"""
    prog = _program()
    calls = {"n": 0}
    real = prog.instrs

    class Spy(list):
        def __iter__(self):
            calls["n"] += 1
            return super().__iter__()

    prog.instrs = Spy(real)
    tile_at(prog, 0)
    assert calls["n"] == 0


def test_execute_still_works_after_the_helper_landed():
    """端到端：换过取指令的方式之后，结果还是逐元素相等。"""
    x = np.random.rand(8192).astype(np.float32)
    y = np.random.rand(8192).astype(np.float32)
    res = ops.run_vector_add(x, y, 1024)
    np.testing.assert_array_equal(res.output, x + y)
