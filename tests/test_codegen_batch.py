"""整批执行（``codegen.execute(strategy="auto")``）与逐 block 执行的对拍。

批量执行是「同一条 IR 指令一次作用在整批 block 上」的加速路径，
2026-12-04 引入（见 notes/five-questions-2026-12-04.md 第一节）。它只允许
改变 block 之间的执行顺序，**数值结果必须逐元素完全相同**——这里就是那道闸。

跑法：``PYTHONPATH=src python3 -m pytest tests/test_codegen_batch.py -q``
"""

from __future__ import annotations

import numpy as np
import pytest

from gkern.compiler import codegen, compile_kernel
from gkern.ops import elementwise, matmul, softmax


def _both(fn, buffers, scalars, constexprs, grid):
    """同一份程序跑两条路径，返回 (输出1, 输出2, 是否走了批量路径)。"""
    prog = compile_kernel(fn, buffers, scalars, constexprs, grid)
    b1 = {k: np.array(v, copy=True) for k, v in buffers.items()}
    b2 = {k: np.array(v, copy=True) for k, v in buffers.items()}
    codegen.execute(prog, b1, strategy="block")
    codegen.execute(prog, b2, strategy="auto")
    return b1, b2, codegen._can_batch(prog)


def _assert_same(b1, b2):
    for key in b1:
        np.testing.assert_array_equal(np.asarray(b1[key]), np.asarray(b2[key]),
                                      err_msg=f"缓冲区 {key} 两条路径结果不同")


@pytest.mark.parametrize("n,block", [(4096, 256), (262144, 256), (1000, 256)])
def test_vector_add_matches(n, block):
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal(n).astype(np.float32), rng.standard_normal(n).astype(np.float32)
    bufs = {"X": x, "Y": y, "OUT": np.zeros(n, np.float32)}
    b1, b2, batched = _both(elementwise.vector_add, bufs, {"n": n}, {"BLOCK": block},
                             (-(-n // block),))
    assert batched
    _assert_same(b1, b2)


@pytest.mark.parametrize("tile", [16, 32, 64])
def test_matmul_matches(tile):
    rng = np.random.default_rng(1)
    a = rng.standard_normal((128, 128)).astype(np.float32)
    b = rng.standard_normal((128, 128)).astype(np.float32)
    bufs = {"A": a, "B": b, "C": np.zeros((128, 128), np.float32)}
    b1, b2, batched = _both(matmul.matmul_tiled, bufs, {"M": 128, "N": 128},
                            {"BM": tile, "BN": tile, "BK": 16, "K": 128},
                            (128 // tile, 128 // tile))
    assert batched
    _assert_same(b1, b2)


def test_matmul_ragged_edges_match():
    """M/N 不是 tile 整数倍时靠掩码收尾，两条路径也必须一致。"""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((100, 64)).astype(np.float32)
    b = rng.standard_normal((64, 70)).astype(np.float32)
    bufs = {"A": a, "B": b, "C": np.zeros((100, 70), np.float32)}
    b1, b2, batched = _both(matmul.matmul_tiled, bufs, {"M": 100, "N": 70},
                            {"BM": 32, "BN": 32, "BK": 16, "K": 64}, (4, 3))
    assert batched
    _assert_same(b1, b2)


def test_bias_gelu_broadcast_matches():
    """(BM,BN) + (BN,) 的广播：批量路径曾在 batch 轴之后补错位置而静默算错。"""
    rng = np.random.default_rng(3)
    c = rng.standard_normal((64, 64)).astype(np.float32)
    bias = rng.standard_normal(64).astype(np.float32)
    bufs = {"C": c, "BIAS": bias, "OUT": np.zeros((64, 64), np.float32)}
    b1, b2, batched = _both(matmul.bias_gelu_epilogue, bufs, {"M": 64, "N": 64},
                            {"BM": 32, "BN": 32}, (2, 2))
    assert batched
    _assert_same(b1, b2)


@pytest.mark.parametrize("m,n,block_n", [(64, 1024, 1024), (37, 1000, 1024)])
def test_softmax_and_layernorm_match(m, n, block_n):
    rng = np.random.default_rng(4)
    x = rng.standard_normal((m, n)).astype(np.float32)
    w = rng.standard_normal(n).astype(np.float32)
    bs = rng.standard_normal(n).astype(np.float32)
    for fn, scalar in ((softmax.softmax_rows, {"M": m, "N": n}),
                       (softmax.layernorm_rows, {"M": m, "N": n, "eps": 1e-5})):
        bufs = ({"X": x, "Y": np.zeros_like(x)} if fn is softmax.softmax_rows
                else {"X": x, "W": w, "B": bs, "Y": np.zeros_like(x)})
        b1, b2, batched = _both(fn, bufs, scalar, {"BLOCK_N": block_n}, (m,))
        assert batched
        _assert_same(b1, b2)


def test_smem_program_falls_back():
    """共享内存是「每 block 一份」，整批执行不适用 → 必须退回逐 block。"""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((64, 64)).astype(np.float32)
    b = rng.standard_normal((64, 64)).astype(np.float32)
    bufs = {"A": a, "B": b, "C": np.zeros((64, 64), np.float32)}
    b1, b2, batched = _both(matmul.matmul_smem, bufs, {"M": 64, "N": 64},
                            {"BM": 32, "BN": 32, "BK": 16, "K": 64, "PAD": 0}, (2, 2))
    assert not batched
    _assert_same(b1, b2)


def test_single_block_program_falls_back():
    """只有一个 block 时批量化没有收益，走逐 block 路径（也避免 batch 轴 = 1 的浪费）。"""
    rng = np.random.default_rng(6)
    x = rng.standard_normal(256).astype(np.float32)
    bufs = {"X": x, "Y": x, "OUT": np.zeros(256, np.float32)}
    b1, b2, batched = _both(elementwise.vector_add, bufs, {"n": 256}, {"BLOCK": 256}, (1,))
    assert not batched
    _assert_same(b1, b2)


def test_batch_matches_reference_values():
    """批量路径不只是「与另一条路径自洽」，还要与 float64 参考实现对得上。"""
    rng = np.random.default_rng(7)
    a = rng.standard_normal((96, 64)).astype(np.float32)
    b = rng.standard_normal((64, 80)).astype(np.float32)
    bufs = {"A": a, "B": b, "C": np.zeros((96, 80), np.float32)}
    _, b2, batched = _both(matmul.matmul_tiled, bufs, {"M": 96, "N": 80},
                           {"BM": 32, "BN": 32, "BK": 16, "K": 64}, (3, 3))
    assert batched
    np.testing.assert_allclose(b2["C"], matmul.reference_matmul(a, b), rtol=1e-5, atol=1e-4)
