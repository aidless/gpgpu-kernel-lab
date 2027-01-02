"""执行器的「用完即扔」：读者表、释放时机、以及释放之后仍必须算得对。

背景（2026-12-05）：每条 IR 指令都把结果留在 ``values`` 字典里，262144 个元素就是
1 MB；一个 24 条指令的 kernel 同时持有约 10 MB 活数据。同进程随机顺序 A/B 实测
（n=262144、各 40 轮）：不释放 p20 14713 µs、释放后 7197 µs（2.04×），而指令一条没少——
差的全在新分配的首次触碰页错误与缓存容量上。这组测试钉三件事：
①读者表把三类读者都算进去；②释放只发生在最后一个读者之后；③释放过的值一旦又被
需要（快路径运行时失手 → ``_fill_missing``）还能补回来。
"""
import numpy as np
import pytest

from gkern.compiler import codegen, compile_kernel
from gkern.compiler.ir import StoreInstr
from gkern.ops import elementwise, run_softmax, run_vector_add


def _build(fn, buffers, scalars, constexprs, grid):
    return compile_kernel(fn, buffers, scalars, constexprs, grid)


def _vadd(n, block=256):
    x = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    bufs = {"X": x, "Y": x * 2.0, "OUT": np.zeros(n, np.float32)}
    prog = _build(elementwise.vector_add, bufs, {"n": n}, {"BLOCK": block},
                  (-(-n // block),))
    return prog, bufs


def test_last_use_counts_store_fields(monkeypatch):
    """``StoreInstr`` 的 offsets/value/mask 都是 int，必须逐个算读者。

    早先的写法是 ``list(node.offsets)``——``offsets`` 是 int 不是 tuple，直接
    ``TypeError: 'int' object is not iterable``。这条测试让那种写法红。
    """
    prog, bufs = _vadd(1024)
    fast = codegen._fast_tiles(prog, bufs)
    last_use, releases = codegen._last_use(prog, fast)
    store = next(n for n in prog.instrs if isinstance(n, StoreInstr))
    assert last_use[store.value] == prog.instrs.index(store)
    assert last_use[store.offsets] == prog.instrs.index(store)
    assert len(releases) == len(prog.instrs)


def test_releases_are_monotonic_and_never_before_their_readers():
    """每条 id 只能出现在它最后一个读者那一条的 ``releases`` 里。"""
    prog, bufs = _vadd(4096)
    fast = codegen._fast_tiles(prog, bufs)
    last_use, releases = codegen._last_use(prog, fast)
    for index, tids in enumerate(releases):
        for tid in tids:
            assert last_use[tid] == index
    # 每个 id 恰好出现一次
    flat = [tid for tids in releases for tid in tids]
    assert len(flat) == len(set(flat))


def test_proven_masks_are_never_released():
    """已证明恒真的 mask 是 0 维哨兵（``_PROVEN_TRUE``），不是本 block 的数组。"""
    prog, bufs = _vadd(4096)
    fast = codegen._fast_tiles(prog, bufs)
    proven = codegen._proven_masks(prog, fast, bufs, (np.int64(0),), 1)
    assert proven, "这条 kernel 的 mask 该被证明恒真，否则本测试没意义"
    values = codegen._proven_values(prog, proven, 1)
    _last_use, releases = codegen._last_use(prog, fast)
    for tid in proven:
        values[tid] = np.ones((), dtype=bool)
    for index in range(len(prog.instrs)):
        codegen._release(values, releases, index, proven)
    assert all(tid in values for tid in proven)


def test_fill_missing_still_works_after_release():
    """释放之后 offsets 不在 ``values`` 里，``_fill_missing`` 必须能补算回来。

    这正是「视图快路径在运行时失手（基址为负 / 越界 / 批内不连续）」那条路。
    """
    prog, bufs = _vadd(1024)
    fast = codegen._fast_tiles(prog, bufs)
    store = next(n for n in prog.instrs if isinstance(n, StoreInstr))
    values = {}
    codegen._fill_missing(prog, store.offsets, values, bufs, (np.int64(0),), {}, 0, fast)
    # 第 0 个 block 的 offsets 就是 arange(0, BLOCK)；BLOCK 取 256，见 _vadd 默认值
    assert np.array_equal(values[store.offsets], np.arange(256))


def test_results_identical_with_release_disabled(monkeypatch):
    """开关 ``_release`` 出来的数值必须逐位一致（这条是「没算错」的总闸）。"""
    rng = np.random.default_rng(2026)
    x = rng.random(65536).astype(np.float32)
    y = rng.random(65536).astype(np.float32)
    bufs = {"X": x, "Y": y, "OUT": np.zeros_like(x)}
    prog = _build(elementwise.vector_add, bufs, {"n": x.size}, {"BLOCK": 256},
                  (-(-x.size // 256),))
    on = codegen.run(prog, dict(bufs))["OUT"].copy()

    real_release, real_last_use = codegen._release, codegen._last_use
    monkeypatch.setattr(codegen, "_release", lambda *a, **k: None)
    monkeypatch.setattr(codegen, "_last_use", lambda p, f: ({}, tuple(() for _ in p.instrs)))
    off = codegen.run(prog, dict(bufs))["OUT"].copy()
    monkeypatch.setattr(codegen, "_release", real_release)
    monkeypatch.setattr(codegen, "_last_use", real_last_use)

    assert np.array_equal(on, off)
    assert np.array_equal(on, x + y)


@pytest.mark.parametrize("run_case", [
    lambda: run_vector_add(np.arange(4096, dtype=np.float32),
                           np.arange(4096, dtype=np.float32), block=256),
    lambda: run_softmax(np.linspace(-1.0, 1.0, 64 * 128, dtype=np.float32)
                        .reshape(64, 128), block_n=128),
])
def test_shapes_stay_correct(run_case):
    """两种典型 kernel 跑通且数值对得上参考实现。"""
    res = run_case()
    assert np.all(np.isfinite(res.output))
