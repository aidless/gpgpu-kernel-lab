"""仿射快速路径的判据与等价性。

三条：①静态判据只认连续块；②放行的 tile 真走视图（不然「快」无法解释）；③走不走
视图，数值必须逐元素一致，越界时一律退回花纹下标。
"""
import numpy as np
import pytest
from gkern.compiler import codegen, compile_kernel, constexpr, jit
from gkern.compiler.ir import Affine
from gkern.ops import elementwise, softmax


def _build(fn, buffers, scalars, constexprs, grid):
    return compile_kernel(fn, buffers, scalars, constexprs, grid)


def _vadd(n, block=256):
    x = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    bufs = {"X": x, "Y": x * 2.0, "OUT": np.zeros(n, np.float32)}
    return _build(elementwise.vector_add, bufs, {"n": n}, {"BLOCK": block},
                  (-(-n // block),)), bufs


@pytest.mark.parametrize("aff,shape,want", [
    (Affine(const=0, axis=(4 * 8, 8, 1)), (4, 4, 8), 128),    # 连续块：C 序步长
    (Affine(const=0, axis=(8, 1)), (4, 8), 32),               # 二维连续
    (Affine(const=0, axis=(64, 1)), (16, 16), None),          # 行跨度对不上：跨步
    (Affine(const=0, axis=(4 * 8, 4, 1)), (4, 4, 8), None),   # 步长不是 C 序
    (Affine(const=0, axis=(4 * 8, 8)), (4, 4, 8), None),      # 轴数不够
    (None, (4,), None),
])
def test_affine_span_only_accepts_contiguous(aff, shape, want):
    assert codegen._affine_span(aff, shape) == want


def test_fast_tiles_admits_contiguous_and_rejects_strided():
    prog, bufs = _vadd(65536)
    assert codegen._fast_tiles(prog, bufs), "vector_add 的 offsets 该被放行"
    # 分块 matmul 的每个 tile 都是「整行连续的 16 列、行跨度 64」→ 真跨步，必须拒
    mm = __import__("gkern.ops.matmul", fromlist=["x"]).matmul_tiled
    matmul_bufs = {"A": np.zeros((64, 64), np.float32), "B": np.zeros((64, 64), np.float32),
                   "C": np.zeros((64, 64), np.float32)}
    matmul_prog = _build(mm, matmul_bufs, {"M": 64, "N": 64},
                         {"BM": 16, "BN": 16, "BK": 16, "K": 64}, (4, 4))
    assert codegen._fast_tiles(matmul_prog, matmul_bufs) == {}, "跨步的 matmul 不该放行"


def test_fast_path_is_actually_taken_when_large():
    """大用例必须真走视图，否则「快」只是没被测量到。"""
    seen = []
    real = codegen._affine_view

    def spy(*a, **kw):
        view = real(*a, **kw)
        seen.append(view is not None)
        return view

    prog, bufs = _vadd(65536)
    codegen._affine_view = spy
    try:
        codegen.execute(prog, {k: v.copy() for k, v in bufs.items()})
    finally:
        codegen._affine_view = real
    assert seen and all(seen), "65536 元素（256 KiB）该走视图"


def test_small_batch_stays_on_gather_path():
    seen = []
    real = codegen._affine_view

    def spy(*a, **kw):
        seen.append(True)          # 判据没过根本不会调到这里
        return real(*a, **kw)

    prog, bufs = _vadd(4096, block=256)
    codegen._affine_view = spy
    try:
        codegen.execute(prog, {k: v.copy() for k, v in bufs.items()})
    finally:
        codegen._affine_view = real
    assert not seen, "4096 元素（16 KiB）低于门槛，不该造视图"


@pytest.mark.parametrize("fn,bufs,scalars,ce,grid,out", [
    (elementwise.vector_add, None, {"n": 262144}, {"BLOCK": 1024}, (256,), "OUT"),
    (elementwise.scale_gelu, None, {"n": 65536, "scale": 1.7}, {"BLOCK": 256}, (256,), "OUT"),
    (softmax.softmax_rows, None, {"M": 64, "N": 1024}, {"BLOCK_N": 1024}, (64,), "Y"),
])
def test_auto_matches_block_strategy(fn, bufs, scalars, ce, grid, out):
    rng = np.random.default_rng(7)
    if out == "OUT" and scalars.get("n"):
        n = scalars["n"]
        base = {"X": rng.standard_normal(n).astype(np.float32),
                "OUT": np.zeros(n, np.float32)}
        if "Y" in fn.__code__.co_varnames:
            base["Y"] = rng.standard_normal(n).astype(np.float32)
    else:
        base = {"X": rng.standard_normal((64, 1024)).astype(np.float32),
                "Y": np.zeros((64, 1024), np.float32)}
    prog = _build(fn, base, scalars, dict(ce), grid)
    got = {k: v.copy() for k, v in base.items()}
    want = {k: v.copy() for k, v in base.items()}
    codegen.execute(prog, got, strategy="auto")
    codegen.execute(prog, want, strategy="block")
    assert np.array_equal(got[out], want[out])


def test_out_of_bounds_falls_back_to_masked_gather():
    """仿射成立但地址整段越界时必须退回，且两条路给出同样的 other 值。"""
    from gkern.compiler.dsl import arange, load, store

    @jit
    def shifted(X, OUT, n, BLOCK: constexpr):
        off = arange(0, BLOCK) + n          # 全部落在缓冲区之外
        store(OUT, arange(0, BLOCK), load(X, off, other=7.0))

    n = 4096
    base = {"X": np.arange(n, dtype=np.float32), "OUT": np.zeros(n, np.float32)}
    prog = _build(shifted, base, {"n": n}, {"BLOCK": 1024}, (4,))
    got = {k: v.copy() for k, v in base.items()}
    want = {k: v.copy() for k, v in base.items()}
    codegen.execute(prog, got, strategy="auto")
    codegen.execute(prog, want, strategy="block")
    assert np.array_equal(got["OUT"], want["OUT"])
    # 每个 block 的 arange(0, BLOCK) 都从 0 起算，所以只有头 1024 个槽被写
    assert np.all(got["OUT"][:1024] == 7.0)


def test_clone_rebuilds_affine_table():
    from gkern.compiler import passes

    prog, bufs = _vadd(65536)
    cloned = passes.strip(prog) if hasattr(passes, "strip") else prog.clone()
    table = codegen._fast_tiles(cloned, bufs)
    assert table, "clone 之后放行表不该空（侧表要跟着重编号重建）"
    for tid, (aff, span, itemsize) in table.items():
        assert isinstance(aff, Affine) and span > 0 and itemsize == 4
        assert cloned.tile(tid).op in ("arange", "add")
