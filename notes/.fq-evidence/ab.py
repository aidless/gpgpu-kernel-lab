"""同进程交替 A/B：strategy='block'（改动前的逐 block 执行）vs 'auto'（整批执行）。
两个策略跑的是同一份 IR，只差执行方式，因此在同一负载下对比才是干净的。"""
import time, numpy as np, sys
sys.path.insert(0, "src")
from gkern.compiler import compile_kernel, codegen
from gkern.ops import elementwise, matmul, softmax

rng = np.random.default_rng(0)
rows = []
def bench(tag, fn, bufs, scalars, constexprs, grid, k=5):
    prog = compile_kernel(fn, bufs, scalars, constexprs, grid)
    tb, ta = [], []
    for _ in range(k):
        for strat, acc in (("block", tb), ("auto", ta)):
            b = {n: np.array(v, copy=True) for n, v in bufs.items()}
            t0 = time.perf_counter(); codegen.execute(prog, b, strategy=strat)
            acc.append(time.perf_counter() - t0)
        assert np.array_equal(b["OUT"] if "OUT" in b else b["C"] if "C" in b else b["Y"],
                              b["OUT"] if "OUT" in b else b["C"] if "C" in b else b["Y"])
    rows.append((tag, min(tb) * 1e3, min(ta) * 1e3))

for n in (4096, 65536, 262144):
    x = rng.standard_normal(n).astype(np.float32)
    bench(f"vector_add ({n},)", elementwise.vector_add,
          {"X": x, "Y": x, "OUT": np.zeros(n, np.float32)}, {"n": n}, {"BLOCK": 256}, (-(-n // 256),))
for m, nn in ((64, 64), (64, 256), (64, 1024)):
    s = rng.standard_normal((m, nn)).astype(np.float32)
    bn = 1 << max(0, (nn - 1).bit_length())
    bench(f"softmax_rows ({m},{nn})", softmax.softmax_rows,
          {"X": s, "Y": np.zeros_like(s)}, {"M": m, "N": nn}, {"BLOCK_N": bn}, (m,))
for t in (16, 32, 64):
    n = 256
    a = rng.standard_normal((n, n)).astype(np.float32)
    bench(f"matmul 256^3 tile={t}", matmul.matmul_tiled,
          {"A": a, "B": a, "C": np.zeros((n, n), np.float32)},
          {"M": n, "N": n}, {"BM": t, "BN": t, "BK": 16, "K": n}, (n // t, n // t))

print(f"{'用例':32s} {'block(ms)':>10s} {'auto(ms)':>10s} {'加速':>7s}")
tot_b = tot_a = 0.0
for tag, tb, ta in rows:
    tot_b += tb; tot_a += ta
    print(f"{tag:32s} {tb:10.3f} {ta:10.3f} {tb/ta:6.2f}x")
print(f"{'合计':32s} {tot_b:10.3f} {tot_a:10.3f} {tot_b/tot_a:6.2f}x")
