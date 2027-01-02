"""numpy 执行后端：把 IR 逐 block 执行一遍，得到与 torch 参考实现可比的结果。

它不是「模拟」，而是**真的算**：每个 program id 对应一个 block，块内 tile 运算
用 numpy 一次性完成。这样做的价值是：
- 正确性可以逐元素对拍 torch（这是所有性能数字的前提）；
- 融合前后的 IR 走同一套执行器，唯一的差别就是中间结果是否落回全局内存，
  因此「融合省了多少访存」是 IR 层面可验证的事实，不是文案。

注意：执行器不做线程级展开，warp 级度量由 :mod:`gkern.gpgpu` 那套设备模型负责。
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np

from .ir import Affine, Program, SmemStoreInstr, StoreInstr, Tile
from ..gpgpu.memory import MemoryStats, SharedMemory

_BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "maximum": np.maximum,
}

_COMPARE = {
    "lt": np.less,
    "gt": np.greater,
    "le": np.less_equal,
    "ge": np.greater_equal,
    "eq": np.equal,
}

def _relu(x):
    return np.maximum(x, 0.0)


def _sigmoid(x):
    # 分正负两支，避免 exp 溢出
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _gelu_exact(x):
    """PyTorch ``F.gelu`` 默认用的精确 erf 形式（不是 tanh 近似）。

    与 :func:`gkern.ops.elementwise.scale_gelu` 的 tanh 近似是两个不同的东西：
    前者是 torch 的语义，后者是很多 kernel 为了省一次 erf 而做的近似。
    混用会让「和 torch 对拍」变成假通过，所以这里显式区分。
    """
    from scipy.special import erf
    return 0.5 * x * (1.0 + erf(x / np.sqrt(2.0)))


def _bf16_round(x):
    """把 float32 按 IEEE 的 round-half-to-even 截到 bfloat16 再升回 float32。

    这就是 ``x.to(torch.bfloat16).float()`` 的语义：bfloat16 只有 8 位尾数，
    所以「舍入」本身是一个真实存在的 ALU 操作，不是记账细节。指数全 1 的
    NaN/Inf 走特例分支——直接加 round 常量会把 NaN 改成 Inf。
    """
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32).copy()
    rounding = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    u = (u + rounding) & np.uint32(0xFFFF0000)
    out = u.view(np.float32)
    special = ~np.isfinite(a)
    if special.any():
        out[special] = a[special]
    return out


_UNARY = {
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "neg": np.negative,
    "tanh": np.tanh,
    "relu": _relu,
    "sigmoid": _sigmoid,
    "round_bf16": _bf16_round,
    "gelu": _gelu_exact,
}


def execute(program: Program, buffers: Dict[str, np.ndarray],
            stats: Optional[MemoryStats] = None,
            strategy: str = "auto") -> Dict[str, np.ndarray]:
    """执行一个 Program，返回输出缓冲区（就地写回 ``buffers``）。

    ``stats`` 用来收集共享内存侧的计数（bank 冲突、访问次数）。
    全局访存的计数不在这里：那是 :class:`gkern.gpgpu.memory.GlobalMemory` 的职责。

    ``strategy`` 决定 block 循环怎么走：

    - ``"block"``：一次一个 block，逐条指令用 numpy 执行（最好懂，最慢）；
    - ``"auto"``：能整批执行就用 :func:`_execute_grid`，否则退回 ``"block"``。

    两条路径的数值结果由 ``tests/test_codegen_batch.py`` 逐元素对拍。
    """
    for name in program.inputs:
        if name not in buffers:
            raise KeyError(f"缺少输入缓冲区 {name}")
    if strategy not in ("auto", "block"):
        raise ValueError(f"未知的执行策略：{strategy}")
    if strategy == "auto" and _can_batch(program):
        _execute_grid(program, buffers)
    else:
        st = stats if stats is not None else MemoryStats()
        fast = _plan(program, buffers)[1]        # 与 block 无关，整轮（且跨执行）只算一次
        for pid_coord in _grid_offsets(program.grid):
            _execute_block(program, buffers, pid_coord, st, fast)
    return {name: buffers[name] for name in program.outputs}


def run_with_stats(program: Program, buffers: Dict[str, np.ndarray],
                   ) -> tuple[Dict[str, np.ndarray], MemoryStats]:
    """执行并返回 (输出, 共享内存统计)。这是 bank 冲突断言的取数入口。"""
    stats = MemoryStats()
    outputs = execute(program, buffers, stats)
    return outputs, stats


def _grid_offsets(grid) -> Iterable[tuple]:
    g = tuple(int(x) for x in grid)
    if len(g) == 1:
        return [(i,) for i in range(g[0])]
    return np.ndindex(*g)


# ---------------------------------------------------------------------------
# 整批执行（一次算一批 block）
# ---------------------------------------------------------------------------
#
# 朴素执行器是「一个 block 跑一遍整条 IR」：tile 常常只有 256~4096 个元素，
# 而每条 numpy 指令的固定开销是几微秒，于是开销/工作量比高到两个数量级
# （2026-12-04 实测见 notes/five-questions-2026-12-04.md 第一节）。
#
# 这里做的是最保守的一种批量化：**同一条 IR 指令一次作用在整批 block 上**。
# 因为所有 block 的 IR 完全一样（只有 program_id 不同），把 program_id 变成
# 长度 = 批内 block 数的向量，tile 就多出一条前导 batch 轴，逐元素指令、归约、
# 甚至 dot（``np.matmul`` 本来就支持 batch）都天然并行；store 用带 batch 轴的
# 花样下标一次写完。语义上的唯一变化是「block 之间的执行顺序」——本执行器
# 的 IR 里没有任何跨 block 依赖（写冲突只能来自用户 kernel 自己写同一个地址，
# 那在真卡上本来就是未定义行为）。
#
# 不批量化的情形：用了共享内存（每 block 一份，语义独立）、只有 1 个 block、
# 或者出现本模块不认识的指令——一律退回逐 block 路径。

_GRID_BATCH_OPS = frozenset({
    "program_id", "const", "arange", "load", "sum", "max", "dot",
    "broadcast", "expand_dims", "cast", "where", "and", "or",
}) | frozenset(_BINARY) | frozenset(_COMPARE) | frozenset(_UNARY)

#: 一批 block 的中间值上限。批量执行会把 tile 的第一维变成批大小，
#: 取太大会在很多 program 上把内存打爆，这个值（64 MiB）是实测出来的保守值。
_GRID_BATCH_BYTES = 64 * 1024 * 1024


def _can_batch(program: Program) -> bool:
    """整批执行是否适用（保守判定，任何不认识的东西都退回逐 block）。"""
    if program.smem:
        return False
    n_blocks = 1
    for g in program.grid:
        n_blocks *= int(g)
    if n_blocks < 2:
        return False
    return all(node.op in _GRID_BATCH_OPS
               for node in program.instrs if isinstance(node, Tile))


def _numel(shape) -> int:
    """``math.prod(shape)`` 的等价物，不碰 numpy。

    这里刻意不用 ``np.prod``：它每次调用要先做 ufunc 分派再转标量，
    单次 6.2 µs（本机实测，``math.prod`` 是 1.7 µs）。一条 24 条指令的
    kernel 有 23 个 tile，逐 tile 调一次就是 ~130 µs —— 小 kernel 上这
    一项独占 execute 的 10.9%（见 notes/five-questions-2026-12-04.md 第 16 节）。
    """
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _batch_blocks(program: Program) -> int:
    """按「每个 block 的中间值字节数」反推一批能放几个 block。"""
    per_block = 0
    for node in program.instrs:
        if isinstance(node, Tile):
            per_block += max(1, _numel(node.shape)) * 8
    return max(1, _GRID_BATCH_BYTES // max(per_block, 1))


def _align(x: np.ndarray, ndim: int) -> np.ndarray:
    """在 batch 轴之后补 1 维，把 tile 的 rank 对齐到 ``ndim``。

    逐 block 执行时 numpy 的「从右对齐」广播天然正确。批量执行多出一条**前导**
    batch 轴后，`(nb,BM,BN) + (nb,BN)` 会被 numpy 当成 `(1,nb,BN)` —— 维度对错位。
    正确做法是把 1 补在 batch 轴之后（`(nb,BN) -> (nb,1,BN)`），这样 tile 各维之间
    的对齐关系与逐 block 完全一致。右补会**静默算错**而不是报错，2026-12-04 由
    tests/test_codegen_batch.py 的 bias_gelu 用例抓出。
    """
    if x.ndim >= ndim:
        return x
    return x.reshape((x.shape[0],) + (1,) * (ndim - x.ndim) + x.shape[1:])


def _ensure(res: np.ndarray, ir_shape: tuple, nb: int) -> np.ndarray:
    """把一条指令的结果规整成 ``(nb,) + ir_shape``（view，不复制）。

    与 pid 无关的指令（const / arange）算出来没有 batch 轴，这里补在最前面；
    已经有 batch 轴的只做一次广播，形状对得上就直接返回。
    """
    if not nb:
        return res
    target = (nb,) + tuple(ir_shape)
    if res.shape == target:
        return res
    if res.ndim == len(target) - 1:          # 与 pid 无关的指令：补前导 batch 轴
        res = np.broadcast_to(res, (nb,) + res.shape)
        if res.shape == target:              # 补完就到目标了：别再做第二次广播
            return res
    return np.broadcast_to(_align(res, len(target)), target)


def _last_use(program: Program,
              fast: Optional[Dict[int, tuple]]) -> tuple:
    """每条指令的「最后一个读者」下标：此后它的值就可以扔掉。

    读者有三类：别的 Tile 的 ``args``、``StoreInstr``/``SmemStoreInstr`` 的三个
    字段（``offsets`` / ``value`` / ``mask``，**都是 int 不是 tuple**）、
    以及放行表里仿射的 ``terms``（:func:`_affine_base` 要用它们的值算基址）。
    存的是下标而不是 tile id：执行循环本来就按下标走，判断只剩一次整数比较。
    返回 ``(last_use, releases)``：前者给测试与调试看「每个 id 什么时候死」，
    后者是执行循环真正用的东西——``releases[i]`` 是执行完第 i 条之后可以扔掉的 id 元组
    ——预先展开成元组，执行循环里就只剩一次 ``dict`` 查找，不用每次扫全表
    （早先的写法是每条指令都 ``[t for t, l in last_use.items() if l == index]``，
    指令数一多就是 O(n²) 的纯开销，小块上把收益吃掉了）。
    """
    lu: Dict[int, int] = {}
    last = len(program.instrs) - 1
    for i, node in enumerate(program.instrs):
        if isinstance(node, (StoreInstr, SmemStoreInstr)):
            readers = [node.offsets, node.value]
            mask = getattr(node, "mask", None)
            if mask is not None:
                readers.append(mask)
        else:
            readers = list(node.args)
        for tid in readers:
            if lu.get(tid, -1) < i:
                lu[tid] = i
    for _tid, entry in (fast or {}).items():
        for term, _coef in entry[0].terms:
            if lu.get(term, -1) < last:
                lu[term] = last
    releasable: Dict[int, list] = {}
    for tid, at in lu.items():
        releasable.setdefault(at, []).append(tid)
    releases = tuple(tuple(releasable.get(i, ())) for i in range(len(program.instrs)))
    return lu, releases


def _release(values: Dict[int, np.ndarray], releases: tuple, index: int,
             proven: set) -> None:
    """扔掉「这一条之后再没人读」的中间结果。

    为什么要做：每条指令都产出一个新数组并留在 ``values`` 里，262144 个元素就是每次
    1 MB；24 条指令的 kernel 因此同时持有约 10 MB 活数据，全都超过 L3 有效容量，
    而且每次 ``np.multiply`` 都要新分配、首次触碰触发页错误。同进程 A/B 实测
    （n=262144、随机顺序各 40 轮）：**不释放 p20 13514 µs、释放后 3942 µs**，
    差的那 2.3 倍全在分配与缓存上，指令条数一条没少。

    三条安全约束，缺一条就会算错：
    * ``proven`` 里的 mask 是 0 维哨兵、可能根本不是数组，不动；
    * ``pid_coord`` 与 ``const``/``arange`` 这类与 block 无关的值便宜，删了也要重算，
      但它们同样在 ``last_use`` 里有读者，照常处理即可；
    * 进 ``last_use`` 的读者集合必须包含**所有**读者——漏一个（比如仿射的 terms）
      就会让 :func:`_fill_missing` 之后拿到已经删掉的值。
    """
    for tid in releases[index]:
        if tid not in proven:     # 已证明恒真的 mask 是 0 维哨兵，不是本 block 的数组
            values.pop(tid, None)


#: 执行计划缓存：``(id(program), 缓冲区形状/类型) -> (program, fast, releases, step, dead缓存)``。
#:
#: 放行表、释放表、批大小这三样只依赖 program 的指令表和缓冲区的**形状/类型**，
#: 与「这一次的数据内容」无关，却被每次 execute 从头算一遍。2026-12-06 实测它们在
#: 4096 元素那档合计 52 µs（execute 全程 600 µs）——小块上这条固定成本最扎眼。
#:
#: 键里带 ``id(program)`` 并**持有 program 的强引用**，所以 id 在缓存存活期间不会被回收复用；
#: 取出时再 ``is`` 校验一次，是这个模式唯一的正确性前提。
_PLAN_CACHE: Dict[tuple, tuple] = {}
_PLAN_CACHE_MAX = 32


def _buffer_signature(buffers: Dict[str, np.ndarray]) -> tuple:
    """缓冲区的形状与类型——放行表和批大小只依赖它，不依赖里面装了什么。"""
    return tuple((name, buffers[name].shape, buffers[name].dtype.str)
                 for name in sorted(buffers))


def _plan(program: Program, buffers: Dict[str, np.ndarray]) -> tuple:
    """取（或建）这次执行的计划：``(program, fast, releases, step, dead缓存, proven缓存)``。"""
    key = (id(program), _buffer_signature(buffers))
    hit = _PLAN_CACHE.get(key)
    if hit is not None and hit[0] is program:
        return hit
    fast = _fast_tiles(program, buffers)
    _last_use_map, releases = _last_use(program, fast)   # 前者只给测试/调试用
    plan = (program, fast, releases, _batch_blocks(program), {}, {})
    if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
        _PLAN_CACHE.pop(next(iter(_PLAN_CACHE)))
    _PLAN_CACHE[key] = plan
    return plan


def clear_plan_cache() -> None:
    """丢掉执行计划缓存。改过 program 的指令表、或换了判据实现之后必须调它。

    缓存键是 ``(id(program), 缓冲区形状/类型)``——它能保证「同样的 program 与同样的
    缓冲区布局算出来的计划一样」，但**不会**察觉你在外面 monkeypatch 了判据函数
    （测试就是这么干的）。所以测试里换实现前后要显式清一次。
    """
    _PLAN_CACHE.clear()


def _proven_for(plan: tuple, program: Program, buffers: Dict[str, np.ndarray],
                pid_coord: tuple, nb: int) -> set:
    """已证明恒真的 mask 集合，按 chunk 缓存。

    ``_proven_masks`` 单次 38.2 µs（2026-12-06 用「一次 process_time 包住 N 次重复」
    的正确计时器实测）——它是这条链上剩下的最大一项。
    它只依赖 program、放行表、chunk 的 pid 向量与 nb，四者都离散，且**同一个 chunk
    在每次 execute 里 pid 向量完全一样**，所以缓存命中的是绝大多数调用。

    键用 pid 向量的字节而不是 id：``np.arange`` 每次都是新对象，id 不具可比性。
    """
    cache = plan[5]
    key = (nb,) + tuple(np.asarray(v).tobytes() for v in pid_coord)
    hit = cache.get(key)
    if hit is not None:
        return hit
    hit = _proven_masks(program, plan[1], buffers, pid_coord, nb)
    if len(cache) >= 64:
        cache.clear()
    cache[key] = hit
    return hit


def _dead_for(plan: tuple, program: Program, nb: int, proven: set) -> set:
    """死代码集合按「(批大小, 已证明的 mask 集合)」缓存。

    死集合只由指令表、放行表、nb 和 proven 决定，四者都是离散的；逐 chunk 重算时
    整批路径会连算十几次，而除尾巴之外每次的 proven 都一模一样。实测 53 µs/次。
    """
    cache = plan[4]
    key = (nb, frozenset(proven))
    hit = cache.get(key)
    if hit is None:
        hit = _dead_tiles(program, plan[1], nb, proven)
        if len(cache) >= 64:
            cache.clear()
        cache[key] = hit
    return hit


def _execute_grid(program: Program, buffers: Dict[str, np.ndarray]) -> None:
    pids = list(_grid_offsets(program.grid))
    ndim = len(tuple(program.grid))
    plan = _plan(program, buffers)
    fast, releases, step = plan[1], plan[2], plan[3]
    for start in range(0, len(pids), step):
        chunk = pids[start:start + step]
        nb = len(chunk)
        pid_vec = tuple(np.asarray([int(c[a]) for c in chunk], dtype=np.int64)
                        for a in range(ndim))
        proven = _proven_for(plan, program, buffers, pid_vec, nb)
        dead = _dead_for(plan, program, nb, proven)   # 视图路线不读的地址算术
        values: Dict[int, np.ndarray] = _proven_values(program, proven, nb)
        for index, node in enumerate(program.instrs):
            if isinstance(node, StoreInstr):
                _scatter(program, buffers, node, values, nb, fast, pid_vec)
            elif isinstance(node, Tile) and node.id in dead:
                continue
            else:
                values[node.id] = _eval(node, values, buffers, pid_vec, {}, nb, fast, program)
            rel = releases[index]                 # 内联 _release：每条指令一次函数调用也值 2 µs
            if rel:
                for tid in rel:
                    if tid not in proven:
                        values.pop(tid, None)


def _scatter(program: Program, buffers: Dict[str, np.ndarray], node: StoreInstr,
             values: Dict[int, np.ndarray], nb: int = 0,
             fast: Optional[Dict[int, tuple]] = None,
             pid_coord: tuple = ()) -> None:
    """把一块 tile 写回全局内存。``nb > 0`` 表示 offsets/value 带 batch 轴。

    顺序是有意的：先试视图直写（不需要 offsets 的值，只要它的静态形状），
    失手了再回头取 offsets——那条路径上 offsets 可能已经被死代码消除跳过了。
    """
    val = values[node.value]
    mask = values[node.mask] if node.mask is not None else None
    if mask is not None and np.ndim(mask) == 0:
        mask = None if bool(mask) else np.zeros((), dtype=bool)   # 证明恒真 = 不需要 mask
    buf = buffers[node.buffer].reshape(-1)   # GPU 的地址空间是一维的
    if _affine_store(buf, program.tile(node.offsets).shape, node, val, mask,
                     values, nb, fast):
        return
    if node.offsets not in values:
        _fill_missing(program, node.offsets, values, buffers, pid_coord, {}, nb, fast)
    offs = values[node.offsets]
    if nb:
        nd = max(offs.ndim, val.ndim, 0 if mask is None else mask.ndim)
        offs, val = _align(offs, nd), _align(val, nd)
        mask = None if mask is None else _align(mask, nd)
    if mask is None:
        buf[offs] = val
        return
    shape = np.broadcast_shapes(offs.shape, np.shape(mask))
    offs_b = np.broadcast_to(offs, shape)
    val_b = np.broadcast_to(val, shape)
    m = np.broadcast_to(mask, shape)
    buf[offs_b[m]] = val_b[m]


def _execute_block(program: Program, buffers: Dict[str, np.ndarray],
                   pid_coord: tuple, stats: MemoryStats,
                   fast: Optional[Dict[int, tuple]] = None) -> None:
    values: Dict[int, np.ndarray] = {}
    # 共享内存是「每个 block 一份」，所以在这里按 block 新建（不是每个 program 共享）
    smem = {
        name: SharedMemory(int(np.prod(shape)), stats=stats,
                           item_bytes=np.dtype(dtype).itemsize)
        for name, (shape, dtype) in program.smem.items()
    }
    if fast is None:                        # 直接调本函数时自己建一份
        fast = _fast_tiles(program, buffers)
    proven = _proven_masks(program, fast, buffers, pid_coord, 0)
    dead = _dead_tiles(program, fast, 0, proven)
    _last_use_map, releases = _last_use(program, fast)
    values.update(_proven_values(program, proven, 0))
    for index, node in enumerate(program.instrs):
        if isinstance(node, SmemStoreInstr):
            offs = np.asarray(values[node.offsets], dtype=np.int64)
            val = np.asarray(values[node.value], dtype=np.float32)
            mask = (np.asarray(values[node.mask], dtype=bool) if node.mask is not None
                    else np.ones(offs.shape, dtype=bool))
            shape = np.broadcast_shapes(offs.shape, val.shape, mask.shape)
            smem[node.smem].store(np.broadcast_to(offs, shape),
                                  np.broadcast_to(val, shape),
                                  np.broadcast_to(mask, shape))
            continue
        if isinstance(node, StoreInstr):
            _scatter(program, buffers, node, values, 0, fast, pid_coord)
            continue
        if isinstance(node, Tile) and node.id in dead:
            continue
        values[node.id] = _eval(node, values, buffers, pid_coord, smem, 0, fast, program)
        _release(values, releases, index, proven)


def _affine_base(aff: Affine, values: Dict[int, np.ndarray]) -> Optional[np.ndarray]:
    """把仿射描述的常量项算成基址：逐 block 是标量，整批模式是 ``(nb,)`` 向量。"""
    base = np.int64(aff.const)
    for tid, coef in aff.terms:
        vec = values.get(tid)
        if vec is None:                      # 依赖的 tile 不是标量 → 不敢当基址
            return None
        arr = np.asarray(vec, dtype=np.int64)
        if arr.ndim > 1:
            return None
        base = base + arr * np.int64(coef)
    return base


# 视图路线的最小数据量。门槛的作用不是「避免变慢」——放行表的判据已经提到循环外，
# 16 KiB 档现在实测中性（0.99–1.00×）——而是 gather 本来就很便宜的时候不必白付造视图的
# 固定开销。2026-12-04 同进程交替 A/B（25 轮、取最小 20% 样本均值）：
# vector_add n=4096（16 KiB）0.99×、softmax_rows 64×64（16 KiB）1.00×、
# softmax_rows 64×256（64 KiB）1.18×，门槛取两者之间。
_MIN_VIEW_BYTES = 32 * 1024

# 「已证明恒真」的 mask 用同一个 0 维 True 表示：广播到任何形状都不复制内存。
# 之前这里是给每个 mask 造一个 (nb,)+shape 的 ones 数组——向量化之后它就是纯开销：
# 262144 个元素的 bool 数组 0.24 ms，占 `vector_add` 一次执行的 6%。
_PROVEN_TRUE = np.ones((), dtype=bool)


def _is_dense_block(aff: Affine, shape: tuple) -> bool:
    """``_affine_span`` 的布尔版：这组轴系数能不能拼成**连续块**。

    从最右轴往左走，第 d 轴的系数必须正好等于右边各轴长度之积；有一个不等就是跨步。
    只看形状和系数（都是编译期已知的整数），所以不满足时**一次数据都不用碰**——
    先判、再算才是要点：早先的版本是「先造跨步视图、再看它连不连续」，matmul 那种
    永远不会连续的分块因此白付了 as_strided/diff 的开销，反而比原来的 gather 慢 10%。
    """
    return _affine_span(aff, shape) is not None


def _affine_span(aff: Optional[Affine], shape: tuple) -> Optional[int]:
    """静态判据：返回这块数据跨多少个元素（连续块），不合格返回 ``None``。

    只碰整数（形状、系数），不碰数据。两道判据：轴数对得上、拼得成连续块
    （系数从右往左正好等于右邻各轴长度之积，这条同时蕴含系数非负）。
    放行后调用方拿到 span，用来判「数据量够不够摊平固定开销」。
    """
    if aff is None or len(aff.axis) != len(shape):
        return None
    expected = 1
    for d in range(len(shape) - 1, -1, -1):
        if aff.axis[d] != expected:
            return None
        expected *= shape[d]
    return expected


def _fast_tiles(program: Program, buffers: Dict[str, np.ndarray],
                ) -> Dict[int, tuple]:
    """每次 execute 只算一遍的放行表：offsets tile id → (Affine, span, itemsize)。

    为什么要有这张表：判据一次只花一微秒量级，但**每条访存指令都要问一次**，而 16 KiB
    级的小 kernel 整次执行才 0.2 ms——逐条问的版本实测把 ``vector_add n=4096`` 拖慢 5%，
    提到循环外之后该用例回到 0.99×（2026-12-04 同进程交替 A/B）。逐条指令只剩一次
    字典查找，且与 nb 无关：整批路径每轮建一次，逐 block 路径在 execute 里建一次。
    真正的数据量门槛（依赖本次的 nb）留在 :func:`_affine_load` 里，一个整数比较。
    """
    table: Dict[int, tuple] = {}
    for node in program.instrs:
        if isinstance(node, Tile) and node.op == "load":
            tid, buffer, shape = node.args[0], node.attrs.get("buffer"), node.shape
        elif isinstance(node, StoreInstr):
            tid, buffer, shape = node.offsets, node.buffer, program.tile(node.offsets).shape
        else:
            continue
        buf = buffers.get(buffer)
        aff = program.affines.get(tid)
        span = _affine_span(aff, shape)
        if buf is not None and buf.size > 0 and span is not None:
            table.setdefault(tid, (aff, span, buf.dtype.itemsize))
        else:                       # 同一个 offsets 只要有一处不合格，整块不放行
            table.pop(tid, None)
    return table


def _fast_hits(fast: Optional[Dict[int, tuple]], tid: int, nb: int) -> bool:
    """这一次执行里，``tid`` 这组 offsets 会不会真的走视图（静态部分）。

    只判两件**能静态判**的事：有没有进放行表、数据量够不够摊平固定开销。
    运行时那三道保险（基址非负、界内、批内首尾相接）不在判据里——它们要读数据，
    静态判不了；失手时由 :func:`_fill_missing` 把被跳过的 offsets 现算回来。
    """
    entry = fast.get(tid) if fast else None
    if entry is None:
        return False
    _aff, span, itemsize = entry
    return (span + 1) * (nb or 1) * itemsize >= _MIN_VIEW_BYTES


def _affine_known(fast: Optional[Dict[int, tuple]], tid: int) -> bool:
    """``tid`` 的地址花纹能不能算出来（**不管**这次数据量够不够走视图）。

    mask 证明只需要「地址的上下界」，不需要「这次真的用视图」——小块上不走视图，
    但 ``offs < n`` 照样能被证明恒真，于是 ``lt`` 与 gather 里的 ``clip``/``where``
    都可以省掉。之前这条判据错借了 :func:`_fast_hits`（带字节门槛），搞成「小块上
    连 mask 都不证明」，实测 4096 元素那档光 ``load`` 每条就要 66.6 µs。
    """
    return bool(fast) and tid in fast


def _views_in_use(program: Program, fast: Optional[Dict[int, tuple]], nb: int) -> bool:
    """这一次执行里，有没有任何一条访存真的会走视图。

    没有的话，死代码消除与 mask 证明都是白算——实测 4096 元素那档它们要多花 18 µs
    （execute 本身 307 µs），于是小块上「消除」反而成了开销。判据只扫一遍指令表，
    大块上第一个 load 就返回 True。
    """
    if not fast:
        return False
    for node in program.instrs:
        if isinstance(node, StoreInstr):
            if _fast_hits(fast, node.offsets, nb):
                return True
        elif isinstance(node, Tile) and node.op == "load" and node.args:
            if _fast_hits(fast, node.args[0], nb):
                return True
    return False


def _proven_masks(program: Program, fast: Optional[Dict[int, tuple]],
                  buffers: Dict[str, np.ndarray], pid_coord: tuple, nb: int) -> set:
    """能**证明**恒真的 mask——于是整条 mask 计算都不必算。

    只认一种可判定的形状：``mask = offsets < C``（``C`` 是整数常量 tile），且这组仿射
    地址在每个 lane 上满足 ``0 <= off <= C-1``。地址的上下界由 :func:`_affine_run` 给出，
    ``C`` 从常量 tile 读——两边都是算得死的整数，不含猜测。

    为什么值得证：``vector_add``/``scale_gelu``/``softmax`` 的 mask 全是 ``offs < n``，
    而 ``offs`` 正是视图路线不再需要的那串地址算术。mask 依赖它，于是地址算术
    「没人读却必须算」——2026-12-04 的 profile 里 ``add`` 占 62.4%、``lt`` 占 12.4%。
    证出恒真之后 ``program_id``→``mul``→``add``→``lt`` 整条链一起变成死代码。
    """
    if not fast:
        return set()
    terms: Dict[int, np.ndarray] = {}
    for (aff, _span, _isz) in fast.values():
        for tid, _coef in aff.terms:
            if tid not in terms:             # 基址项（program_id / 常量）都是叶子指令
                terms[tid] = _eval(program.instrs[tid], {}, buffers, pid_coord, {}, nb,
                                   fast, None)

    def proven(offsets_id: int, mask_id) -> bool:
        if mask_id is None:
            return False
        if not _affine_known(fast, offsets_id):
            return False                     # 地址花纹算不出来，上下界无从谈起
        node = program.instrs[mask_id]
        if not isinstance(node, Tile) or node.op not in ("lt", "le") or len(node.args) != 2:
            return False
        if node.args[0] != offsets_id:       # 比的是别的值：无从证明
            return False
        bound_tile = program.instrs[node.args[1]]
        if not isinstance(bound_tile, Tile) or bound_tile.op != "const":
            return False
        bound = bound_tile.attrs.get("value")
        if not isinstance(bound, (int, np.integer)):
            return False
        aff, _span, _isz = fast[offsets_id]
        run = _affine_run(aff, program.tile(offsets_id).shape,
                          _affine_base(aff, terms), nb)
        if run is None:
            return False
        first, step, span = run
        last = first + step * max(nb - 1, 0) + span
        limit = int(bound) - 1 if node.op == "lt" else int(bound)
        return first >= 0 and last <= limit

    out = set()
    for node in program.instrs:
        if isinstance(node, StoreInstr):
            if proven(node.offsets, node.mask):
                out.add(node.mask)
        elif isinstance(node, Tile) and node.op == "load" and len(node.args) == 2:
            if proven(node.args[0], node.args[1]):
                out.add(node.args[1])
    return out


def _proven_values(program: Program, proven: set, nb: int) -> Dict[int, np.ndarray]:
    """把「已证明恒真的 mask」预置成同一个 0 维 True。

    为什么不是给每个 mask 造一个整块 ones 数组：广播和 ``np.where`` 都按数组处理，
    0 维 True 在它们眼里就是「全真」，**且不复制内存**；而造数组那一步在本机实测
    占 ``vector_add`` 一次执行的 6%（262144 个 bool 的分配 + 填充）。
    """
    return {tid: _PROVEN_TRUE for tid in proven}


def _dead_tiles(program: Program, fast: Optional[Dict[int, tuple]], nb: int,
                proven: Optional[set] = None) -> set:
    """这一次执行里「不必算」的 tile id（走视图的 offsets 及其子表达式）。

    为什么要它：``_eval`` 是按指令顺序逐条算的，而 ``vector_add`` 的地址算术
    （``program_id`` → ``mul`` → ``add`` → ``arange``）在视图路线里**没人读**，
    却照样算了一遍 ``(nb, BLOCK)`` 的 int64 数组。2026-12-04 的 profile 里，
    访存被视图吃掉之后 ``add`` 占 62.4%、``lt`` 占 12.4%——比剩下的 ``load`` 还显眼。

    做法：从「真要有结果的东西」（store）出发做反向可达，但**展开一个 load 时跳过它的
    offsets**（视图已经不看它了），展开 store 时也跳过（同理）。这正是第一版写错的地方：
    把所有 tile 的 args 一并当根，等于宣告「什么都可达」，于是死集合恒为空。
    """
    proven = proven or set()
    if not _views_in_use(program, fast, nb) and not proven:
        return set()

    def needed(node) -> list:
        """展开这个节点时，哪些 id 还必须求值。"""
        if isinstance(node, StoreInstr):
            out = [node.value]
            if node.mask is not None and node.mask not in proven:
                out.append(node.mask)
            if not _fast_hits(fast, node.offsets, nb):
                out.append(node.offsets)
            return out
        if isinstance(node, SmemStoreInstr):
            out = [node.offsets, node.value]
            if node.mask is not None and node.mask not in proven:
                out.append(node.mask)
            return out
        if isinstance(node, Tile) and node.op == "load" and len(node.args) == 2:
            out = [] if _fast_hits(fast, node.args[0], nb) else [node.args[0]]
            if node.args[1] not in proven:
                out.append(node.args[1])
            return out
        return [a for a in getattr(node, "args", ()) if isinstance(a, int)]

    # 仿射的运行时基址项（program_id 这类 term）必须算：造视图时 _affine_base 要取值。
    # 它们都是叶子指令（program_id / const），留下几乎不花钱。
    terms = [tid for (aff, _span, _isz) in fast.values() for tid, _coef in aff.terms]
    consumed = {a for node in program.instrs
                for a in getattr(node, "args", ()) if isinstance(a, int)}
    # 根：所有写回指令，加上没有下游的孤儿 tile（保守，宁可多算）
    roots = [n for n in program.instrs
             if isinstance(n, (StoreInstr, SmemStoreInstr))
             or (isinstance(n, Tile) and n.id not in consumed)]

    live: set = set()
    stack = terms + [a for n in roots for a in needed(n) if isinstance(a, int)]
    while stack:
        tid = stack.pop()
        if tid in live:
            continue
        live.add(tid)
        stack.extend(a for a in needed(program.instrs[tid]) if isinstance(a, int))
    return {n.id for n in program.instrs
            if isinstance(n, Tile) and n.id not in live}


def _fill_missing(program: Program, tid: int, values: Dict[int, np.ndarray],
                  buffers: Dict[str, np.ndarray], pid_coord: tuple,
                  smem: Dict[str, SharedMemory], nb: int,
                  fast: Optional[Dict[int, tuple]]) -> None:
    """把「被跳过、这一次又真的要用」的 tile 按依赖顺序补算出来。

    为什么需要它：放行表是**静态**判据（轴数 + 连续块），它保证「大形状上几乎一定成」，
    但运行时还有三道保险会拒绝（基址为负、越界、批内不首尾相接）。拒绝了就得退回
    gather，而 gather 要 offsets——那些 offsets 已经被 :func:`_dead_tiles` 当死代码跳过。
    与其把「运行时也一定成」证死（证不出来），不如在这里现算：代价是一次递归，
    而且只发生在快路径失手的那几个 block 上。
    """
    order: list = []
    stack, seen = [tid], set()
    while stack:
        cur = stack.pop()
        if cur in values or cur in seen:
            continue
        seen.add(cur)
        node = program.instrs[cur]
        if not isinstance(node, Tile):
            raise ValueError(f"tile #{cur} 不是纯值指令（{type(node).__name__}），不能补算")
        order.append(cur)
        stack.extend(a for a in node.args if isinstance(a, int))
    for cur in reversed(order):
        if cur not in values:
            values[cur] = _eval(program.instrs[cur], values, buffers, pid_coord,
                                smem, nb, fast, program)


def _affine_run(aff: Affine, shape: tuple, base, nb: int) -> Optional[tuple]:
    """这组仿射地址在内存里排成什么样：``(first, step, span)``。

    ``span`` = 一个 block 覆盖的元素个数减一；``step`` = 相邻 block 基址的步长
    （单 block 或整批只有一个 block 时为 0）。排不成**连续块**就返回 ``None``。

    抽出来是因为两处要用同一套算术：造视图（:func:`_affine_view`）和证明 mask 恒真
    （:func:`_proven_masks`）。两处分头实现迟早会漂移成一个放行一个不放行。
    """
    if base is None or len(aff.axis) != len(shape):
        return None
    if any(c < 0 for c in aff.axis) or not _is_dense_block(aff, shape):
        return None
    span = sum(c * (s - 1) for c, s in zip(aff.axis, shape))
    if not nb:
        return int(base), 0, span
    bases = np.ascontiguousarray(
        np.broadcast_to(np.asarray(base, dtype=np.int64), (nb,)))
    steps = np.diff(bases)
    if steps.size and not bool(np.all(steps == steps[0])):
        return None                          # 基址不等距：整批视图表达不了
    return int(bases[0]), (int(steps[0]) if steps.size else 0), span


def _affine_view(buf: np.ndarray, aff: Affine, shape: tuple, base,
                 nb: int) -> Optional[np.ndarray]:
    """仿射地址 → 零拷贝视图；任何一条不满足就返回 ``None``，调用方退回 gather。

    四道保险：形状对得上、**连续块**（:func:`_is_dense_block`）、每个 lane 的地址都落在
    ``[0, len(buf))``、整批模式下各 block 首尾相接（否则一个 as_strided 表达不了）。
    这些全是可判定条件，判不出来就不许猜——宁可慢，也不能把非仿射当仿射算。

    为什么只认连续块：跨步视图确实也零拷贝，但省下的是 gather，赔上的是**下游**——
    numpy 在跨步数组上做广播/归约（matmul 分块紧接着要算 ``(BM,1,BK)×(1,BK,BN)``）
    比在连续数组上慢。2026-12-04 同进程交替 A/B（关/开，25 轮取最小 20% 样本均值）：
    ``vector_add n=65536`` 2.06×、``n=262144`` 5.20×、``softmax_rows 64×1024`` 1.57×、
    ``scale_gelu`` 1.16×，而 ``matmul_tiled`` 在 tile=16/32/64 上分别是 0.95×/1.00×/1.07×
    （中性；更早一版「先造视图再判连续性」时亏 6–11%）。matmul 的分块行距等于 K，
    天然不连续，于是自动退回 gather。
    """
    itemsize = buf.dtype.itemsize
    n = buf.shape[0]
    run = _affine_run(aff, shape, base, nb)
    if run is None:
        return None
    first, step, span = run
    if first < 0 or first + step * max(nb - 1, 0) + span > n - 1:
        return None
    if nb:
        if nb > 1 and step != span + 1:
            return None                      # 块间不首尾相接：整批视图不是连续块
        strides = (step * itemsize,) + tuple(c * itemsize for c in aff.axis)
        return np.lib.stride_tricks.as_strided(
            buf[first:], shape=(nb,) + tuple(shape), strides=strides)
    return np.lib.stride_tricks.as_strided(
        buf[first:], shape=tuple(shape),
        strides=tuple(c * itemsize for c in aff.axis))


def _affine_load(node: Tile, values: Dict[int, np.ndarray], buf: np.ndarray,
                 nb: int, fast: Optional[Dict[int, tuple]]) -> Optional[np.ndarray]:
    """``tl.load`` 的仿射快速路径；返回 ``None`` 表示这次命中不了，走通用 gather。

    与通用路径的唯一差别是**读**：通用路径 clip 一趟、``buf[safe]`` 一趟、``where``
    又一趟；这里地址证明在界内之后直接拿 stride 视图，mask 全真时连 ``where`` 都省了
    （视图零拷贝）。语义仍然逐字节一致：越界位置照样替换成 ``other``。
    """
    if not _fast_hits(fast, node.args[0], nb):
        return None
    aff = fast[node.args[0]][0]
    view = _affine_view(buf, aff, node.shape, _affine_base(aff, values), nb)
    if view is None:
        return None
    if len(node.args) < 2:
        return view
    valid = np.asarray(values[node.args[1]], dtype=bool)
    if valid.ndim == 0:                      # 已证明恒真：不用扫一遍整块元素
        return view if bool(valid) else np.full(view.shape, node.attrs.get("other", 0.0),
                                                dtype=buf.dtype)
    if nb and valid.ndim < view.ndim:
        valid = _align(valid, view.ndim)
    if valid.shape != view.shape:
        valid = np.broadcast_to(valid, view.shape)
    if valid.all():                          # 整块都在界内：视图直接交出去
        return view
    return np.where(valid, view, np.asarray(node.attrs.get("other", 0.0), dtype=buf.dtype))


def _affine_store(buf: np.ndarray, offs_shape: tuple, node: StoreInstr,
                  val: np.ndarray, mask, values: Dict[int, np.ndarray], nb: int,
                  fast: Optional[Dict[int, tuple]]) -> bool:
    """``tl.store`` 的仿射快速路径；返回 True 表示已经写完，调用方直接返回。

    只在「mask 全真（或无 mask）」时走视图直写：带 mask 的地址重复（stride 0 的广播轴、
    重叠视图）会让写顺序影响结果，那是有定义的 gather 语义，不能拿视图替换。

    ``offs_shape`` 是 offsets tile 的**静态**形状（``program.tile(id).shape``）：
    视图路线不需要 offsets 的值，所以这里不接数组——那是死代码消除的前提。
    """
    if not _fast_hits(fast, node.offsets, nb):
        return False
    aff = fast[node.offsets][0]
    shape = tuple(offs_shape)            # 静态形状本来就是「每个 block」的形状
    if mask is not None and not (np.ndim(mask) == 0 and bool(mask)) \
            and not np.asarray(mask, dtype=bool).all():
        return False
    view = _affine_view(buf, aff, shape, _affine_base(aff, values), nb)
    if view is None:
        return False
    dst = val
    if nb and np.ndim(dst) < view.ndim:
        dst = _align(dst, view.ndim)
    view[...] = dst
    return True


def _eval(node: Tile, values: Dict[int, np.ndarray],
          buffers: Dict[str, np.ndarray], pid_coord: tuple,
          smem: Dict[str, SharedMemory], nb: int = 0,
          fast: Optional[Dict[int, tuple]] = None,
          program: Optional[Program] = None) -> np.ndarray:
    """执行一条 IR 指令。

    ``nb == 0`` 是逐 block 模式；``nb > 0`` 是整批模式，此时 ``pid_coord`` 是
    一组长度 = nb 的向量，每条指令的结果规整成 ``(nb,) + node.shape``。

    ``fast`` 是 :func:`_fast_tiles` 建好的放行表（offsets tile id → 仿射 + 跨度）：
    命中且地址确实在界内时，访存走零拷贝视图而不是花纹下标，见 :func:`_affine_load`。
    """
    op = node.op
    if op == "program_id":
        axis = node.attrs.get("axis", 0)
        if nb:
            if axis < len(pid_coord):
                return pid_coord[axis]
            return np.zeros(nb, dtype=np.int64)
        return np.int64(pid_coord[axis] if axis < len(pid_coord) else 0)
    if op == "const":
        return _ensure(np.asarray(node.attrs["value"], dtype=node.dtype), node.shape, nb)
    if op == "arange":
        return _ensure(np.arange(node.attrs["start"], node.attrs["end"],
                                 dtype=np.int64), node.shape, nb)
    if op == "load":
        buf = buffers[node.attrs["buffer"]].reshape(-1)   # 线性地址空间
        other = node.attrs.get("other", 0.0)
        hit = _affine_load(node, values, buf, nb, fast)
        if hit is not None:
            return hit
        if node.args[0] not in values:
            if program is None:
                raise ValueError("offsets 被跳过，但 _eval 没拿到 program，补算不了")
            _fill_missing(program, node.args[0], values, buffers, pid_coord, smem, nb, fast)
        offs = np.asarray(values[node.args[0]], dtype=np.int64)
        proven_true = False
        if len(node.args) > 1:
            m = values[node.args[1]]
            proven_true = np.ndim(m) == 0 and bool(m)
            if nb and not proven_true:
                m = _align(m, offs.ndim)
            valid = None if proven_true else np.broadcast_to(m, offs.shape).astype(bool)
        else:
            valid = np.ones(offs.shape, dtype=bool)   # 无 mask：仍按「越界给 other」处理
        if buf.shape[0] == 0:
            # 空缓冲区：任何下标都越界，直接给出 other。少了这一条，下面的
            # np.clip(offs, 0, -1) 会夹到 -1，再 buf[-1] 就 IndexError。
            return _ensure(np.full(offs.shape, other, dtype=buf.dtype), node.shape, nb)
        if proven_true:
            # mask 已证明恒真：地址一定在界内，连 clip 与 where 都不用做
            return _ensure(buf[offs], node.shape, nb)
        valid = valid & (offs >= 0) & (offs < buf.shape[0])
        # 越界下标先夹到合法范围再取，最后用 where 把无效位置换回 other：
        # 这样既不会 IndexError，也保住了「越界读不产生数据依赖」的语义。
        safe = np.clip(offs, 0, buf.shape[0] - 1)
        vals = buf[safe]
        return _ensure(np.where(valid, vals, np.asarray(other, dtype=buf.dtype)),
                       node.shape, nb)
    if op == "smem_load":
        offs = np.asarray(values[node.args[0]], dtype=np.int64)
        if len(node.args) > 1:
            mask = np.broadcast_to(values[node.args[1]], offs.shape).astype(bool)
        else:
            mask = np.ones(offs.shape, dtype=bool)
        return smem[node.attrs["smem"]].load(offs, mask)
    if op in _COMPARE:
        a, b = _operands(values, node, nb)
        return _ensure(_COMPARE[op](a, b), node.shape, nb)
    if op == "and":
        a, b = _operands(values, node, nb)
        return _ensure(np.logical_and(a, b), node.shape, nb)
    if op == "or":
        a, b = _operands(values, node, nb)
        return _ensure(np.logical_or(a, b), node.shape, nb)
    if op == "where":
        cond, a, b = _operands(values, node, nb)
        return _ensure(np.where(cond, a, b), node.shape, nb)
    if op in _BINARY:
        a, b = _operands(values, node, nb)
        return _ensure(_BINARY[op](a, b), node.shape, nb)
    if op in _UNARY:
        return _ensure(_UNARY[op](values[node.args[0]]), node.shape, nb)
    if op in ("sum", "max"):
        axis = node.attrs["axis"] + (1 if nb else 0)
        fn = np.sum if op == "sum" else np.max
        return _ensure(fn(values[node.args[0]], axis=axis,
                          keepdims=node.attrs.get("keep_dims", False)), node.shape, nb)
    if op == "dot":
        return _ensure(np.matmul(values[node.args[0]], values[node.args[1]]),
                       node.shape, nb)
    if op == "broadcast":
        if not nb:
            return np.broadcast_to(values[node.args[0]], node.shape)
        return np.broadcast_to(_align(values[node.args[0]], 1 + len(node.shape)),
                               (nb,) + tuple(node.shape))
    if op == "expand_dims":
        axis = node.attrs["axis"] + (1 if nb else 0)
        return _ensure(np.expand_dims(values[node.args[0]], axis=axis), node.shape, nb)
    if op == "cast":
        return _ensure(values[node.args[0]].astype(node.dtype), node.shape, nb)
    raise NotImplementedError(f"执行器不认识的 IR 指令：{op}")


def _operands(values: Dict[int, np.ndarray], node: Tile, nb: int) -> tuple:
    """取二元/三元指令的操作数；整批模式右侧补 1 维以保持逐 block 的广播语义。"""
    args = [values[a] for a in node.args]
    if nb:
        nd = max(x.ndim for x in args)
        args = [_align(x, nd) for x in args]
    return tuple(args)


def run(program: Program, buffers: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """对外入口：执行并返回输出。"""
    return execute(program, buffers)
