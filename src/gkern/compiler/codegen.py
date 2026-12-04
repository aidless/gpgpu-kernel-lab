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
        fast = _fast_tiles(program, buffers)     # 与 block 无关，整轮只算一次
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


def _batch_blocks(program: Program) -> int:
    """按「每个 block 的中间值字节数」反推一批能放几个 block。"""
    per_block = sum(max(1, int(np.prod(node.shape))) * 8
                    for node in program.instrs if isinstance(node, Tile))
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
    return np.broadcast_to(_align(res, len(target)), target)


def _execute_grid(program: Program, buffers: Dict[str, np.ndarray]) -> None:
    pids = list(_grid_offsets(program.grid))
    ndim = len(tuple(program.grid))
    step = _batch_blocks(program)
    fast = _fast_tiles(program, buffers)      # 判据只算一遍，逐条指令只剩字典查找
    for start in range(0, len(pids), step):
        chunk = pids[start:start + step]
        nb = len(chunk)
        pid_vec = tuple(np.asarray([int(c[a]) for c in chunk], dtype=np.int64)
                        for a in range(ndim))
        values: Dict[int, np.ndarray] = {}
        for node in program.instrs:
            if isinstance(node, StoreInstr):
                _scatter(buffers, node, values, nb, fast)
            else:
                values[node.id] = _eval(node, values, buffers, pid_vec, {}, nb, fast)


def _scatter(buffers: Dict[str, np.ndarray], node: StoreInstr,
             values: Dict[int, np.ndarray], nb: int = 0,
             fast: Optional[Dict[int, tuple]] = None) -> None:
    """把一块 tile 写回全局内存。``nb > 0`` 表示 offsets/value 带 batch 轴。"""
    offs = values[node.offsets]
    val = values[node.value]
    mask = values[node.mask] if node.mask is not None else None
    buf = buffers[node.buffer].reshape(-1)   # GPU 的地址空间是一维的
    if _affine_store(buf, node, offs, val, mask, values, nb, fast):
        return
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
    for node in program.instrs:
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
            _scatter(buffers, node, values, 0, fast)
            continue
        values[node.id] = _eval(node, values, buffers, pid_coord, smem, 0, fast)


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
    if base is None or len(aff.axis) != len(shape):
        return None
    if any(c < 0 for c in aff.axis) or not _is_dense_block(aff, shape):
        return None
    itemsize = buf.dtype.itemsize
    span = sum(c * (s - 1) for c, s in zip(aff.axis, shape))
    n = buf.shape[0]
    if nb:
        bases = np.ascontiguousarray(
            np.broadcast_to(np.asarray(base, dtype=np.int64), (nb,)))
        steps = np.diff(bases)
        if steps.size and not bool(np.all(steps == steps[0])):
            return None                      # 基址不等距：整批视图表达不了
        first = int(bases[0])
        step = int(steps[0]) if steps.size else 0
        if first < 0 or first + step * (nb - 1) + span > n - 1:
            return None
        block = span + 1
        if steps.size and step != block:
            return None                      # 块间不首尾相接：整批视图不是连续块
        strides = (step * itemsize,) + tuple(c * itemsize for c in aff.axis)
        return np.lib.stride_tricks.as_strided(
            buf[first:], shape=(nb,) + tuple(shape), strides=strides)
    first = int(base)
    if first < 0 or first + span > n - 1:
        return None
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
    entry = fast.get(node.args[0]) if fast else None
    if entry is None:
        return None
    aff, span, itemsize = entry
    if (span + 1) * (nb or 1) * itemsize < _MIN_VIEW_BYTES:
        return None
    view = _affine_view(buf, aff, node.shape, _affine_base(aff, values), nb)
    if view is None:
        return None
    if len(node.args) < 2:
        return view
    valid = np.asarray(values[node.args[1]], dtype=bool)
    if nb and valid.ndim < view.ndim:
        valid = _align(valid, view.ndim)
    if valid.shape != view.shape:
        valid = np.broadcast_to(valid, view.shape)
    if valid.all():                          # 整块都在界内：视图直接交出去
        return view
    return np.where(valid, view, np.asarray(node.attrs.get("other", 0.0), dtype=buf.dtype))


def _affine_store(buf: np.ndarray, node: StoreInstr, offs: np.ndarray,
                  val: np.ndarray, mask, values: Dict[int, np.ndarray], nb: int,
                  fast: Optional[Dict[int, tuple]]) -> bool:
    """``tl.store`` 的仿射快速路径；返回 True 表示已经写完，调用方直接返回。

    只在「mask 全真（或无 mask）」时走视图直写：带 mask 的地址重复（stride 0 的广播轴、
    重叠视图）会让写顺序影响结果，那是有定义的 gather 语义，不能拿视图替换。
    """
    entry = fast.get(node.offsets) if fast else None
    if entry is None:
        return False
    aff, span, itemsize = entry
    if (span + 1) * (nb or 1) * itemsize < _MIN_VIEW_BYTES:
        return False
    shape = tuple(offs.shape[1:]) if nb else tuple(offs.shape)
    if mask is not None and not np.asarray(mask, dtype=bool).all():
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
          fast: Optional[Dict[int, tuple]] = None) -> np.ndarray:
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
        offs = np.asarray(values[node.args[0]], dtype=np.int64)
        if len(node.args) > 1:
            m = values[node.args[1]]
            if nb:
                m = _align(m, offs.ndim)
            valid = np.broadcast_to(m, offs.shape).astype(bool)
        else:
            valid = np.ones(offs.shape, dtype=bool)
        if buf.shape[0] == 0:
            # 空缓冲区：任何下标都越界，直接给出 other。少了这一条，下面的
            # np.clip(offs, 0, -1) 会夹到 -1，再 buf[-1] 就 IndexError。
            return _ensure(np.full(offs.shape, other, dtype=buf.dtype), node.shape, nb)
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
