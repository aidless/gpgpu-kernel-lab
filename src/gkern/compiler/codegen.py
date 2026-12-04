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

from .ir import Program, SmemStoreInstr, StoreInstr, Tile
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
        for pid_coord in _grid_offsets(program.grid):
            _execute_block(program, buffers, pid_coord, st)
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
    for start in range(0, len(pids), step):
        chunk = pids[start:start + step]
        nb = len(chunk)
        pid_vec = tuple(np.asarray([int(c[a]) for c in chunk], dtype=np.int64)
                        for a in range(ndim))
        values: Dict[int, np.ndarray] = {}
        for node in program.instrs:
            if isinstance(node, StoreInstr):
                _scatter(buffers, node, values, nb)
            else:
                values[node.id] = _eval(node, values, buffers, pid_vec, {}, nb)


def _scatter(buffers: Dict[str, np.ndarray], node: StoreInstr,
             values: Dict[int, np.ndarray], nb: int = 0) -> None:
    """把一块 tile 写回全局内存。``nb > 0`` 表示 offsets/value 带 batch 轴。"""
    offs = values[node.offsets]
    val = values[node.value]
    mask = values[node.mask] if node.mask is not None else None
    buf = buffers[node.buffer].reshape(-1)   # GPU 的地址空间是一维的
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
                   pid_coord: tuple, stats: MemoryStats) -> None:
    values: Dict[int, np.ndarray] = {}
    # 共享内存是「每个 block 一份」，所以在这里按 block 新建（不是每个 program 共享）
    smem = {
        name: SharedMemory(int(np.prod(shape)), stats=stats,
                           item_bytes=np.dtype(dtype).itemsize)
        for name, (shape, dtype) in program.smem.items()
    }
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
            _scatter(buffers, node, values)
            continue
        values[node.id] = _eval(node, values, buffers, pid_coord, smem)


def _eval(node: Tile, values: Dict[int, np.ndarray],
          buffers: Dict[str, np.ndarray], pid_coord: tuple,
          smem: Dict[str, SharedMemory], nb: int = 0) -> np.ndarray:
    """执行一条 IR 指令。

    ``nb == 0`` 是逐 block 模式；``nb > 0`` 是整批模式，此时 ``pid_coord`` 是
    一组长度 = nb 的向量，每条指令的结果规整成 ``(nb,) + node.shape``。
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
        offs = np.asarray(values[node.args[0]], dtype=np.int64)
        buf = buffers[node.attrs["buffer"]].reshape(-1)   # 线性地址空间
        other = node.attrs.get("other", 0.0)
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
