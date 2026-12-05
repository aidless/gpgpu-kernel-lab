"""中间表示（IR）：Tile 值节点 + Program（一个 block 级程序）。

为什么需要 IR
-------------
如果直接把 Python 函数当 kernel 跑，就只能在「标量逐线程」和「整张量 numpy」
两个极端里选：前者慢到不可用，后者没有块级语义，算不出分块/融合/自动调优的收益。
Triton 的做法是先**符号执行**一遍 kernel，把 `tl.load/tl.dot/tl.sum` 这些块级
原语记录下来形成 IR，再对 IR 做 pass 和 codegen。

本模块就是那套 IR 的最小可用版本：
- :class:`Tile` 是 IR 里的值（带 shape/dtype/op/依赖），
- :class:`StoreInstr` 是副作用指令（写全局内存），
- :class:`Program` 是一次 block 级程序（含 grid、常量参数、指令序列）。

IR 是**纯数据**，不依赖 numpy 的求值，所以同一份 IR 可以被三种后端消费：
numpy 执行器（正确性参考）、代价模型（估算访存/算力）、SIMT 设备模拟器（实测发散与事务）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np


@dataclass(frozen=True)
class Tile:
    """IR 中的一个值。``id`` 是它在 Program 指令表里的位置。"""

    id: int
    op: str
    shape: Tuple[int, ...]
    dtype: np.dtype
    args: Tuple[int, ...] = ()
    attrs: Dict[str, Any] = field(default_factory=dict)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    @property
    def nbytes(self) -> int:
        return self.numel * int(np.dtype(self.dtype).itemsize)

    @property
    def is_scalar(self) -> bool:
        return len(self.shape) == 0

    # ---- 运算符重载：让 kernel 写起来像 numpy/Triton ---------------------
    def _tracer(self):
        from .dsl import _t
        return _t()

    def __add__(self, other):
        return self._tracer().add(self, other)

    def __radd__(self, other):
        return self._tracer().add(other, self)

    def __sub__(self, other):
        return self._tracer().sub(self, other)

    def __rsub__(self, other):
        return self._tracer().sub(other, self)

    def __mul__(self, other):
        return self._tracer().mul(self, other)

    def __rmul__(self, other):
        return self._tracer().mul(other, self)

    def __truediv__(self, other):
        return self._tracer().div(self, other)

    def __rtruediv__(self, other):
        return self._tracer().div(other, self)

    def __and__(self, other):
        return self._tracer().and_(self, other)

    def __or__(self, other):
        return self._tracer().or_(self, other)

    def __neg__(self):
        return self._tracer().neg(self)

    def __lt__(self, other):
        return self._tracer().lt(self, other)

    def __gt__(self, other):
        return self._tracer().gt(self, other)

    def __le__(self, other):
        return self._tracer().le(self, other)

    def __ge__(self, other):
        return self._tracer().ge(self, other)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"Tile#{self.id}({self.op}, shape={self.shape}, {np.dtype(self.dtype).name})"


@dataclass(frozen=True)
class Affine:
    """偏移量的仿射描述：``index[i0..in] = const + Σ axis[d]*idx_d + Σ coef*values[tid]``。

    为什么要有这个结构
    ------------------
    ``tl.load(buf, offsets, mask)`` 里的 offsets 在真实 GPU 上是**每个 lane 自己算的地址**，
    所以参考实现只能退化成花纹下标（gather）：``np.clip`` 一趟、``buf[safe]`` 一趟、
    ``np.where`` 又一趟，三趟全是带宽。但绝大多数 kernel 的地址其实是仿射的
    （``pid*BLOCK + arange``），这种模式 numpy 根本不需要 gather ——
    ``np.lib.stride_tricks.as_strided`` 造一个零拷贝视图就够，系数为 0 的轴天然对应 stride 0。

    本结构就是「地址是否仿射」的可判定证据：``axis`` 是每个 tile 轴的整数系数
    （与 ``tile.shape`` 等长），``terms`` 是 ``program_id`` 这类运行时标量的线性项。

    它**不进** ``Tile.attrs``：:mod:`gkern.compiler.passes` 用 ``repr(attrs)`` 做签名，
    clone 时又原样搬运旧 tile id（``_copy_tile``），把带 id 的结构塞进 attrs 会在重编号后
    静默指错。正确位置是 :attr:`Program.affines` 这张按 offsets tile id 索引的侧表，
    由 :meth:`Program.emit` 每次重新推导，所以 clone/融合后自动跟着新 id 走。
    """

    const: int = 0
    axis: Tuple[int, ...] = ()
    terms: Tuple[Tuple[int, int], ...] = ()

    def padded(self, ndim: int) -> Tuple[int, ...]:
        """把轴系数左补零到 ``ndim``（numpy 广播按右对齐）。"""
        if len(self.axis) > ndim:
            raise ValueError(f"仿射轴数 {len(self.axis)} 超过目标形状维数 {ndim}")
        return (0,) * (ndim - len(self.axis)) + self.axis

    def add(self, other: Affine, ndim: int) -> Affine:
        a, b = self.padded(ndim), other.padded(ndim)
        terms: Dict[int, int] = {}
        for tid, coef in self.terms + other.terms:
            terms[tid] = terms.get(tid, 0) + coef
        return Affine(const=self.const + other.const,
                      axis=tuple(x + y for x, y in zip(a, b)),
                      terms=tuple(sorted((t, c) for t, c in terms.items() if c)))

    def scaled(self, k: int) -> Affine:
        return Affine(const=self.const * k,
                      axis=tuple(c * k for c in self.axis),
                      terms=tuple((t, c * k) for t, c in self.terms))

    def broadcast_to(self, ndim: int) -> Affine:
        return Affine(const=self.const, axis=self.padded(ndim), terms=self.terms)

    def expanded(self, axis: int) -> Affine:
        ax = list(self.axis)
        ax.insert(axis, 0)
        return Affine(const=self.const, axis=tuple(ax), terms=self.terms)


@dataclass(frozen=True)
class StoreInstr:
    """写全局内存。value/offsets/mask 都指向 Tile 的 id。"""

    buffer: str
    offsets: int
    value: int
    mask: Optional[int] = None
    order: int = 0


@dataclass(frozen=True)
class SmemStoreInstr:
    """写共享内存。和 :class:`StoreInstr` 分开，是为了让代价模型不会把它算成 HBM 流量。

    这是本仓库最重要的一条区分：**共享内存写不是全局内存写**。
    如果两者共用一个指令类型，`costmodel.analyze()` 会把 smem 分块版算成
    「多了几倍访存」，结论会完全反过来。
    """

    smem: str
    offsets: int
    value: int
    mask: Optional[int] = None
    order: int = 0


@dataclass
class Program:
    """一个 block 级程序：一次 grid 发射里每个 block 执行的指令序列。"""

    name: str
    instrs: list[Any] = field(default_factory=list)
    inputs: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    constexprs: Dict[str, Any] = field(default_factory=dict)
    smem: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = field(default_factory=dict)
    grid: Tuple[int, ...] = (1,)
    num_warps: int = 4
    # 偏移量的仿射侧表：keys 是 offsets tile 的 id，值是它的 Affine 描述。
    # 放在这里而不是 Tile.attrs，是因为 passes 里 clone/融合会重编号 tile，
    # 侧表在 emit 时重算，attrs 则会被原样搬运（详见 Affine 的文档）。
    affines: Dict[int, Affine] = field(default_factory=dict)

    # ---- 构造 -----------------------------------------------------------
    def emit(self, op: str, shape: Sequence[int], dtype: np.dtype,
             args: Sequence[int] = (), **attrs: Any) -> Tile:
        tile = Tile(
            id=len(self.instrs),
            op=op,
            shape=tuple(int(s) for s in shape),
            dtype=np.dtype(dtype),
            args=tuple(int(a) for a in args),
            attrs=dict(attrs),
        )
        self.instrs.append(tile)
        aff = _affine_of(self, tile)
        if aff is not None:
            self.affines[tile.id] = aff
        return tile

    def emit_store(self, buffer: str, offsets: Tile, value: Tile,
                   mask: Optional[Tile] = None) -> StoreInstr:
        ins = StoreInstr(buffer=buffer, offsets=offsets.id, value=value.id,
                         mask=None if mask is None else mask.id,
                         order=len(self.instrs))
        self.instrs.append(ins)
        if buffer not in self.outputs:
            self.outputs.append(buffer)
        return ins

    def emit_smem_store(self, smem: str, offsets: Tile, value: Tile,
                        mask: Optional[Tile] = None) -> SmemStoreInstr:
        """写共享内存：产生副作用，但**不**进 ``outputs``、**不**算 HBM 流量。"""
        if smem not in self.smem:
            raise KeyError(f"共享内存 {smem} 没有分配过")
        ins = SmemStoreInstr(smem=smem, offsets=offsets.id, value=value.id,
                             mask=None if mask is None else mask.id,
                             order=len(self.instrs))
        self.instrs.append(ins)
        return ins

    def alloc_smem(self, name: str, shape: Sequence[int],
                   dtype: Any = np.float32) -> Tuple[Tuple[int, ...], np.dtype]:
        if name in self.smem:
            raise ValueError(f"共享内存 {name} 重复分配")
        spec = (tuple(int(s) for s in shape), np.dtype(dtype))
        self.smem[name] = spec
        return spec

    # ---- 查询 -----------------------------------------------------------
    def tile(self, tid: int) -> Tile:
        node = self.instrs[tid]
        if not isinstance(node, Tile):
            raise TypeError(f"#{tid} 不是值节点：{type(node).__name__}")
        return node
    def stores(self) -> list[StoreInstr]:
        return [n for n in self.instrs if isinstance(n, StoreInstr)]

    def tiles(self) -> list[Tile]:
        return [n for n in self.instrs if isinstance(n, Tile)]

    def clone(self, name: Optional[str] = None) -> "Program":
        """深拷贝（pass 里大量用到，避免就地改动原程序）。"""
        p = Program(
            name=name or self.name,
            inputs=dict(self.inputs),
            outputs=list(self.outputs),
            constexprs=dict(self.constexprs),
            smem=dict(self.smem),
            grid=self.grid,
            num_warps=self.num_warps,
        )
        for node in self.instrs:
            if isinstance(node, Tile):
                # 走 emit 而不是直接 append：仿射侧表要跟着一起重建，
                # 否则 clone 出来的程序会静默丢掉快速路径。
                p.emit(node.op, node.shape, node.dtype, node.args, **dict(node.attrs))
            elif isinstance(node, SmemStoreInstr):
                p.instrs.append(
                    SmemStoreInstr(smem=node.smem, offsets=node.offsets,
                                   value=node.value, mask=node.mask, order=node.order)
                )
            else:
                p.instrs.append(
                    StoreInstr(buffer=node.buffer, offsets=node.offsets, value=node.value,
                               mask=node.mask, order=node.order)
                )
        return p

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"Program({self.name}, instrs={len(self.instrs)}, grid={self.grid})"


# ---------------------------------------------------------------------------
# 仿射推导
# ---------------------------------------------------------------------------
def tile_at(program: Program, tid: int) -> Union[Tile, StoreInstr, SmemStoreInstr]:
    """按 id 取指令，并把「id == 下标」这个假设当场兑现。

    这条捷径以前是隐式的：``program.instrs[tid]`` 直接用 id 当下标。它成立的前提是
    「每次分配 id 都等于当时列表长度」——``emit`` 满足，但任何手工 append 或奇怪的深拷贝
    都会破坏它，而且破坏之后**不会报错**，只会静默摸到另一条指令上。
    所以这里先断言，破了就退化成线性查找（慢，但正确）。

    2026-12-04 补：AGENTS 23 的五问待办里挂了四轮，就是这一条。
    """
    if 0 <= tid < len(program.instrs) and getattr(program.instrs[tid], "id", None) == tid:
        return program.instrs[tid]
    for node in program.instrs:              # 只有 id 与下标不一致时才会走到这里
        if getattr(node, "id", None) == tid:
            return node
    raise KeyError(f"program {program.name!r} 里没有 id={tid} 的指令")


def _scalar_of(program: Program, tid: int) -> Optional[int]:
    """取一个「标量整数常量」tile 的值；不是常量就返回 None。"""
    node = tile_at(program, tid)
    if not isinstance(node, Tile) or node.op != "const" or node.shape:
        return None
    value = node.attrs.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _affine_of(program: Program, tile: Tile) -> Optional[Affine]:
    """推导一条指令结果的仿射描述；推不出来（或语义上不是仿射）就返回 ``None``。

    只覆盖地址计算里真正会出现的那几种形态：``program_id`` / ``arange`` /
    整数常量 / 逐元素 ``add`` / 乘标量常量 / 广播与升维。其余一律 None——
    **推不出来必须退回 gather**，宁可慢也不能把非仿射地址当成仿射算。
    """
    op = tile.op
    if op == "program_id":
        return Affine(terms=((tile.id, 1),))
    if op == "arange":
        start = int(tile.attrs["start"])
        end = int(tile.attrs["end"])
        if end - start != tile.shape[0]:
            return None
        return Affine(const=start, axis=(1,))
    if op == "const":
        value = _scalar_of(program, tile.id)
        return None if value is None else Affine(const=value)
    if op == "add":
        a = program.affines.get(tile.args[0])
        b = program.affines.get(tile.args[1])
        if a is None or b is None:
            return None
        return a.add(b, len(tile.shape))
    if op == "mul":
        # 只接受「仿射 × 标量常量」；两边都是仿射就是二次地址，不是线性偏移
        for aff_tid, other_tid in ((tile.args[0], tile.args[1]),
                                   (tile.args[1], tile.args[0])):
            aff = program.affines.get(aff_tid)
            if aff is None:
                continue
            k = _scalar_of(program, other_tid)
            if k is not None:
                return aff.scaled(k)
        return None
    if op == "broadcast":
        aff = program.affines.get(tile.args[0])
        return None if aff is None else aff.broadcast_to(len(tile.shape))
    if op == "expand_dims":
        aff = program.affines.get(tile.args[0])
        return None if aff is None else aff.expanded(int(tile.attrs.get("axis", 0)))
    return None
