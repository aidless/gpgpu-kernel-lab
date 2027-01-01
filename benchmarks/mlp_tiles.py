"""Shared tile selection, independent of Triton and CUDA initialization."""
from __future__ import annotations

import torch


def pick_config(m: int, k: int, n: int, dtype: torch.dtype) -> tuple[int, int, int, int, int]:
    """这台卡上扫出来的分块表（8 个形状 × 8 配置，数据见 README「融合算子的实测缺口」）。

    为什么默认不用 ``autotune``：本机显卡是共享的（另一个会话常在压 CPU、偶尔也占显存），
    autotune 的 ``do_bench`` 被别人的负载带偏过——2048³ fp16 上它选了 128×128×32/w8
    （同进程 0.9062 ms），而 64×128×32/w4 是 0.8143 ms，差 11%。手选配置是确定的、
    可复现的；换卡就 ``--tune`` 重扫这张表。

    三条阈值都是扫出来的，不是拍的：
    - ``M <= 64``：行维只够一个半块，32 行一档少切一半浪费（64×32×48 上 0.90→1.08×）；
    - ``M*N >= 4e6``（2048² 这一档）：要更宽的 tile 才喂得满张量核，
      fp32 走 128×128/w8、fp16 走 64×128/w4；
    - 其余中小形状 64×64×32/w4 最稳（512³ 到 1024×512×1024 全在 1.07–1.17×）。
    """
    if m <= 64:
        return (32, 64, 32, 4, 3)
    if m * n >= 4_000_000:
        return (128, 128, 32, 8, 3) if dtype == torch.float32 else (64, 128, 32, 4, 3)
    return (64, 64, 32, 4, 3)
