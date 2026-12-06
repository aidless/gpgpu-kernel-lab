# gpgpu-kernel-lab

[![CI](https://github.com/aidless/gpgpu-kernel-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/aidless/gpgpu-kernel-lab/actions/workflows/ci.yml)

> **English TL;DR**: A GPGPU operator/compiler/PyTorch-adaptation lab that runs entirely on CPU: an executable SIMT model (masks, divergence, coalescing transactions, bank conflicts), a Triton-style DSL→IR→pass→numpy-executor stack with a cost model, six operators checked element-wise against numpy, plus `torch.library` custom ops and a `torch.compile` backend. Run `PYTHONPATH=src python3 -m pytest` and `benchmarks/run_benchmarks.py`; `scripts/verify_numbers.py` recomputes every documented figure. It is explicitly not a cycle-level GPU simulator or production backend; the single real-GPU (T4) measurement is reconciled separately.

一个**在纯 CPU 上就能跑通**的 GPGPU 算子 / 编译器 / PyTorch 适配实验台。

它不假装自己有 GPU。它做的是把真正决定 GPU 性能的机制——warp 掩码、分支发散、
访存合并、共享内存 bank 冲突、roofline 受限判断、算子融合、分块调优、
`torch.compile` 自定义后端、`torch.library` 自定义算子——做成**可执行、可测量、
每个数字都能从本仓库代码重算**的最小实现。

> 定位一句话：**这里的所有结论都来自代码，不来自话术。**
> 你看到的每一个百分数、字节数、事务数，都能用 `pytest` 或
> `benchmarks/run_benchmarks.py` 当场复算出来。

---

## 它是什么 / 不是什么

| 是 | 不是 |
|---|---|
| 一套能在 CPU 上真实执行的 SIMT 执行模型（掩码 / 发散 / 事务 / bank 冲突） | 一个 GPU 模拟器（不做周期级时序仿真） |
| 一个 Triton 风格的 DSL → IR → pass → 执行器 / 代价模型 | 一个能跑在真实国产卡上的算子库 |
| 用 `torch.library` + `torch.compile` 后端做的框架适配样例 | 一个生产可用的 PyTorch 后端 |
| 六个算子（vector_add / scale_gelu / softmax / layernorm / matmul / fused_mlp）与 numpy 逐元素对拍 | 一份性能 benchmark 报告 |

**边界（必须说清楚）**：**本机有 GPU**（2026-12-04 复测：`nvidia-smi` 在
`/usr/bin/nvidia-smi`，`NVIDIA GeForce RTX 3060 Laptop GPU`，6144 MiB，驱动
595.99.02 / CUDA 13.2，compute capability 8.6；`torch 2.14.1+cu130` 的
`torch.cuda.is_available() == True`；Triton 3.8.0 能在卡上编译并执行 kernel——
vector-add 对拍 `max_err = 0.0`，512×1024 行 softmax 对拍 `max_err = 7.45e-09`，
cuBLAS 1024³ matmul 结果有限）。唯一仍然缺的是 **CUDA 工具链**：`nvcc` 不存在、
没有 `/usr/local/cuda`，所以 `.cu` 编译路径跑不了，只能走 Triton 的运行时编译。

> 上一版这里写的是「本机没有 GPU（`nvidia-smi`/`nvcc` 均不存在，
> `torch.cuda.is_available() == False`），Triton 报 `0 active drivers`」——
> 那是 2026-11 之前的环境快照，驱动装好后整段已失效，2026-12-04 复测后改正。
> **任何「本机没有 X」的能力断言都必须带日期，且用前现测**：这台机器的
> 驱动/Toolkit 是会被改的，README 里的否定结论不能当证据引用。

因此本仓库的定位仍然是 CPU 教学模型，但「真卡实测」不再被环境阻断，而是**受显存约束**：

- 设备模型里的 TFLOPS / 带宽默认仍是**假设机**（`DeviceInfo` 默认参数）算出的解析值，
  **不是真卡实测**；要真卡数字就得自己传实测的 `DeviceInfo`；
- 代价模型给的是**理论下界**，不含 cache 命中、发射开销、bank 冲突的真实代价；
- numpy 执行器的墙钟是「真的算了」，但它逐 block 走 Python 循环，
  **比模型预测慢 2–3 个数量级是正常的**，不能当性能读数；
- 真卡数字现在有了，但只在本机 RTX 3060 Laptop（6 GB 显存、80 W 功耗上限）的规模内有效：
  显存余量约 5.6 GB，跑不了 7B 级模型；且本机同时是桌面机，跑重活要守资源红线
  （CPU/内存/GPU 各留 ≥5%）。实测口径与结果见下方「真卡基准」一节。
- `explain()` 有一个已知局限：同一个原函数分别编译成 static 与 dynamic 两个包装时，
  Dynamo 的 cache entry 是共享的，两个包装会被归到同一份结论（实测两者都返回
  `只支持静态形状…s77`）。不同函数、以及同一包装的重编译都能正确区分。

---

## 快速开始

```bash
cd gpgpu-kernel-lab
# 方式 A（推荐，避免 PEP 668 externally-managed 报错）：源码直跑，不安装
PYTHONPATH=src python3 -m pytest            # 225 个用例通过（2026-12-06 实测：构建了 gkern_cpp 时 225 passed / 0 skipped；未构建时 203 passed / 1 skipped）
PYTHONPATH=src python3 examples/quickstart.py
PYTHONPATH=src python3 benchmarks/run_benchmarks.py

# 方式 B（正常 venv 内）：editable 安装后直接 pytest
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"                       # numpy + torch + pytest（可再加 pybind11）
pytest                                        # 同上 225 个用例（未构建 C++ 扩展时 203 passed / 1 skipped）
```

2026-11-01 实测：宿主机是 PEP 668 externally-managed（`pip install -e .` 被拒），
所以**方式 A 是在这台机器上的可靠路径**——`PYTHONPATH=src` 让 `pytest`、
`examples/quickstart.py`、`benchmarks/run_benchmarks.py` 三个入口都无需安装即可跑。

`examples/quickstart.py` 会依次打印：设备模型、访存合并对比、分支发散、
六个算子的 IR 与代价、融合省下的字节、`torch.compile` 融合结论。

---

## 三层架构

```
src/gkern/
├── gpgpu/          SIMT 执行模型：这一层回答「硬件为什么慢」
│   ├── device.py     DeviceInfo / Device / BlockCoord / ThreadCoord（峰值算力、带宽、占用率）
│   ├── warp.py       Warp / WarpTrace / DivergenceReport（掩码、分支发散的 lane 效率）
│   ├── memory.py     GlobalMemory / SharedMemory（128B 事务计数、32 bank 冲突计数）
│   ├── kernel.py     @kernel / launch / WarpContext（tid 是长 32 的数组 = 一次一个 warp）
│   └── samples.py    coalesced vs strided 加法、branchy ReLU（示例与测试共用实现）
├── compiler/       Triton 风格编译栈：这一层回答「为什么能更快」
│   ├── ir.py         Tile / StoreInstr / Program（线性指令表，Tile.id == 指令下标）
│   ├── dsl.py        追踪器：arange/load/store/exp/sum/dot/... → IR
│   ├── codegen.py    numpy 执行器（一维线性地址空间；连续 tile 走零拷贝视图，越界读用 clip+where 兜住）
│   ├── costmodel.py  Cost / analyze：由 IR 的 shape/dtype 推访存与 FLOP，给 roofline 受限判断
│   └── passes.py     can_fuse / fuse_programs（生产者-消费者融合）、autotune（分块枚举）
├── ops/            真实算子：这一层回答「能算对吗」
│   └── elementwise/softmax/matmul + run_* runner（返回 输出 + IR + 代价）
└── torch_ext/      PyTorch 适配：这一层回答「能接进框架吗」
    ├── custom_ops.py  torch.library 自定义算子（实现 + fake + autograd + schema 四件套）
    ├── fx_lower.py    FX 图 → gkern IR 的下沉器（每种失败都给原因）
    └── backend.py     torch.compile(backend="gkern") 的自定义后端
```

---

## 访存快路径：把线性地址换成视图（2026-12-04）

执行器原来对每条 `tl.load` 都做「算下标 → `clip` → `buf[safe]` → `where`」。
把这段逐条计时（monkeypatch `_eval`/`_scatter`）后，n=262144 的 `vector_add` 里
`load` 占 **54.2%**、`store` 占 **35.3%**，剩下的地址算术只占 7.8%——慢在访存本身。

两条改动：

1. **仿射地址 → 零拷贝视图**。`ir.py` 新增 `Affine`（`const + Σ axis[d]*idx_d + Σ coef*term`）
   侧表，由 `arange`/`program_id`/整数 `const`/`add`/标量 `mul`/`broadcast`/`expand_dims`
   推出来；`codegen` 在访存前若判出「整块连续」就用 `np.lib.stride_tricks.as_strided`
   直接出视图，不再造下标数组。副作用表**不放在 `Tile.attrs` 里**：`passes.py` 拿
   `repr(attrs)` 做签名、`clone` 时原样搬运旧 id，放进去会在 pass 重编号后静默指错。
2. **死地址算术消除**。视图路线根本不读 offsets，那些 `program_id → mul → add → arange`
   本该不算。第一版写了却**一行都没省下来**——因为 mask 是 `offs < n`，它是 offsets 的
   函数，于是 offsets 又「被需要」了。真正管用的顺序是：先把 `offs < C` 证明恒真
   （要求仿射首址非负、末址 ≤ C−1、批内首尾相接），mask 死了 offsets 才跟着死。

三道保险，任何一条失手都退回原来的 gather 路径：静态判据（仿射必须是 C 序连续块、
一次至少 32 KiB，低于它视图反而更慢）、运行时边界（首址非负、末址在界内）、批内
整块首尾相接。运行时失手时 offsets 已被跳过，靠 `_fill_missing` 按依赖逆序补算回来。

实测（三臂同进程交错 A/B，每模式取最小 20% 样本均值，抵消机器负载漂移）：

| 用例 | 原实现 | 仅视图 | 视图 + 死代码消除 |
| --- | --- | --- | --- |
| `vector_add` n=65536 | 2.508 ms | 0.557 ms | **0.523 ms（4.80×）** |
| `vector_add` n=262144 | 16.539 ms | 6.816 ms | **4.167 ms（3.97×）** |
| `softmax` 64×1024 | 1.600 ms | 0.796 ms | **0.701 ms（2.28×）** |
| `scale_gelu` n=65536 | 3.682 ms | 1.266 ms | **1.198 ms（3.07×）** |
| `matmul` 256³ BK=16 BM=BN=32 | 17.070 ms | 19.285 ms | 21.349 ms（**中性**） |

matmul 那行是中性：分块矩阵乘的 tile 本来就不连续，`_fast_tiles` 直接是空表，
三臂走同一条路径，10–20% 的差是噪声（把它当「回退」是误读）。小块同理——4096 元素
那档视图门槛过不去，所以加了 `_views_in_use` 早退，否则两个 pass 要多花 18 µs
（`execute` 本身才 307 µs），会让小用例慢 9%。

诚实边界：只对「一块连续内存 + 常步长」成立。NCHW 跨通道、转置读、gather 索引
（`offs` 是任意数组）都走原路径；带 mask 的 store 也不提速——重复地址的写顺序
会影响结果，只能退回 gather。

---

## 执行器的「用完即扔」（2026-12-05）

上一节把访存修好之后，`scale_gelu` n=262144 还是 14 ms。逐条指令计时显示慢在
`mul`（7 次共 8.07 ms，单次 1152 µs）与 `tanh`（1.81 ms），可裸 numpy 做同样的事
只要 788 µs 和 1283 µs——**解释器开销不是主因**。真正的差别是「同时活着的东西有
多少」：每个 Tile 的结果都留在 `values` 字典里，262144 个 fp32 就是 1 MB，
24 条指令的 kernel 因此同时持有约 10 MB 活数据。

同进程三臂对照（21 轮交替，p20，n=262144）：

| 臂 | 做法 | p20 | 相对手写 |
| --- | --- | --- | --- |
| `manual` | 手写一条 numpy 表达式 | 1725 µs | 1.00× |
| `keep` | 同样 10 条 numpy 调用，中间值全留 | 5381 µs | **3.12×** |
| `release` | 同样 10 条调用，用完即 `pop` | 1871 µs | **1.08×** |

`keep` 与 `release` 的指令条数完全一样，差 2.88 倍。四臂版再加一个
`keep_pool`（中间值来自预先触碰过的缓冲池）落在 2.09×，且 page fault/次从
1752 降到 0——两条原因的占比也量出来了：**约一半是工作集超出缓存，一半是新分配
的首次触碰页错误**。

于是执行器加一张读者表：`_last_use()` 一次算出每个 tile 的「最后一个读者」
（读者包括别的 Tile 的 `args`、`StoreInstr`/`SmemStoreInstr` 的 offsets/value/mask，
以及仿射 `terms`），并**预先展开成 `releases[index]` 元组**——早先版本每条指令都扫
一遍全表，指令数一多就是 O(n²) 纯开销，小块上把收益吃干净。执行完一条就按该表
`values.pop()`。

随机顺序 A/B（开关 `_release`，各 30–40 轮取 p20；顺序随机化排除「先跑的沾光」）：

| 用例 | 关 | 开 | 倍率 |
| --- | --- | --- | --- |
| `scale_gelu` n=262144 | 14.71 ms | 7.20 ms | **2.04×** |
| `matmul` 256³ BM=BN=16 | 59.45 ms | 30.69 ms | **1.94×** |
| `matmul` 256³ BM=BN=32 | 27.51 ms | 19.38 ms | **1.42×** |
| `scale_gelu` n=65536 | 1.465 ms | 1.220 ms | 1.20× |
| `vector_add` n=262144 | 0.667 ms | 0.719 ms | 0.93×（噪声） |
| `scale_gelu` n=4096 | 588 µs | 616 µs | 0.95×（噪声） |

三条安全约束写在 `_release()` 的文档里：已证明恒真的 mask 是 0 维哨兵不能删；
读者表必须包含**所有**读者（漏一个，`_fill_missing` 就会拿到已删的值）；
`tests/test_liveness.py` 用「把 Store 的 offsets/value/mask 从读者表里删掉」和
「把所有释放提前一条」两个变异做反证——两个都能让测试红。

## 执行计划缓存：把与数据无关的活挪到第一次（2026-12-06）

「用完即扔」把大块（n=262144）修到和手写 numpy 打平（1.00×），可小块
（n=4096）还差 16.96×。剖开看，600 µs 里有 52 µs 花在**每次 execute 重算同一批
与数据无关的东西**：放行表、释放表、批大小。它们只依赖指令表和缓冲区的形状/类型。

修法是一张计划缓存 `_PLAN_CACHE`，键 `(id(program), 缓冲区形状/类型)`，值
`(program, fast, releases, step, dead缓存, proven缓存)`。键里带 `id(program)` 并持有强引用，
取出时再 `is` 校验一次——这是这个模式唯一的正确性前提。死代码集合按
`(批大小, 已证明的 mask 集合)` 另存一档，因为整批路径会按 chunk 连算十几次，
除尾巴外每次的 `proven` 都一样。

顺带两处零风险改动：`_batch_blocks` 里的 `np.prod` 换纯 Python 连乘
（单次 6.18 µs → 1.66 µs，23 个 tile 就是 130 µs 与 10 µs 的差别）；`_ensure`
补完前导批轴后若已达目标形状就直接返回，省掉第二次 `broadcast_to`。

同进程逐轮交替（25 轮，p20，括号内是单独隔离该改动时的比值）：

| 用例 | 关 | 开 | 合计倍率 |
| --- | --- | --- | --- |
| `scale_gelu` n=4096 | 357.8 µs | 271.1 µs | **1.33×**（计划缓存 1.26×） |
| `scale_gelu` n=16384 | 428.9 µs | 344.5 µs | **1.21×**（1.23×） |
| `scale_gelu` n=65536 | 649.6 µs | 556.0 µs | **1.15×**（1.13×） |
| `scale_gelu` n=262144 | 1635.9 µs | 1462.1 µs | 1.10× |
| `vector_add` n=4096 | 240.0 µs | 201.9 µs | **1.14×** |
| `vector_add` n=65536 | 312.9 µs | 278.5 µs | 1.11× |
| `vector_add` n=262144 | 377.9 µs | 344.7 µs | 1.11× |

**收益随尺寸下降**：大块早就被带宽/算力绑死，缓存省的是固定成本。所以这张表
也解释了这个仓此后的方向——单核 numpy 执行器在 262144 上已经没有空间，剩下的
只有「小 kernel 的固定成本」与「换执行后端」两条路。

缓存有一个必须写在文档里的副作用：它**不会**察觉你在外面 monkeypatch 了判据
函数。测试里换实现前后要调 `codegen.clear_plan_cache()`——`tests/test_affine_fastpath.py`
的死代码用例正因为没调而红过一次（`没少算：{'on': 5, 'off': 5}`）。

### 再往下一层：`_proven_masks` 才是剩下最大的一项（同日续）

计划缓存落地后重新画像，用**正确的计时器**——一次 `process_time` 包住 N 次重复再除以 N。
之前的读数是「每次调用夹一次 `process_time`」，这个写法把计时器自身 1.3 µs 摊进结果：
空 lambda 被量成 1.331 µs，真值是 0.035 µs。改对之后 `_align` 从 2 µs 变成 0.08 µs，
「每条指令 10–16 µs 的胶水开销」这个说法随之作废。

按「一次计时包 N 次」重测 n=4096 的 `execute`（163 µs）：`_proven_masks` 单次
**38.2 µs**，是这条链上最大的一项（`_affine_run` 11.6 µs、term 的 `_eval` 0.3 µs、
纯遍历 24 条指令 1.9 µs）。它只依赖 program、放行表、chunk 的 pid 向量与批大小，
四者都离散，而**同一个 chunk 在每次 execute 里 pid 向量完全一样**——于是按
`(nb, pid 向量的字节)` 缓存到计划里（`_proven_for`，上限 64 档，命中 0.66 µs）。

| 量 | 关 | 开 |
| --- | --- | --- |
| `_proven_masks` 单次 | 38.20 µs | 0.66 µs（命中） |
| `scale_gelu` n=4096 | 242–307 µs | 190–235 µs |
| `scale_gelu` n=16384 | 416–488 µs | 308–452 µs |
| `vector_add` n=4096 | 155.6 µs | 93.8 µs（**1.66×**） |

小块的端到端比值在三次独立重跑间散得厉害（n=4096 得 1.03/1.17/1.62，中位 1.17×；
n=16384 得 1.08/1.31/1.35，中位 1.31×），因为这台机器当时 load 12 且有别的会话
在跑。**能钉住的只有那个固定节省 37.5 µs/次**；端到端倍率按中位报，不按最好那次报。
大尺寸（n≥65536）上这 37 µs 摊进 1–4 ms，实测比值 0.56–1.30 全在噪声里，不构成收益证据。

---

## 可复算的数字（全部来自 `benchmarks/run_benchmarks.py` 与 `pytest`）

**设备模型（解析值，假设机）**

| 量 | 值 | 公式 |
|---|---:|---|
| 峰值 FP32 算力 | 26.2144 TFLOPS | `sm_count(64) × 128 cores × 2 × clock(1.6GHz) / 1000` |
| 理论带宽 | 102.4 GB/s | `1.6GHz × 2 × 256bit/8` |
| roofline 交叉点 | 256.0 FLOP/B | 峰值算力 / 带宽 |

**访存合并（`n=1024`，一个 warp 的 32 lane）**

| 形态 | load 事务数 | 合并效率 |
|---|---:|---:|
| 连续访存（相邻 lane 读相邻地址） | 64 | 1.00 |
| 跨步 32 元素 | 2048 | 0.05 |

→ 同样一次加法，**事务数放大 32×**，字节请求数却完全一样。这就是「访存合并」
比「算法复杂度」更影响性能的直接证据。

**分支发散（branchy ReLU）**

| 输入 | 发散率 | lane 效率 |
|---|---:|---:|
| 正负混合 | 1.00 | 0.667 |
| 全正 | 0.00 | 1.000 |

**融合省下的访存（等式，不是估算）**

`A(64,32) @ W(32,48) + bias → gelu`，`bm=32, bn=16, bk=16`：

```
未融合 74112 B  →  融合后 49536 B
差值   24576 B  == 2 × |C| == 2 × 64 × 48 × 4 B
```

`2 × |C|` 的来历：融合前中间张量 C 要**写回一次全局内存、再读出来一次**，
融合后这两笔都没了。测试 `tests/test_compiler.py::test_fusion_saves_exactly_two_intermediate_writes`
把这条等式钉成断言；`benchmarks` 里还有一个 `BN ∤ N` 的对照行，展示 tile 补齐
会让计数字节大于真实张量字节（代价模型的已知口径，见「边界」）。

---

**共享内存分块：省的不是 HBM 流量**

`A(256,256) @ B(256,256)`，tile=32 / 64，两个版本各自跑一遍：

| tile | 未用 smem 访存 (B) | 用 smem 访存 (B) | 字节相等 | 数值一致 |
|---|---:|---:|---|---|
| 32 | 4456448 | 4456448 | True | True |
| 64 | 2359296 | 2359296 | True | True |

**字节数完全相等**——这是整个仓库里最容易被讲错的一条。共享内存省的是
global → L1 的往返与 bank 冲突，不是 HBM 流量：每个 block 仍然要把自己的 A/B
面板从全局读一遍。所以「加了 smem 就该变成 compute bound」是错的，
`tests/test_smem.py::test_smem_tiling_does_not_change_global_bytes` 就是钉这件事的。

**真正决定 memory/compute 的是复用与规模**

| 方阵 n | 逐块重读下界 (B) | 下界 AI | 下界受限 | 理想复用上界 (B) | 上界 AI | 上界受限 |
|---|---:|---:|---|---:|---:|---|
| 512 | 17825792 | 15.53 | memory | 3145728 | 88.0 | memory |
| 1024 | 138412032 | 16.00 | memory | 12582912 | 176.0 | memory |
| 2048 | 1090519040 | 16.25 | memory | 50331648 | 352.0 | compute |

理想复用（每个输入只从 HBM 读一次）下方阵 GEMM 的 `AI = N/6`，
交叉点 256 FLOP/B 需要 **N ≥ 1536**——而把 tile 从 16 加到 128，
AI 只从 4.27 涨到 29.59，离交叉点差一个数量级。**调 tile 翻不动 bound，
是这里的算术决定的，不是调参不够努力。**

**bank 冲突：同一个算子，行宽差 1 个 float**

| 共享内存行宽 (float) | 访问次数 | bank 冲突轮次 | 冲突率 |
|---|---:|---:|---:|
| 32 | 1056 | 992 | 0.9394 |
| 33 | 1056 | 0 | 0.0 |

按列读行主序面板时，行宽 32 让 32 个 lane 全落 bank 0；行宽改成 33 全部散开。

---

**PrivateUse1 设备后端：`torch.device("gkern")` 能建出来，算子还跑不了**

```python
from gkern.torch_ext import register_device_backend
register_device_backend("gkern")        # 改名 + 注册设备模块 + 生成 .gkern() 方法
torch.device("gkern", 0)                # gkern:0  ← 合法
torch.gkern.device_count()              # 1
torch.empty(4, device="gkern")          # NotImplementedError ← 刻意的
```

最后一行不是 bug，是这一层的**边界**：PrivateUse1 的内存分配只能在 C++ 注册
（`c10::PrivateUse1Allocator` + `TORCH_LIBRARY_IMPL(aten, PrivateUse1, m)`），
纯 Python 接管不了 `aten::empty` 的 dispatch。缺口清单在
`device_backend.GAPS` 里（分配器 / 算子内核 / stream-event / 设备侧 autograd / 显存统计），
`describe()` 输出「接了哪几层」。测试把这条失败钉成断言——宁可它红，
也不要一个「数值对、设备掺假」的假成功。

顺带纠一个常见混用：`torch.compile(backend="gkern")` 与 PrivateUse1 设备后端
**不是一件事**——前者只接管图的分段与执行，张量仍在 CPU 上；后者要求张量真的
具有第三种设备类型、dispatch key 切到 PrivateUse1。见 `docs/ecosystem.md` E.1 的对照表。

---

**C++ 侧：同一份语义的第二实现，以及它与 Python 的语义差**

`csrc/gkern_cpp.cpp` 把两个最热的访存判据（事务计数、bank 冲突）用原生代码重写一遍，
通过 pybind11 暴露成可选扩展 `gkern_cpp`：

```bash
pip install pybind11 && pip install -e ".[cpp]" --no-build-isolation
PYTHONPATH=src python3 scripts/verify_cpp.py
```

`scripts/verify_cpp.py` 是硬门禁：模块缺失直接 `exit 2`（不允许「没构建就算通过」），
存在时跑 1200 组随机/边界输入的逐值对拍，再量一次同工作量的耗时
（1M 偏移：`count_transactions` 约 9×、`warp_bank_conflicts` 约 33×，本机 Ryzen 7 5800H）。

写这份代码暴露的真问题不是性能，而是**跨语言语义差**：Python 的 `//` 向下取整，
C++ 的 `/` 向零截断，`[-1, -128, -129, 0]` 在 Python 里是 3 个事务段、在朴素的 C++
里是 2 个。`csrc/gkern_cpp.cpp` 里因此手写了 `floor_div`——这是坑 #11。

**混合精度：精度是免费的，但必须显式选**

`gkern.ops.mixed_precision` 把「累加精度」写成 IR 里的显式舍入点（`tl.round_bf16`），
softmax 在四个位置降精度（输入、行最大值、指数结果、归约和）。实测同一个 256×1024 输入：

| 累加精度 | 最大绝对误差 | 访存 (B) | FLOP |
|---|---:|---:|---:|
| fp32 | 5.96e-08 | 4194304 | 2621440 |
| bf16 | 5.87e-03 | 4194304 | 3671040 |

访存字节**完全相同**、FLOP 只多四次舍入——所以「用不用 bf16 累加」是一个纯粹的
数值决策，而不像很多人以为的那样是性能决策。误差大了约 10 万倍这件事，被写成了
`tests/test_mixed_precision.py` 的断言，防止哪天实现偷偷没降精度却还挂着 bf16 的名字。

**这一格在真实 GPU 上还没量**（Kaggle 每周 GPU 额度 2026-11-01 已用尽：32.75h/30h、
剩余 0.00h，`kaggle kernels push` 被平台拒绝）。脚本 `benchmarks/triton/bench_bf16_softmax.py`
已提交、可直接跑，缺口与补齐命令写在 `docs/cloud-reconciliation.md` 最后一节——
不写「应该差不多」这种话。

> 2026-12-04 追注：这台机器自己就有卡了（见上文「边界」段），所以这一格的
> 环境阻塞已经解除，缺的只是**排期**——不是能力。同一天新增的
> `benchmarks/device_peak.py` 已经把「分母」在 RTX 3060 上量掉了，
> `benchmarks/gpu_bench.py` 的算子表也有了第一版读数（见下方「真卡基准」）；
> bf16 softmax 这一格 2026-12-04 傍晚已经量了：`softmax bf16 4096×1024` 0.0582 ms、
> 288.2 GB/s = 本次分母（314.7）的 **91.6%**，而同一形状的 fp32 是 307.7 GB/s（97.8%）
> ——**字节减半、时间减半（1.87×）但带宽效率低 6 个点**。下沉到 `benchmarks/gpu_bench.py`
> 的算子表里，不再是一句「应该差不多」。

---

**真卡基准：先把分母量出来，再报百分比（RTX 3060 Laptop，2026-12-04）**

```bash
python3 benchmarks/device_peak.py                    # 分母：HBM 带宽 / fp16·bf16·fp32 算力
PYTHONPATH=src python3 benchmarks/gpu_bench.py       # 算子：真卡计时 + 占实测峰值的百分比
```

分母（CUDA events；带宽扫 64/256/512/1024 MiB 取最大）已落盘在
`benchmarks/results/device_peak.json`（`measured_at_unix` 1796439779）：

| 项 | 实测 | 口径 |
|---|---|---|
| HBM 带宽 | **314.7 GB/s** | `copy_` 多尺寸取最大，2×字节/时间 |
| fp16 matmul | **22.48 TFLOP/s** | 4096³ cuBLAS |
| bf16 matmul | **22.65 TFLOP/s** | 4096³ cuBLAS |
| fp32 matmul | **4.62 TFLOP/s** | 4096³，TF32 关 |

**算子表（2026-12-04 19:12 那次运行；先烧了 1534 ms 预热把 SM 时钟从空载档拉到
1425 MHz 再计时，启动地板 15.1 µs，三道门全过。产物就在 `benchmarks/results/`）**

| 算子 | ms | GB/s | TFLOP/s | roofline_ms | roofline× | bound |
|---|---|---|---|---|---|---|
| vector_add n=4194304 | 0.1615 | **311.6** | — | 0.1599 | 1.01 | bandwidth-bound |
| vector_add n=262144 | 0.0044 | 714.4 | — | 0.0100 | 0.44 | launch-bound（工作集 3 MB 进了 L2） |
| softmax fp32 4096×1024 | 0.1091 | **307.7** | — | 0.1066 | 1.02 | bandwidth-bound |
| softmax bf16 4096×1024 | 0.0582 | **288.2** | — | 0.0533 | 1.09 | bandwidth-bound |
| softmax 64×4096 | 0.0080 | 262.6 | — | 0.0067 | 1.20 | launch-bound |
| matmul fp16 4096³ | 6.9958 | 28.8 | **19.646** | 6.1138 | 1.14 | compute-bound |
| matmul fp16 1024³ | 0.1452 | 86.7 | 14.790 | 0.0955 | 1.52 | compute-bound |
| matmul fp32 4096³ | 29.2760 | 6.9 | 4.695 | 29.7487 | 0.98 | compute-bound |
| fused_mlp 1024×512×1024 | 0.1909 | 44.0 | 5.624 | 0.2324 | 0.82 | compute-bound |
| fused_mlp 512³ | 0.0680 | 46.3 | 3.948 | 0.0581 | 1.17 | compute-bound |

完整表共 23 行（另有 `max_abs_err` 列，最大 0.163 出现在 fp16 4096³），
`gpu_bench.py` 的输出格式逐行对应。这里只留十行，因为其余行说的是同一件事。

读数：`vector_add n=4194304` 311.6 GB/s = 本次分母（314.7）的 **99.0%**，是这张表里
唯一真正吃满 HBM 的行；`softmax fp32 4096×1024` 307.7 GB/s（**97.8%**）是第二行——
行归约只要工作集够大，同样是带宽受限；bf16 那一行 0.0582 ms 读 288.2 GB/s（**91.6%**），
**字节减半、时间减半（1.87×）但从没跑过 fp32 的带宽效率**，这才是 bf16 省的是字节
而不是「数字变漂亮」。`matmul fp16 4096³` 19.646 TFLOP/s = 分母（22.48）的 **87.4%**，
而 `roofline× 1.14` 大于 1——分母量的是「持续负载下」的峰值，4096³ 只跑 7 ms、时钟还在
boost 档；同一个 matmul 在 `1024³` 只有 14.790 TFLOP/s（**65.8%**）——边长砍到 1/4、
FLOP 砍到 1/64，就用不上满卡的并行度。**同一个算子报百分比必须带形状**，否则 66% 和
87% 会被读成「实现变好了」而其实只是规模变了。`fused_mlp 1024×512×1024` 的
`roofline× 0.82` 是这张表里离峰值最远的算得出来的行——它既不是小形状也不是 L2 命中，
是 fp32 融合算子的真实缺口（下一节「访存快路径」的 profile 解释了缺口在解释器不在访存）。
小形状的 `roofline×` 高达 214，全是 15 µs 启动地板压出来的，`bound` 列标了 `launch-bound`。

**预热这一步是踩出来的**：同一个脚本在 04:12（未预热）与 07:25（预热）两次运行的
`matmul fp16 4096³` 是 20.103 与 23.083 TFLOP/s，差 **13%**（19:12 这次在预热下是
19.646，说明**同一口径下不同时刻仍有 15% 的机器噪声**，跨次比较只能到「同一档」）；更早 06:5x 那次没这 13%，
但小用例比大用例还慢（`n=4096` 0.0111 ms > `n=262144` 0.0099 ms）——空载时 SM 时钟只有
**210 MHz**，第一批判出来的是时钟爬坡不是算子。现在 `main()` 在第一次计时前先跑
约 0.6 s 的 2048³ fp16 matmul，并把预热前后的 SM 时钟写进 JSON 的 `warmup` 字段。

**为什么这张表不能随手重跑**：`gpu_bench.py` 有三道门（有没有别人在用卡 → 显存够不够
→ 同一 kernel 的 p90/p50 是否离散），任何一道不通就 `exit≠0` 且**不写结果**。同日
04:31 的一次运行被抓了现行：另一个会话的 `llama-server` 占着 4.6 GiB 在算，fp16 `256³`
被计时成 **25.8 ms**、`roofline×` 冲到 **10327**——同一份代码在安静的卡上是 0.0197 ms。
那种数不许进表，那次的产物当场删除。**判据不是「空闲显存」：显存空闲不代表 SM 空闲。**

复现（整表约 5 分钟，卡必须空；`--peak-json` 复用上面那份分母，`--peak-max-age-h` 默认 24）：

```bash
python3 benchmarks/device_peak.py
PYTHONPATH=src python3 benchmarks/gpu_bench.py --peak-json benchmarks/results/device_peak.json
PYTHONPATH=src python3 benchmarks/triton_fused_mlp.py     # 融合 MLP：Triton 对照 torch 两段式
PYTHONPATH=src python3 benchmarks/triton_fused_mlp.py --precision-scan   # ieee/tf32/tf32x3 精度-速度
PYTHONPATH=src python3 benchmarks/triton_fused_mlp.py --tune             # 扫分块（换卡时）
```

**融合算子的实测缺口：Triton 把 epilogue 搬进循环尾部（2026-12-04 19:2x）**

`gpu_bench.py` 里 `fused_mlp 1024×512×1024` 的 `roofline× 0.82` 是这张表里离峰值最远
的一行，原因很具体：torch 的写法 `gelu(addmm(bias, a, w), out=out)` 是**两个 kernel**，
addmm 写一遍 `C`、gelu 再读一遍写一遍——多出来的 `2·M·N·4` 字节按 314.7 GB/s 算是
26.7 µs，占 191 µs 的 13%。`benchmarks/triton_fused_mlp.py` 把 bias 与 gelu 搬进
`tl.dot` 累加循环的尾部，这一趟就不存在了：

| 形状 | dtype | Triton ms | torch ms | torch/Triton | TFLOP/s | 占峰值 | 最大误差 |
|---|---|---|---|---|---|---|---|
| 64×32×48 | fp32 | 0.0270 | 0.0189 | 0.70× | 0.007 | 0.2% | 0.000473 |
| 64×32×48 | fp16 | 0.0278 | 0.0284 | 1.02× | 0.007 | 0.0% | 0.00638 |
| 512×512×512 | fp32 | 0.0669 | 0.0716 | 1.07× | 4.011 | 86.8% | 0.000501 |
| 512×512×512 | fp16 | 0.0277 | 0.0348 | **1.26×** | 9.709 | 43.2% | 0.0313 |
| 1024×512×1024 | fp32 | 0.1839 | 0.2170 | **1.18×** | 5.840 | 126.4% | 0.000505 |
| 1024×512×1024 | fp16 | 0.0710 | 0.0820 | **1.15×** | 15.120 | 67.3% | 0.0313 |
| 2048×2048×2048 | fp32 | 2.7957 | 3.1212 | **1.12×** | 6.145 | 133.0% | 0.000608 |
| 2048×2048×2048 | fp16 | 0.6344 | 0.6794 | 1.07× | 27.082 | 120.5% | 0.0631 |

读数三句：①省掉的正是那一趟——预测 26.7 µs、实测省 33 µs（`1024×512×1024` fp32
1.18×），同一形状下 Triton 的 `roofline× 0.79` 与 torch 的 0.82 几乎一样，**说明缺口不在
访存而在「多跑了一趟」**；②fp16 在 2048³ 做到 **27.08 TFLOP/s（分母的 120.5%）**——超过
100% 不是超频，是分母量的是 4096³ 持续负载、这里跑在 boost 时钟（同一条口径说明第 3 条），
所以这一行只该看「比 torch 快 1.07×」；③`64×32×48` 的 fp32 是唯一输的一格（**0.70×**，
27 µs 对 torch 19 µs）——那个形状只有两个 2048 元素的 tile，启动地板的 11.5 µs 已经超过
一趟 epilogue 的 0.1 µs，融合没有东西可省。

分块不是写死一个：`pick_config()` 按形状分三档（`M<=64` 用 32 行；`M*N>=4e6` 用 128 宽；
其余 64×64），阈值来自 8 形状 × 8 配置的一次扫描。**默认不用 `triton.autotune`**：本机
是共享的，`do_bench` 被别人的负载带偏过——2048³ fp16 上它选了 128×128×32/w8（同进程
0.9062 ms），而 64×128×32/w4 是 0.8143 ms，差 11%。`--autotune` 留着给换卡时用；
计时改成「Triton 与 torch 交替、重复 3 轮取最小」，因为顺序一换比值就能从 0.80× 翻到
1.01×（见上文访存快路径那节的同一条教训）。

**精度换速度：TF32 值 1.45×，代价是三位十进制精度（同一脚本 `--precision-scan`）**

上一节说「fp32 大形状追不平 cuBLAS，因为 IEEE fp32 的 `tl.dot` 用不上张量核」——
那换成 TF32 值多少？这一栏把耗时和**相对 fp64 参考的误差**一起给（只给速度是耍流氓）：

| 形状 | ieee ms | tf32 ms | ieee/tf32 | tf32x3 ms | ieee 相对误差 | tf32 相对误差 | torch TF32 ms |
|---|---|---|---|---|---|---|---|
| 512×512×512 | 0.0504 | 0.0347 | **1.45×** | 0.1483 | 5.1e-06 | 8.1e-04 | 0.0590 |
| 1024×512×1024 | 0.1847 | 0.1286 | **1.44×** | 0.5137 | 4.2e-06 | 7.3e-04 | 0.2558 |
| 2048×2048×2048 | 3.5538 | 2.3822 | **1.49×** | 9.4734 | 2.4e-06 | 7.7e-04 | 2.2432 |

三句读数：①**TF32 稳定值 1.45–1.49×**，与形状无关——这是「张量核 vs SIMT」的比值，不是
调参问题；②代价是相对误差从 **4e-6 掉到 8e-4**（约三位十进制），所以「要不要开」是精度
预算问题，不是快慢问题；③`tf32x3`（三次 TF32 拼回 fp32）误差确实回到 4e-6，但**比 IEEE
还慢 3 倍**——在这张卡上没有使用价值，列出来是为了别有人以为它「两头都要」。

注意最后两列：全矩阵 `2048³` 上 **cuBLAS 的 TF32（2.2432 ms）比我这个 Triton TF32（2.3822 ms）
还快 6%**——融合 epilogue 省下的那趟读写（0.107 ms）确实拿到了，但 GEMM 本体仍差一点。
也就是说：同一精度下 cuBLAS 的 GEMM 更优，我们的优势只在「少跑一趟 epilogue」。

三条口径说明（它们不依赖某个具体数字，先写清楚免得下次读表读错）：

1. **启动地板必须单独量**：64 元素的 `add` 要十几微秒，小形状的 `GB/s` 是它压出来的
   假带宽，不是 HBM 的功劳。表里 `bound` 列标 `launch-bound` 就是干这个的。
2. **工作集装进 L2 时 `GB/s` 可以超过 HBM 峰值**——那不是超频，是没在测 HBM，
   所以 `bound` 列还会标 `cache-resident`。
3. **`roofline×` 略小于 1 是可能的**：分母是持续负载下量的峰值，短 kernel 跑在 boost
   时钟上；笔记本 80 W 功耗墙下，这中间的差就是被功耗吃掉的频率。

顺带查出一处口径约定：`gkern` 的代价模型把 `C += A@B` 记成「乘法 2 + 累加 1」= 每 MAC
3 个 FLOP，而 torch/cuBLAS 惯例是 FMA 记 2 个。证据是 64³、bk=16 时模型恰为
`524288 × 33/32`，bk=32 时 `× 65/64`——比值只跟随 bk，正是「每步多一次累加」的指纹。
`benchmarks/gpu_bench.py::check_accounting()` 把这条钉成测试断言，免得两张表的 FLOP 口径
混用（该断言在 CPU 上就能跑，`tests/test_gpu_bench.py` 里）。

---

**云端实测：T4 上量一次，再回头问模型准不准**

本仓库其他数字都是 CPU 上可复算的机制演示；唯独这一节是**真实 GPU 实测**，
两者混用就是自欺，所以证据、脚本、对账三者分开写：

| 项 | 值 |
|---|---|
| 平台 | Kaggle 私有 kernel，Tesla T4（40 SM） |
| 环境 | torch 2.11.0+cu128、triton 3.6.0、Python 3.13.15 |
| 采集 | `benchmarks/triton/bench_softmax_triton.py`（`do_bench` warmup=25/rep=100） |
| 证据 | `benchmarks/results/triton_softmax_t4.json`（带 provenance） |
| 对账 | `benchmarks/analyze_triton.py --write-report` → `docs/cloud-reconciliation.md` |

三条结论（每条都在对账文档里带表）：

1. **模型是严格下界**：实测/预测 = 1.36～1.40，即 71%～74% 的理论带宽；
   五档 shape 的受限类型判得全对（都是 `memory`），但别把 `predicted_ms` 当成能跑到的时间。
2. **小 shape 掉到 49%**：cols=512 时占用率不足，模型的问题定义里就没有这一项。
3. **手写 Triton fused softmax 没稳定赢过 `torch.softmax`**（cols=512 慢 26%，
   1024/2048 快约 1.08～1.10×，4096/8192 反而慢 3%～5%）。CPU 侧的字节账
   「融合省掉中间张量」是真的，但它推不出「手写 kernel 更快」——
   eager 行 softmax 本身已是单遍带宽受限实现。

---

**工作分解：tail 值钱，但只有把工作切细才治得了它**

矩阵乘在硬件上不是「一次算完」，而是把输出切成 tile 铺到 SM 上排队。100 个 tile
铺 40 个 SM：40 + 40 + 20 —— 最后一波一半 SM 空转，整体利用率 0.83。这个账在
`gkern/schedule/` 里是可复算的整数，不是直觉（数字来自 `benchmarks/results/bench.md`）：

| 形状 | 策略 | 单元数 | 波次 | 利用率 | 边界部分和 | 额外流量 (B) | 预测 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| 1280×1280×528 | naive | 100 | 3 | 0.8333 | 0 | 0 | 0.255034 |
| 1280×1280×528 | split-K(2) | 200 | 5 | 1.0000 | 200 | 26214400 | 0.212528 |
| 1280×1280×528 | stream-K | 3300 | 83 | 0.9940 | 39 | 5111808 | 0.213816 |
| 1280×1280×528 | persistent | 100 | 3 | 0.8333 | 0 | 0 | 0.255034 |
| 256×256×8192 | naive | 4 | 1 | 0.1000 | 0 | 0 | 1.318964 |
| 256×256×8192 | split-K(16) | 64 | 2 | 0.8000 | 64 | 8388608 | 0.164870 |
| 256×256×8192 | stream-K | 2048 | 52 | 0.9846 | 39 | 5111808 | 0.133957 |
| 256×256×8192 | persistent | 4 | 1 | 0.1000 | 0 | 0 | 1.318964 |

四条结论，每条都能从上表读出：

1. **persistent 治不了 tail**：它和 naive 的波指标**完全一样**（0.8333 / 0.1000）。
   常驻块省的是块调度开销，而 tail 是并行度用不满——换谁派发都一样。这一栏留在表里
   就是为了把这个常见误解钉死。
2. **split-K 在宽扁大矩阵上几乎免费**：额外流量 26 MB 看着吓人，但同一形状的计算
   时间是 0.21 ms，26 MB 在 320 GB/s 下只要 0.08 ms——被计算盖住，而利用率从
   0.83 提到 1.00。所以它在这个形状上赢。
3. **stream-K 在「输出极小、K 极深」时翻盘**：256×256 的输出只有 4 个 tile，
   naive 利用率 0.1（40 个槽里 36 个空着）；stream-K 以 k-iter 为单元把粒度细 512 倍，
   利用率 0.98，且只在 39 个跨 worker 边界落部分和（5.1 MB），比 split-K×16 的
   8.4 MB 还少。
4. **同一套模型给出不同推荐**：`recommend()` 在 1280³ 上选 split-K、在 256×256×8192
   上选 stream-K。这是它有用处的证据——如果两个形状都给同一个答案，这套模型就该删。

「边界部分和」那一列**不是闭式公式算的**：`streamk_units()` 把 3300 / 2048 次 k-迭代
真的切成连续区间（分别 139 / 43 段），再从划分里数出「哪些 tile 被多个 worker 累加」。
闭式 `capacity−1 = 39` 只是上界，本机两个形状恰好都等于 39——凑巧相等不算数，
所以测试断言的是「两套账必须一致」，一旦划分改了而表里的数没改，闸就红。

诚实边界：`predicted_ms` 只含「计算 ÷ 利用率」与「字节 ÷ 带宽」两项，
不含发射延迟、占用率爬坡、L2 命中（见 `docs/ARCHITECTURE.md` §8.2 的缺口清单）。
它能在策略之间排序，不能预测墙钟。

---

## 开发中实际踩到并修掉的十一个坑

每一条都是**先有失败的症状、再定位根因**，不是事后编的故事：

1. **掩码状态存了两份**（`gpgpu/kernel.py`）。`WarpContext` 另存了一份 `_mask`，
   而 `branch()` 在 then/else 内部改的是 `warp.mask`。结果两个分支都按「全活跃」
   写入，后写的覆盖先写的——ReLU 输出全 0（实测 1024 个元素里 497 个错）。
   修法：掩码只留一份真相，`mask` 直接是 `warp.mask` 的视图。
2. **标量被 `int()` 截断**（`compiler/dsl.py`）。`scale=1.7` 被绑成 `1`，
   梯度看着对、结果全错。修法：保留 `int/float/bool` 原类型。
3. **LayerNorm 尾部 lane 污染方差**（`compiler/codegen.py` 的归约语义）。
   被掩掉的 lane 参与 `(x-mean)²` 求和 → 方差偏大。修法：`tl.where(mask, x*x, 0)/N`。
   这是所有「带 reduce 的 kernel」的经典坑。
4. **二维缓冲区被当二维索引**（`compiler/codegen.py`）。GPU 的地址空间是一维的，
   2D numpy 数组直接拿算出来的线性下标去索引会 `TypeError`。修法：一律 `reshape(-1)`。
5. **融合后残留中间缓冲区**（`compiler/passes.py`）。融合把 C 的写读都消掉了，
   却还在 `inputs` 里留了 `C`，执行时报 `KeyError: 缺少输入缓冲区 C`。
   修法：`pop` 掉——但**只在 A 自己不读 C 时**成立。就地读写的生产者被 `pop` 之后
   仍会 KeyError，所以这条修法配了判据：`can_fuse` 拒绝「A 也读 buffer」的组合。
6. **融合判据不足会产出静默错结果**（`compiler/passes.py`，最隐蔽的一个）。
   早期 `can_fuse` 只查 grid/输出/被读三条，于是 A 写 `C[i]`、B 读 `C[i+1]` 这种
   halo 访问也被判成可融合，融合后是一整条旋转，`max|Δ| = 1.894` 却**不报错**。
   同批被误判的还有 shape 不匹配、dtype 不匹配、就地读写、多次写、跨 lane 归约。
   修法：判据扩到七条（见 `docs/ARCHITECTURE.md` §4），七类都写成拒绝用例
   （`test_fusion_gate_rejects_*` 共七条），并验证过「拿旧版 `can_fuse` 跑这组测试必红」。
7. **`register_autograd` 签名变了**（`torch_ext/custom_ops.py`）。2.14 上是
   `register_autograd(backward, *, setup_context=...)`，按早期文档写成位置参数
   `(setup, backward)` 直接 `TypeError`。
   另有一个更要命的：FX 图输出是 `((t,),)`，后端回裸 tensor 会被 Dynamo 按序列取
   `[0]` → 结果变成 0 维标量（实测 `torch.Size([]) != torch.Size([37])`）。
8. **编译期与运行期语义不一致**（`torch_ext/`，第二隐蔽的一个）。真实实现经 numpy
   只能算 float32，但 `register_fake` 照单全收任意 dtype：`float64` 输入时 fake 报
   `float64`、real 悄悄降成 `float32`——`torch.compile` 最典型的「图里说一套、跑出来
   另一套」。同批还有三处：`fused_mlp` 的 `K % BK == 0` 只在 real 校验（编译期过、
   运行期炸）、CUDA/meta 张量在 `try_lower` 里没被拒（运行期抛的是与「下沉失败」无关的
   `TypeError`，Dynamo 侧接不住）、`explain(obj)` 无视参数直接回 `REPORTS` 第一条
   （问 A 答 B）。修法：real/fake 共用同一份校验、`try_lower` 先拒非 CPU 与符号形状、
   `REPORTS` 改按 Dynamo 的 `CompileId` 归档。
9. **bank 冲突按整块 tile 算，得出了一个不存在的结论**（`gpgpu/memory.py`）。给
   `SharedMemory` 加共享内存分块后，一次**无冲突**的整块写被算成 31 倍冲突：
   因为 `bank_conflict_degree` 把 1024 个元素当成「一次访问」一起求最大 bank 命中数，
   得出「1024 次访问撞在 32 个 bank 上」。硬件真正一起发射的单位是 **warp**，
   所以必须按 32 个 lane 分组。修法：新增 `warp_bank_conflicts()`，按 warp 切块求和
   （实测行宽 32 从「32736 轮冲突」纠正为 992，行宽 33 从 31744 纠正为 0）。
10. **整数地址算术被当成 FLOP，把算术强度抬高了 4.8%**（`compiler/costmodel.py`）。
   `analyze()` 原来对 `add/mul` 一律按 numel 计浮点，于是 GEMM 里的偏移量计算
   （`rm2 * K + rk_r`，int64）也被算成浮点运算：n=1024 的算术强度从 176.0 虚高到
   184.5，roofline 判定跟着漂。修法：只对浮点 dtype 的节点计 FLOP。

11. **`from ..compiler import run` 拿到的是「编译并跑」，不是「跑一个 Program」**
   （`ops/online_softmax.py`）。把已经编译好的 `Program` 传进去，报的是
   `TypeError: Program(online_softmax_rows, instrs=118, grid=(4,)) is not a callable
   object` —— 报错指向 `inspect`，离真正的原因隔了两层。正确的入口是
   `compiler.codegen.run(program, buffers)`，两者同名不同义。
   这类「同名不同义」的坑比逻辑错更难查：它不产生错误数值，只在调用方式上设一道坎。

---

## 测试与自检闸

```bash
PYTHONPATH=src python3 -m pytest              # 225 passed（2026-12-06 实测：构建了 gkern_cpp，0 skipped）
PYTHONPATH=src python3 scripts/verify_numbers.py            # 重算文档里每个数字
PYTHONPATH=src python3 scripts/verify_numbers.py --selftest # 证明这个闸会红
```

仓库现有 **189 个测试函数**，pytest 收集 **225 条用例**（2026-12-06 实测：构建了
C++ 扩展时 225 passed / 0 skipped；临时移走 `src/gkern_cpp*.so` 再跑同一套件是
203 passed / 1 skipped，差的 22 条正是 `tests/test_cpp_kernels.py`）。这个「函数个数」被 `verify_numbers.py` 当断言盯着——
用例数会随可选扩展变，函数个数不会，所以拿它做机器无关的文档闸。

`scripts/verify_numbers.py` 是「文档数字会漂移」这个问题的可执行对策：它把
README/文档里出现的每个数值（26.2144 TFLOPS、102.4 GB/s、64/2048 事务、
0.667 效率、74112/49536/24576 字节）从代码重算一遍，不一致就 `exit 1`；
`--selftest` 会故意把一项期望值改错、再跑同样的检查，必须报错才算闸有效。

- `tests/test_gpgpu_model.py`：峰值算力/带宽/交叉点、事务计数、合并效率、
  发散率、bank 冲突（含「门能红」的反例）。
- `tests/test_compiler.py`：算子对拍、标量不截断、融合省访存等式、`can_fuse` 双向门、
  roofline 受限判断、缺输入缓冲区报错。
- `tests/test_ops.py`：六个算子的空输入 / shape 不匹配 / `BLOCK_N < N` / `K % BK`
  等**边界拒绝**。
- `tests/test_torch_ext.py`：自定义算子前向/反向对拍、`torch.compile` 端到端、
  每一种不支持语义的回退都必须给出原因；另有**编译期与运行期语义一致性**的一组：
  非 float32 在 real/fake 两端都拒绝、`fused_mlp` 的 `K % 16` 与形状约束两边都校验、
  非 CPU 张量与符号维度在 `try_lower` 就干净回退、`explain(obj)` 只回答**该对象**的结论。
- `tests/test_smem.py`：共享内存分块的**反直觉不变量**（字节数必须与 global-only 完全相等）、
  bank 冲突按 warp 分组的 992/0 两档、复用上界只在 n≥1536 才翻成 compute。
- `tests/test_cpp_kernels.py`：C++ 扩展（`gkern_cpp`）与 numpy 参考实现**逐值对拍**——
  含负偏移这条跨语言语义差（Python 的 `//` 向下取整、C++ 的 `/` 向零截断，
  `[-1,-128,-129,0]` 是 3 段而不是 2 段）、尾块不足 32 lane 时的 warp 冲突计数。
- `tests/test_mixed_precision.py`：`round_bf16` 与 `torch.bfloat16` 的**位模式级**一致
  （含 tie-to-even 与 NaN/Inf）、bf16 累加的误差比 fp32 大 100 倍以上、
  两条路径的访存字节完全相同而 FLOP 只多四次舍入。
- `tests/test_online_softmax.py`：分块在线 softmax 与两遍扫描**数值一致**、
  尾块（1000 列 / 块 256）行和为 1、大偏移不发散，以及字节账
  **差恰好等于一整遍输入**（`4×512×4` 字节）——省的是确定的流量，不是玄学。
- `tests/test_schedule.py`：波量化（100 单元铺 40 槽 → 3 波、最后一波空 20 槽）、
  四种分解的单元数与额外流量，以及**结论随形状翻转**（宽扁大矩阵推荐 split-K，
  输出极小 K 极深推荐 stream-K）。
- `tests/test_package.py`：公开 API 契约（`from gkern.torch_ext import register_backend`
  必须真的可用——这个包曾一度缺 `__init__.py`，`import gkern` 正常但公开名字导入失败）。

---

## 路线图

- [x] SIMT 执行模型（掩码 / 发散 / 事务 / bank 冲突）
- [x] Triton 风格 DSL → IR → pass → 执行器 / 代价模型
- [x] 六个算子与 numpy 逐元素对拍
- [x] 算子融合（省访存等式可复算）与分块 autotune
- [x] `torch.library` 自定义算子（前向 / fake / autograd / schema）
- [x] `torch.compile(backend="gkern")` 自定义后端（含回退原因）
- [x] 共享内存分块 GEMM + 复用上界模型（`reuse_bound`：理想 L2 复用下 `AI = N/6 + N/192`，
      n=2048 首次判为 compute；同时证明 smem 本身不改 HBM 字节）
- [x] `PrivateUse1` 设备后端骨架（设备对象与查询函数接上，分配器 / kernel 缺口清单化）
- [x] 云端 GPU 实测 + 代价模型对账（T4：`docs/cloud-reconciliation.md`）
- [x] 分块在线 softmax（输入只读一遍，字节账差恰好一整遍输入）
- [x] 调度层：波量化 + naive / split-K / stream-K / persistent 四种分解的账与推荐
- [x] C++ 第二实现（pybind11，跨语言语义差用 `floor_div` 钉住）+ bf16 混合精度
- [ ] 真实国产卡上的算子对拍（等算力到位后，把「模拟」换成「实测」）

## 延伸阅读

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)：三档保真度、IR 为什么是线性指令表、融合不变量的边界、代价模型的两个口径、调度层的波量化与工作分解。
- [docs/jd-mapping.md](docs/jd-mapping.md)：招聘要求 ↔ 本仓库可运行证据逐条对照，**含三个必须承认的缺口**。
- [docs/ecosystem.md](docs/ecosystem.md)：正表 30 行 / 28 个唯一仓库，附表 21 行 / 相对正表新增 19 个，全文 51 行 / 47 个唯一仓库（全部 2026-10-31 用 GitHub API 复核）逐个用 GitHub API 验真，含源码入口级阅读路径与失效路径说明。
- [docs/cloud-reconciliation.md](docs/cloud-reconciliation.md)：唯一的硬件实测证据（T4）与代价模型的对账，含「手写 softmax 没赢过 eager」这条不舒服的结论。
- [docs/domestic-card-notes.md](docs/domestic-card-notes.md)：国产卡（昇腾/vllm-ascend）与 CUDA 侧的 attention 源码对照，逐条判定本仓库哪几条建模假设在 NPU 上直接失效。
- [docs/papers.md](docs/papers.md)：8 篇论文的文献地图（在线 softmax / GEMM 分解 / 融合 / 代价模型），每篇都标了「能落成本仓库哪个模块的什么改动」与「我们不做的那部分」。
- [benchmarks/results/bench.md](benchmarks/results/bench.md)：最近一次基准输出（数值墙钟 × 模型预测 × 受限类型 × 融合等式）。

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。

---

## 验收标准与复算

本仓判为合格的条件是 `python3 eval/run_cases.py` 通过率必须为 100%（20/20），且 `make eval` 退出码必须为 0；任何一条失败即判为不合格。

**这是一条硬线，没有分档**：19/20 和 0/20 在判据上等价（都是不合格）。想让阈值松动，
必须同时改这一句和 `eval/cases.jsonl`，不能只改一边——否则「文档说 100%、题库只跑到 19」
就是一句有出处的假话。

### 题库：`eval/cases.jsonl`（20 条，七键 `id/axis/question/expected/mode/verify/source`）

| axis | 条数 | 这个轴在问什么 | 代表题 |
|---|---:|---|---|
| `device/peak` | 1 | 设备解析峰值算力（公式而非实测） | `DeviceInfo().peak_flops_tflops` = 26.2144 TFLOPS |
| `device/bandwidth` | 1 | 理论显存带宽 | `theoretical_bandwidth_gbps` = 102.4 GB/s |
| `device/t4-roofline` | 1 | 换一张卡（T4）交叉点是否跟着变 | `crossover_intensity(DeviceInfo.tesla_t4())` = 25.44 FLOP/B |
| `memory/coalescing` | 2 | 128B 事务计数：连续 vs 跨步 | 相邻 lane 1 个事务；跨步 32 元素 32 个 |
| `costmodel/roofline` | 1 | 假设机的 roofline 交叉点 | 256.0 FLOP/B |
| `warp/divergence` | 1 | 分支发散的实测发散率 | `relu_branchy` 正负混合 → 1.0 |
| `schedule/wave` | 2 | 波量化的末波单元数与非法入参 | `wave_stats(100, 40)` 末波 20；`units=0` 抛 `ValueError` |
| `schedule/gemm-tiling` | 1 | 输出 tile 数（工作单元粒度） | 1280×1280×528 / 128² → 100 |
| `schedule/recommend` | 1 | 结论随形状翻转 | T4 上 1280×1280×528 → `split-k` |
| `schedule/streamk` | 1 | 部分和份数必须从真实划分数出来 | `streamk_partials(...)` = 39（不是闭式 `capacity-1` 猜的） |
| `ops/softmax` | 2 | 行和归一到 1 + BLOCK_N 护栏 | 8×32 行和偏差 < 1e-5；`block_n=8 < N=16` 抛 `ValueError` |
| `ops/matmul` | 2 | 分块 GEMM 对拍 numpy + K%BK 护栏 | 64×32 @ 32×48 误差 < 1e-4；`bk=12` 抛 `ValueError` |
| `smem/bank-conflict` | 1 | 行宽 32 的按列读冲突轮次 | `run_smem_column(32)` → 992 |
| `smem/padding` | 1 | 行宽 33（+1 padding）冲突归零 | `run_smem_column(33)` → 0 |
| `doc/readme` | 2 | 文档数字与代码是否仍然一致 | README 的 26.2144 TFLOPS 行、256×256×8192 stream-K 行 |

模式分布：`expr` 15 条（真调本仓 API 后取 `result`）、`raises` 3 条（断言异常类型名）、
`doc` 2 条（`文件::正则`，只解析本仓文档）。**18 条 expr/raises 全部真跑本仓代码**，
期望值不是抄 README 来的——改一行实现就会变红，这正是这套题存在的意义。

### 三条命令

```bash
python3 eval/run_cases.py            # 期望 20/20，rc=0
python3 eval/run_cases.py --selftest # 期望 19/20，rc=0（把 GP-01 的期望砸成不可能值，必须变红）
make eval; echo rc=$?                # 期望 rc=0（先跑题库，再跑 154 条 pytest）
```

`--selftest` 的语义是「证明这套题不是装饰」：它把第一条 case 的 `expected` 篡改成
`__selftest_impossible_value__`，若仍然 20/20 说明比较逻辑失效（`run_cases.py` 会返回 rc=3）。
这是 AGENTS.md 第 8/21 条的红→绿两段断言在本题库上的落地。

### 数字怎么复算

1. **期望值全部来自代码**：`expr` 题的 `result` 由 `verify` 里那段代码当场算出，
   `python3 eval/run_cases.py --save` 会把逐条结果写到 `eval/run-report.json`
   （`total/passed/failed/failed_by_axis/results`），可以逐条对上。
2. **与既有闸交叉**：`scripts/verify_numbers.py` 的 `EXPECTED` 表覆盖同一批数字
   （26.2144 / 102.4 / 256.0 / 992 / 0 ……）。两处不一致说明文档或代码其中一处漂移了，
   不是「以谁为准」的选择题——先改代码再重算两边。
3. **复算入口不用安装**：题库和 pytest 都走 `PYTHONPATH=src`（src-layout，裸克隆没装也能跑）。
   `eval/cases.jsonl` 每条 `verify` 第一行自己把 `src/` 塞进 `sys.path`，所以
   `python3 eval/run_cases.py` 在仓库根直接可用，不依赖环境变量。
4. **不许把测量结果当判据**：本题库里没有「耗时 < X ms」这类题目。`bench.json` 里的
   `wall_ms` 是逐 block 走 Python 循环跑出来的，随机器抖动，把它写进 `expected` 等于
   把测量当标准。判据只钉**解析值、整数计数、等式与异常类型**。

### 失败归因（按 axis）

`run_cases.py` 不只报一个 `pass_rate`，失败时按 axis 汇总（`failed_by_axis`），
因为「哪一轴红了」比「红了 1 条」信息量大得多。`--selftest` 的真实输出是：

```
19/20 cases passed
失败归因（按 axis）：
  device/peak: 1 条 —— GP-01
SELFTEST: 期望变红；若上面仍全绿则这套题无效
```

三条判读规则（照这个表定位，别一条条猜）：

| 现象 | 归因 | 处置 |
|---|---|---|
| 同一 axis 的 expr **和** raises 一起红 | 该模块接口/签名被改（如 `DeviceInfo` 默认参数、`wave_stats` 改名） | 读报错栈定位到 `source` 指的那行，先修实现再决定是否改题 |
| 只有 expr 红、raises 绿 | 数值漂移，不是签名破坏（典型：`peak_flops` 公式或 `shared_bank_conflicts` 计数口径变了） | 用 `verify_numbers.py` 复算确认新值，改代码或改题**两处同改** |
| `doc/readme` 红而 expr 全绿 | 文档漂移：代码是对的，README 的数字没跟着改 | 只改 README（本仓历史上漂移过两次：58→68→74→141→153 个测试函数） |

`make eval` 的两段也是有意的：题库红说明「判据本身站不住」，pytest 红说明「实现坏了」。
两者同时红时先看 pytest——实现坏了，题库红只是它的回声。
