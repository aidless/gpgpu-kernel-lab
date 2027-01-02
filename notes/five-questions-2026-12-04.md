# 五问审计 · gpgpu-kernel-lab · 2026-12-04

审计者：独立会话（fq-gpgpu）。仓库 HEAD 起点 `f62a7a0`。

## 0. 环境事实与证据边界（先读这一节，它决定每个数字怎么读）

| 事实 | 命令 | 输出 |
|---|---|---|
| GPU 被别的会话占着，本轮**未**跑任何 CUDA 基准 | `nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv` | `4697 MiB, 54 %` |
| 机器负载很高（所有墙钟数字都带噪声） | `uptime` | `load average: 12.8 ~ 16.9`（16 核） |
| Python / numpy | `python3 -V`；`python3 -c "import numpy;print(numpy.__version__)"` | `3.12` / `2.5.2` |
| 静态分析工具 | `which ruff flake8 vulture cloc` | 只有 `ruff`、`flake8`；`vulture`/`cloc` **未安装**（所以下文重复率/死代码用自写 AST 脚本，脚本贴在正文里） |

因此：本轮所有性能数字都是 CPU 侧、且是在负载 13 上量出来的。**同一进程内交替 A/B**（第 1 节的 `ab.py`）是唯一抗噪声的对比方式；两次独立整跑的数字只作参考，会标注"跨进程、不同负载"。

---

## 1. 第一问：性能提升 100 倍

### 1.1 基线（改动前，原样贴）

```
cd "$(git rev-parse --show-toplevel)"
PYTHONPATH=src nice -n 10 python3 benchmarks/run_benchmarks.py
```
原始输出存 `notes/.fq-evidence/bench-baseline.txt`（整份），计时行摘录（列：`numpy 墙钟 ms` / `模型预测 µs`）：

| 用例 | 基线 ms | 模型预测 µs |
|---|---|---|
| vector_add (4096,) | 1.362 | 0.48 |
| vector_add (65536,) | 15.975 | 7.68 |
| vector_add (262144,) | 119.626 | 30.72 |
| softmax_rows (64,64) | 4.155 | 0.32 |
| softmax_rows (64,256) | 3.302 | 1.28 |
| softmax_rows (64,1024) | 5.303 | 5.12 |
| matmul_tiled 256³ tile=16 | 752.457 | 84.48 |
| matmul_tiled 256³ tile=32 | 189.262 | 43.52 |
| matmul_tiled 256³ tile=64 | 35.949 | 23.04 |
| **九行合计** | **1127.4** | — |

### 1.2 profile：钱花在哪（改之前）

`$TMPDIR/fq/prof1.py` 拆分编译/执行：vector_add 262144 编译 0.28 ms、执行 109.1 ms；matmul 256³ tile=16 编译 2.1 ms、执行 787.6 ms → **瓶颈 100% 在执行器，不在编译**。

`$TMPDIR/fq/prof2.py` 按 IR op 计时（matmul tile=32，64 个 block，共 185.9 ms）：`load` 2048 次 51.6 ms（27.8%，25.2 µs/次）、`add` 4288 次 17.2 ms、`const` 7552 次 14.0 ms、`lt` 4224 次 11.7 ms、`expand_dims` 2176 次 11.3 ms（5.2 µs/次）、`dot` 1024 次 6.4 ms。vector_add 262144（1024 个 block，99.6 ms）：`load` 2048 次 40.4 ms（40.6%，19.7 µs/次）。

根因（`src/gkern/compiler/codegen.py:126` 的 `_execute_block` 与 `:163` 的 `_eval`）：**每一条 IR 指令对一个只有 256–4096 元素的 tile 单独发一次 numpy 调用**，单次调用固定开销 2–27 µs，而一次 256³ matmul 有 423 条指令 × 256 个 block = 10.8 万次 Python 层 numpy 调用。算力不是瓶颈，**每 block 的 Python 循环才是**。

### 1.3 改动：整批执行器（本次唯一代码改动，见 git commit）

`src/gkern/compiler/codegen.py` 新增 `execute(program, buffers, stats=None, strategy="auto")`：
- `_can_batch`：无共享内存、grid≥2、所有 op 在可批量集合内 → 走 `_execute_grid`，否则原逐 block 路径（`strategy="block"` 显式走老路径，用于 A/B 与回归）。
- `_execute_grid`：把 grid 切成批（每批中间值上限 `_GRID_BATCH_BYTES = 64 MiB`），**同一条 IR 指令一次作用在整个 batch 轴**（`pid` 变成向量、`load` 用 `(nb,)+shape` 的花样下标、`sum/max` 的 `axis+1`），store 用一次 batched scatter 写完。
- 语义不变：`_scatter` 被两条路径共用；`_align` 把广播补维放在 batch 轴**之后**。

对拍闸：`tests/test_codegen_batch.py`（13 条用例）在 vector_add/matmul/ragged 边/bias_gelu 广播/softmax/layernorm/smem 回退/单 block 回退上，逐元素 `assert_array_equal` 比较两条路径。**门能红**：把 `_align` 注入成"右侧补 1"，bias_gelu 的 maxdiff = 3.992511749267578（非 0），说明这个错会被抓到。

### 1.4 实测倍数（受控 A/B：同进程、交替、各取 5 次最小值）

```
PYTHONPATH=src nice -n 10 python3 notes/.fq-evidence/ab.py     # 脚本已随附
```
```
用例                                block(ms)   auto(ms)      加速
vector_add (4096,)                    1.688      0.389   4.34x
vector_add (65536,)                  24.790      2.997   8.27x
vector_add (262144,)                 82.749      8.398   9.85x
softmax_rows (64,64)                  4.691      0.349  13.44x
softmax_rows (64,256)                 5.086      0.437  11.65x
softmax_rows (64,1024)                4.925      1.056   4.66x
matmul 256^3 tile=16                541.358     61.482   8.81x
matmul 256^3 tile=32                153.476     31.337   4.90x
matmul 256^3 tile=64                 31.981     12.041   2.66x
合计                                  850.742    118.487   7.18x
```

跨进程整跑（两次独立运行、负载不同）合计 1127.4 ms → 83.9 ms ≈ **13.4×**（`notes/.fq-evidence/bench-baseline.txt` vs 改动后同命令输出）。**保守数字取受控 A/B 的 7.2×**；13.4× 里有一部分是两次运行负载不同带来的偏差。

所有非计时行（融合等式 74112→49536=True、BN∤N 行 82432→49664、smem 字节相等 True、bank 冲突 32→992/1056、roofline 表、bf16 精度表）在改动后**逐字相同** → 没有改口径。

### 1.5 100 倍够不够得着？不够。证据是"reference 地板"

同一个算式用 numpy 自己算（同机、同负载、20 次取最小）：

```
native a@b (256^3)   : min=2.35 ms  p50=7.38 ms  max=19.92 ms   (14.3 GFLOP/s)
native a@b (512^3)   : min=1.85 ms  p50=15.94 ms max=39.96 ms   (145.2 GFLOP/s)
native x+y (262144)  : min=0.039 ms
native softmax(64,1024): min=0.197 ms
```

- 九行套件里 3 行是 256³ matmul。基线 35.949 ms ÷ 100 = **0.359 ms**，比 numpy 自己算同一个 256³ matmul 的最小值 2.35 ms 还快 6.5×。**100× 在这台机器上物理不可达**，除非允许换数学等价的不同算法（那就不是"同一份 IR 变快"）。
- 整套的 native 地板 ≈ 3×2.35 + 0.039 + 0.197 ≈ **7.3 ms**（若按 p50 算 ≈ 22 ms）；基线 1127.4 ms ÷ 7.3 ms ≈ **154×** 是"把所有 Python 开销清零、只剩 numpy"的理论上限。
- 现在我们 118.5 ms（A/B 口径），离 native 地板还有 **16×** 的差距。

剩余瓶颈（批量路径 profile，`$TMPDIR/fq/prof3.py`）：matmul tile=16 共 47.3 ms 里 `load` 占 39.4%（18.6 ms / 64 次）、`add` 占 26.1%、`dot` 只占 4.4%；vector_add 262144 共 3.43 ms 里 `load` 占 58.3%。也就是钱全部花在**地址/掩码整数运算 + 花样下标 gather**上：matmul tile=16 每跑一遍要处理 9.3M 个 tile 元素（tile=64 只要 4.0M），而真算法只有 33.5 MFLOP。

**裁决**：采纳本次改动（+7.2×，可复算、语义不变、有对拍闸）。**"100×"这个目标不采纳**——目标值低于同机 numpy 自身的水平（0.359 ms < 2.35 ms），继续在同一种执行模型里不可能达到；要到 100× 必须换执行模型，见第 4 节。实测 7.2×，剩余瓶颈是 IR 逐行解释器本身的地址与掩码整数运算。

---

## 2. 第二问：删掉一半代码，保留所有功能

### 2.1 先证明功能没少

```
cd "$(git rev-parse --show-toplevel)"
PYTHONPATH=src nice -n 10 python3 -m pytest          # 改动前：163 passed
PYTHONPATH=src nice -n 10 python3 -m pytest          # 改动后：180 passed in 22.04s
PYTHONPATH=src nice -n 10 python3 eval/run_cases.py  # 20/20 cases passed（改动前后各一次，均绿）
```

### 2.2 前后行数（真输出）

```
find . -name '*.py' -not -path './.git/*' -exec wc -l {} + | tail -1   # 改动前 8887 total；改动后 8997（+110：整批执行器 + 两个新测试文件）
find src -name '*.py' | xargs wc -l | tail -1                          # 改动前 4489；改动后 4503
find tests -name '*.py' | xargs wc -l | tail -1                        # 2153（改动前）
```
`cloc` **未安装**（`which cloc` 无输出），上面的 `wc -l` 是原始行数；另用 AST 脚本拆出真正代码行：总 8887 行 = 空行 1778（20.0%）+ docstring 1373（15.4%）+ 注释 311（3.5%）+ **实际代码 5679 行（63.9%）**。

### 2.3 可删空间到底有多大（三类，都是实测）

| 类别 | 测量命令 | 结果 |
|---|---|---|
| 重复代码（6 行归一化窗口、跨文件/同文件） | 自写 AST/切片脚本（正文附），对 6798 非空行 | 重复窗口 14 个、占用 186 行 = **2.7%** |
| 死代码（零引用 def/class，排除 dunder 与 pytest 收集的 `test_*`） | 自写符号表脚本 + 逐个 `grep -rn` 复核 | **11 个符号、64 行 = 0.7%** |
| 过度抽象/冗余依赖 | `ruff check --statistics src` | 161 findings，主体是 UP006(65)/UP045(29) 类型注解现代化，不是抽象 |

64 行死代码清单（`path:line`，**本轮不删**，理由见裁决）：`src/gkern/compiler/ir.py:50 is_scalar`(2)、`:196 stores`(2)、`:202 clone`(28)；`src/gkern/gpgpu/device.py:132 iter_threads`(8)；`src/gkern/gpgpu/kernel.py:96 reset_mask`(2)、`:246 dtype_of`(2)；`src/gkern/gpgpu/memory.py:105 names`(2)；`src/gkern/gpgpu/warp.py:49 wasted_lane_slots`(2)、`:121 binary`(6)；`src/gkern/torch_ext/custom_ops.py:44 _known_int`(8)、`:102 _gelu_tanh`(2)。逐个 `grep -rn` 复核均为"仅 1 处提及=定义本身"，`.md`/`docs/` 里也无引用。

**裁决：不采纳"删一半"。** 实测可删上限是 2.7% 重复 + 0.7% 死代码 ≈ **0.5–3.4%（约 40–300 行）**，远不到 50%；再往下删只能删功能或删测试，按题面第 2 条通用约束即作废。想靠近"一半"只有一条路：删掉 15.4% 的 docstring——但这个仓库的定位是教学实验室（`README.md:1` 自述 "A CPU-runnable lab for GPU 技能"），docstring 是交付物本身，删了等于删功能。死代码按 `AGENTS.md` 第 34 条"只提不删"处理，进待办。

---

## 3. 第三问：边界条件与逻辑漏洞

枚举方法：按 **输入域 / 并发 / 失败注入 / 资源上限 / 时序 / 权限** 六类逐类扫；每类给"查了什么 + 结论"。真漏洞给最小复现。扫法 = 手写探针脚本 + 随机形状 fuzz + 静态分析（`ruff --select F`）。

### 3.1 输入域（已查：形状/ dtype / 参数取值）

| 探针 | 结果（改动前） |
|---|---|
| `ops.run_softmax(np.zeros((3,0)))` | **IndexError**（`codegen.py:317` `buf[safe]`，`np.clip(offs,0,-1)` 夹到 -1） |
| `ops.run_layernorm` 同上 | 同上 IndexError |
| `ops.run_vector_add(x, x, block=0)` | `ZeroDivisionError` |
| `ops.run_matmul(a, b, bk=0)` | `ZeroDivisionError` |
| `ops.run_softmax(x, block_n=0)` | 静默当成"自动"，不报错（`block_n or ...` 把 0 当 None） |
| `ops.run_layernorm(const_col, eps=0.0)` | 输出全 `nan` + `RuntimeWarning` |
| `run_vector_add` 传 float64 | 静默降成 float32，与 float64 参考 maxdiff 2.367e-07 |
| `run_matmul` K=0（(4,0)x(0,5)） | 返回 (4,5) 全零，**正确** |

**已修 1（采纳）**：零宽行（N=0）。修法：`src/gkern/ops/__init__.py` 的 `run_softmax`/`run_layernorm` 在 `n == 0` 时抛 `ValueError("N 必须 > 0，收到 shape=…")`——与仓库里既有的 `BLOCK_N < N` 拒绝风格一致。同时在 `src/gkern/compiler/codegen.py` 的 load 分支加空缓冲区短路（`buf.shape[0] == 0 → 直接返回 other`），因为手写 kernel 直接 load 空 buffer 仍会炸，而那里原有的注释正写着"这样既不会 IndexError"——注释与实现对不上。
RED→GREEN：`tests/test_edge_cases.py::test_softmax_rejects_zero_width_rows` / `::test_layernorm_rejects_zero_width_rows`，改动前 `IndexError`、改动后 `4 passed`（整个文件）。
**不修（进待办）**：`block=0`/`bk=0` 的 `ZeroDivisionError`（应改成显式 ValueError，但这要动 6 个 runner 的参数校验，属于另一轮的范围）；`block_n=0` 静默当 auto（同类）；`eps=0` 出 NaN（数学上正确，属文档责任）；float64 静默降精度（GPU 语义本就 fp32，但应在 docstring 写明）。

### 3.2 并发（已查：多 warp / 多 block 的写冲突与掩码链）

| 探针 | 结果 |
|---|---|
| 4 个 block 写同一地址 | 得到确定值 3.0，**无竞争检测**——模型把 GPU 上本应"未定义"的竞争定义成了最后一个 writer 赢 |
| 嵌套 branch 的 mask 恢复 | `src/gkern/gpgpu/warp.py:129` 每次 branch 后 `self.mask = base_mask`；`WarpContext.mask` 是 `warp.mask` 的 property 视图（历史 bug #1 已修），逐层嵌套后仍能复原——读代码 + `tests/test_gpgpu_model.py` 现有发散用例通过 |
| 批量执行与逐 block 的写序 | 两种策略下 store 都走同一个 `_scatter`；`tests/test_codegen_batch.py` 的 ragged/bias_gelu 用例逐元素相等 |
| `Warp.binary` | **零调用**（`grep -rn "\.binary" ` 0 命中），是死代码（见第 2 节） |

竞争不检测**不修**：这是 SIMT 教学模型的有意简化（真 GPU 上也是未定义行为），要修得给 `GlobalMemory.store` 加"本 kernel 内哪些地址被多个 block 写过"的追踪，成本远大于收益。进待办并在 README 写明"模型不检测数据竞争"。

### 3.3 失败注入（已查：缺参数 / 非法参数 / 超限）

| 探针 | 结果 |
|---|---|
| 缺少输入 buffer | `KeyError`/`ValueError`（`tests/test_compiler.py:143` 已有用例） |
| block 超过 `max_warps_per_sm*32` | `Device.validate` 返回问题列表 → `launch` 抛 `ValueError`（`kernel.py:188`） |
| 未知 op | `NotImplementedError`（`codegen.py` `_eval` 末尾） |
| 未知 strategy | `ValueError("未知的执行策略：…")`（本次新增，`codegen.py`） |
| `_can_batch` 误判（smem / 单 block） | 单测 `test_smem_program_falls_back`、`test_single_block_program_falls_back` 断言**必须回退**，防止"静默走错路径" |
| 越界 load（负下标 / 超尾） | `valid = mask & (offs>=0) & (offs<size)` + clip + where，语义为"越界读不产生数据依赖"；空缓冲区那个洞已补（见 3.1） |

### 3.4 资源上限（已查：批量执行的内存峰值、批大小）

| 探针 | 结果 |
|---|---|
| `/usr/bin/time -v` 跑 512³ matmul(tile=32/64) | `Maximum resident set size (kbytes): 74220`（74 MB），批量执行没有把内存打爆 |
| 批切分预算 | `_GRID_BATCH_BYTES = 64 MiB` / 每 block 中间值字节数，向下取整、最少 1 → matmul tile=16 切成 2 批、tile=64 切 1 批 |
| grid 乘积为 0（M=0） | `_can_batch` 判 <2 → 回退逐 block，循环 0 次；`tests/test_ops.py:271` 等空输入用例通过 |

### 3.5 时序（已查：墙钟测量的可复现性）

同一命令连跑 3 次：vector_add 262144 = 7.738 / 8.398 / 12.303 ms。**±60% 波动**来自机器负载（load 12.8–16.9），不是代码。→ 本报告一律以"同进程交替 A/B 取最小值"为主口径，跨进程整跑只作旁证。

### 3.6 权限（已查：文件系统/网络/子进程）

`grep -rn "subprocess\|os.system\|requests\|urllib\|open(" src/` → 只有 `open` 读自身数据，无网络、无子进程、无写系统路径。本轮未跑 GPU、未杀任何进程、未改 `.git` 之外的东西。**无需权限面结论**。

### 3.7 静态分析抓到的真 bug（已查，未修）

`ruff check --select F821,F841,F401 src tests eval benchmarks scripts`：
- **F821 ×2**：`benchmarks/triton/bench_softmax_triton.py:101` 与 `:103` 引用了未定义的 `x`（`triton.testing.do_bench(lambda: triton_softmax_rows(x))`）。这个脚本一跑到该分支就 `NameError`。**不能实测**（需要 triton + 空闲 GPU，本轮 GPU 被占用）→ 只有静态证据，进待办。
- F841 ×2（`tests/test_schedule.py:116` `wide`、`tests/test_torch_ext.py:284` `mode` 赋值未用）、F401 ×1（`src/gkern/ops/__init__.py:15` 的 `tl` 别名）：无害，进待办。

**裁决**：采纳 3.1 的零宽行修复 + 空缓冲区防御（有 RED→GREEN 与全套测试绿）。其余真实发现按"改一处、验一处"的纪律进待办，不在本轮扩大改动面。

---

## 4. 第四问：假设无限时间，重审技术方案

### 4.1 现状的最贵决定

**最贵的决定：把"每条 IR 指令 = 一次 numpy 调用"当作执行器的基本单位，并且以"一个 grid 单元 = 一个 Python block"为循环体。**

代价可以量化：一次 256³ matmul 编译出 423 条 IR 指令，逐 block 执行要 10.8 万次 numpy 调用（第 1.2 节 profile）；批量执行后仍是 423 次**作用于 9.3M 元素的整型运算**，而真算法只有 33.5 MFLOP。也就是说这个执行器的指令开销与它要模拟的算术量处在同一数量级——**它天然比任何真实后端慢 1–2 个数量级，且这个比例不随 tile 调优改善**（第 1.5 节：tile=16 与 tile=64 的加速比分别是 8.8× 和 2.7×，说明越接近 numpy 已有的高效路径，批量执行的收益越小）。

### 4.2 如果今天重做

1. **执行器分层，把"语义参考"和"快路径"彻底分开**：`execute(..., strategy="block")` 只做**参考实现/对拍 oracle**（它现在的价值就是这个，第 1.3 节的对拍闸正好用它）；对外性能路径改成"IR → 融合后的 numpy 表达式树"（每个 Tile 编译成一个 `np.einsum`/广播表达式，整个 kernel 一次求值），或直接调 torch 后端。
2. **IR 里显式带亲和地址信息**：`load(offsets)` 现在只知道一串 int64 下标，执行器无法判断"这是连续段"还是"真的 gather"。若 `Tile` 上带 `offset_kind: "contiguous" | "strided" | "gather"`，连续情形可以直接切片（`buf[a:b].reshape(...)`）而不是 2 MB 级花样下标——profile 显示 `load` 占 25–58%，这一条就能吃掉其中大半。
3. **掩码下沉成"静态已知未掩码"**：matmul 的 `lt`/`and`/`where` 在每个 tile 上是重复计算；若 pass 能证明"tile 整除、无尾块"，直接去掉掩码链（`_eval` 里 4 个 op 就消失）。
4. **不做的事**：不建议把执行器改成 JIT（numba/Cython）。理由是收益/成本比最差：JIT 只省 Python 解释开销（这正是本次批量执行已经拿掉的），留下来的整型运算量不减少。

### 4.3 最贵决定的迁移成本与回滚点

| 项 | 内容 |
|---|---|
| 迁移成本 | `execute(program, buffers)` 是**唯一**的对外契约（`codegen.run` 只转发它），调用方只有 `ops/*.py` 与 `scripts/verify_numbers.py`。新后端可以并行实现为 `strategy="vectorized"`，**不改任何调用方**。工作量估计：2.2 节的重复率只有 2.7%，说明代码本身没烂到要重写，改动集中在 1 个文件 + 1 个新模块。 |
| 回滚点 | `execute(..., strategy="auto")` 的 `auto` 分支这一行：把默认值改回 `"block"` 即整体回滚，语义不变（本次已用同一机制保证 block 路径逐字未改）。 |
| 与第 1/2 条的交叉 | 4.2 的 1/2/3 三条**不会让第 1 节的结论失效**：本次的批量执行是"同一模型内的 7.2×"，新方案是"换模型后的另一档收益"，两者正交；但会**让第 1 节"剩余 16× 差距"这句话过期**，届时需重测。第 2 节的"可删只有 3.4%"结论不受影响。 |

**裁决**：采纳方向 4.2-2（`offset_kind` 元数据，成本最低、直击 25–58% 的 load 开销）进待办作为下一步；4.2-1（执行器分层）采纳为**架构结论**但不在本轮实施（改动面超出"低风险可验证"）；4.2-4（JIT）**不采纳**，理由是收益被本次批量执行吃掉、整型运算量不减。注意区分：4.2-1 是"真该改"（决定天花板），4.2-3 只是"更优雅"（省几条 IR，不动数量级）。

---

## 5. 第五问：以顶级工程师的标准打磨一遍

只列**有判据**的差距。格式：现状证据 → 改法 → 验证方式。

| # | 项 | 现状证据 | 改法 | 验证 | 裁决 |
|---|---|---|---|---|---|
| 5.1 | 可测试性 | 本次新增 2 个测试文件 17 条用例后 `pytest` 从 163 → **180 passed in 22.04s**（`PYTHONPATH=src python3 -m pytest`） | 已做：批量执行的对拍闸 + 边界回归闸 | 已做（RED→GREEN 截图见 3.1） | 采纳（已完成） |
| 5.2 | 错误处理 | `block=0`/`bk=0` → `ZeroDivisionError`；`block_n=0` 静默当 auto（3.1 表） | 在 6 个 runner 入口统一 `_positive_int(name, value)` 校验 | 每条给一个 `pytest.raises(ValueError)` 用例 | 不采纳本轮（改动面 6 处，进待办） |
| 5.3 | 命名与边界 | `DivergenceReport.efficiency` 用 `instructions*32` 而 `WarpTrace.efficiency` 用 `warp_size` —— **同名两个口径**，warp_size=8 时报告效率算成 0.25（应为 1.0） | 报告累计 `issued_lane_slots`，分母来自各 warp 自己 | `tests/test_edge_cases.py::test_divergence_report_efficiency_uses_the_actual_warp_size` + `::test_divergence_report_efficiency_matches_warp_trace_for_mixed_warps` | **采纳（已修，RED→GREEN）** |
| 5.4 | 依赖与配置 | `pyproject.toml` 依赖齐全（numpy/torch/scipy，scipy 只被 `compiler/codegen.py:58` 的 erf 懒加载用）；无 lint 配置段 | 加 `[tool.ruff]` 只开 F 规则（其余 161 条 UP/I 属风格迁移） | `ruff check --select F` 应为 0（现状 5 条，见 3.7） | 不采纳本轮（进待办） |
| 5.5 | 文档与复现 | 文档漂移**当场被抓**：新增用例后 `verify_numbers.py` 报 `FAIL doc_test_count[README.md]: got=141 want=153`，`FAIL doc_test_count[docs/jd-mapping.md]` | 把 README 三处 + `docs/jd-mapping.md` 的 141→153、163→180 更新 | `PYTHONPATH=src python3 scripts/verify_numbers.py` → `全部数字复算通过。`；`--selftest` → `FAIL selftest_injected_wrong_value: got=24576 want=24577` + `selftest ok：注入错误期望值后闸确实红了。` | **采纳（已修）**；这条同时证明该仓库的数字门是**能红的**，不是装饰 |
| 5.6 | CI | `.github/workflows/ci.yml` 已覆盖：双 Python 版本矩阵、CPU torch、C++ 扩展 verify、pytest、quickstart、`verify_numbers.py` + `--selftest`、benchmarks + 产物断言 | 缺一步 `python3 eval/run_cases.py`（`grep -c run_cases .github/workflows/*.yml` = 0），而它在本机是 20/20 的验收口径 | 本地先跑通该命令，再进 CI；CI 生效需要 push（本轮禁止） | 不采纳本轮（进待办） |
| 5.7 | 死代码 | 64 行 / 11 个符号零引用（第 2.3 节清单） | 按 AGENTS 第 34 条"只提不删"，删除权留给仓库主人 | — | 只提 |

---

## 6. 待办 / 未做

**没做完的**

1. **GPU 侧数字全部未测量**：GPU 被另一会话占用（4.6 GiB / 54%），按约束未跑 `benchmarks/device_peak.py`、`gpu_bench.py` 与任何 CUDA 基准。第 1 节的 native numpy 地板是 CPU 口径；真卡上的 roofline 结论未在本轮复核。缺：一张空闲 GPU + ≥15 分钟独占比。
2. **100× 未达成**：实测 7.2×（受控）/13.4×（跨进程）。卡在"IR 逐行解释"这个执行模型本身的地址/掩码运算上（1.5 节）；要突破得做 4.2-1/4.2-2，本轮未做。
3. **"删一半"未达成**：实测可删上限 0.5–3.4%（重复 2.7% + 死代码 0.7%），按纪律不敢用删测试/删 docstring 凑数。
4. `benchmarks/triton/bench_softmax_triton.py:101,103` 的 `F821 未定义 x` **只做了静态判定**，未实跑复现（缺 triton + 空闲 GPU）。
5. Q5 的 5.2（6 处参数校验）、5.4（ruff 配置）、5.6（CI 加 eval 步骤）只做了判定，未落代码。

**待办清单（按性价比排序，都不在本轮改动面内）**

1. 给 `load` 的 `Tile` 加 `offset_kind`（continuous/strided/gather），连续情形走切片而非花样下标 —— 直击 25–58% 的 load 开销。
2. 6 个 runner 的统一参数校验（`block`/`bn`/`bk` > 0，`block_n=0` 不再静默），配套 `pytest.raises`。
3. 修 `benchmarks/triton/bench_softmax_triton.py` 的 `x` 未定义；清 2 处未用局部变量与 1 处未用导入。
4. 删 11 个符号 64 行死代码（清单见 2.3；AGENTS 第 34 条：需仓库主人点头）。
5. `pyproject.toml` 加 `[tool.ruff]`（先只开 F），CI 加 `python3 eval/run_cases.py`。
6. README 写明"模型不检测数据竞争"（3.2 节）。
7. 若要 100×：按 4.2-1 做执行器分层，把 block 路径降级为 oracle、新增融合表达式后端；回滚点是 `execute` 的 `strategy` 默认值。

**本轮实际改动（可追溯）**：`src/gkern/compiler/codegen.py`（整批执行器 + 空缓冲区防御）、`src/gkern/gpgpu/warp.py`（报告效率分母）、`src/gkern/ops/__init__.py`（零宽行拒绝）、`tests/test_codegen_batch.py`（新增）、`tests/test_edge_cases.py`（新增）、`README.md` + `docs/jd-mapping.md`（文档数字跟随）、`benchmarks/results/bench.{json,md}`（基准重跑产物）。**未 push。**

---

## 7. 追加复核：0b2a070 仿射快速路径（2026-12-04，按 AGENTS 第二十三条对话维度）

上一节待办第 1 项（给 `load` 加 offset_kind / 连续情形走切片）已落地，故对这**一次改动**
重跑五问。环境同上：本机 GPU 仍被另一会话占用（未跑真卡基准），所有数字是 CPU 口径。

**Q1 性能 ×100**：不采纳，理由与上次同源但位置变了。上次卡在「IR 逐行解释」的地址算术，
这次把访存从「花纹下标三趟」换成「零拷贝视图」，实测 `vector_add n=262144` **5.20×**、
`n=65536` 2.06×、`softmax_rows 64×1024` 1.57×，九行合计 1.11×；但 `vector_add` 在真卡上
本来就跑到 **98.6% 实测 HBM 带宽**，访存这条路的天花板就在 1.0× 附近——剩下的 100× 只能
来自 4.2-1 的执行器分层（把 block 路径降级为 oracle），本轮不动。

**Q2 删一半代码**：不采纳，但这次删了 1.4 KB：合并 `_is_dense_block`/`_affine_span` 的同
一个循环、删掉被放行表取代的死函数 `_affine_candidate`、去掉 8 处多余的引号标注
（`from __future__ import annotations` 已在）。全仓可删上限仍是 0.5–3.4%，不动。

**Q3 边界与漏洞**（新增测试 `tests/test_affine_fastpath.py`，14 例）：越界整段退回 gather、
跨步分块不放行、批内基址不首尾相接不放行、mask 未全真时 store 退回、空缓冲区跳过、同一个
offsets 被 load 与 store 共用时「一处不合格整块不放行」、clone 后侧表随新 id 重建。
**新发现一个待办**：`_scalar_of` 用 `program.instrs[tid]` 取节点，等于假设「tile id == 列表
下标」；当前 emit 保证这一点，但不是强约束，将来若出现 id 压缩/移动会静默取错节点。
**反证**：把连续判据拆掉后「跨步不放行」那条断言确实变红（手跑，9 个 tile 被误放行）。

**Q4 无限时间重审方案**：更彻底的做法是让 IR 直接携带 stepper/block-pointer（Triton 的
`make_block_ptr`），地址连续性是**构造时**的保证而不是事后推断；本轮选事后推断，唯一理由是
它不需要改任何 kernel 源码（17 处 `tl.load` 一行未动）。若将来 kernel 数量翻倍，重心应移到
「IR 自带地址描述」，那时推断层可以整块删掉。

**Q5 顶级工程师打磨**：判据提到循环外（`_fast_tiles`，逐 block 路径也在 `execute` 里建一次）、
docstring 里的数字全部对齐最终实测、注释写清「跨进程对比会被先跑的那个沾光」这一测量陷阱、
新增文件 ruff 自检清零（既有文件的 `Dict[...]` 风格不动，避免顺手改邻近）。

**本轮新增待办**

1. `_scalar_of` 的 id→下标假设要落一条断言或改成显式查找（低风险，已记）。
2. 真卡复测：`device_peak.py` + `gpu_bench.py` 重跑一张干净的算子表（等另一会话退出）。
3. 若要把 1.11× 的合计再抬一档，下一个目标不是访存而是 `add`/`const` 的逐行解释开销
   （本轮 profile：`add` 24.5%、`const` 7.5%，加起来比 `load` 还接近天花板）。

**本轮实际改动**：`src/gkern/compiler/ir.py`（`Affine` + 侧表 + clone 走 emit）、
`src/gkern/compiler/codegen.py`（`_affine_span`/`_fast_tiles`/`_affine_view`/`_affine_load`/
`_affine_store` + 放行表接线）、`tests/test_affine_fastpath.py`（新增 14 例）、
`README.md` + `docs/jd-mapping.md`（测试函数数 153→160、用例数 180→194）。**未 push。**

---

## 8. 第三轮复核（2026-12-04 傍晚）：mask 证明 + 真死代码消除

上一轮的五问把「下一个瓶颈」指成 `add` 24.5% / `const` 7.5% 的逐行解释开销，本轮把
`add` 与 mask 的 `lt` 一起消掉（profile 里两者合计 75%）。环境：另一会话负载仍在
（load average 约 20），所有数字是 CPU 口径、同进程交错量法。

**Q1 性能 ×100**：不采纳，但本轮又拿了一档。三臂同进程交错 A/B（原实现 / 仅视图 /
视图+死代码消除）：`vector_add n=65536` 2.508→0.523 ms（**4.80×**）、`n=262144`
16.539→4.167 ms（**3.97×**）、`softmax 64×1024` 1.600→0.701 ms（**2.28×**）、
`scale_gelu n=65536` 3.682→1.198 ms（**3.07×**），合计 41.400→27.938 ms（1.48×）；
`matmul` 中性（它的 `_fast_tiles` 为空，三臂同路，10–20% 差是噪声）。
100× 仍然要执行器分层，本轮不动。

**Q2 删一半代码**：不采纳，但确实又少了：抽 `_affine_run` 把视图与 mask 证明共用的
「首址/步长/跨距」算术收成一处，`_fast_hits` 取代三处重复的「在表里 + 够大」判断，
`_is_dense_block` 变成 `_affine_span(...) is not None` 的薄包装。净增代码仍大于删除，
因为新增的是三道保险，不是重复逻辑。

**Q3 边界与漏洞**（这一轮的核心教训，已落成 4 条测试）：**第一版死代码消除是空转的**。
`_dead_tiles` 把每条指令的 `args` 都当根，等于宣告「什么都可达」；就算修掉这一点也还不够
——`vector_add` 的 mask 是 `offs < n`，mask 需要 offsets，offsets 于是又被拉活。
真正的因果是「先证明 mask 恒真，offsets 才死」。另外两条边界是实测撞出来的：
mask 证明**不能**在视图门槛过不去时也做（小块上多花 18 µs，占 `execute` 的 6%，直接让
4096 那档慢 9%，故加 `_views_in_use` 早退）；证明为恒真的 mask 不能塞 `True` 哨兵
（`_align` 读 `.ndim` 会 `AttributeError`），要预置成全真数组。运行时失手（静态判据说连续、
实际首址越界）时靠 `_fill_missing` 按依赖逆序补算，有专门用例钉住。

**Q4 无限时间重审方案**：同上一轮的结论，但证据更硬了——这一轮两次「先写后量」都发现
优化方向对、落点错（根集合做错、门槛位置做错），说明**事后推断地址描述本身在制造边角**。
若重来，应让 IR 在构造 kernel 时就产出 block-pointer 并自带「连续/跨步/收集」标签
（即上一轮提的 `offset_kind`），而不是在执行器里对仿射做可达性分析。

**Q5 顶级工程师打磨**：放行表与死集合都提到每 chunk 一次；两个 pass 都有早退；docstring
写清「为什么第一版恒空」而不只写「做了什么」；数字对齐最终三臂结果；新文件 ruff 自检
仍只有既有的那一条 F401（`ops/__init__.py:15`，本轮未碰）。

**本轮新增待办**

1. `_scalar_of` 的 id→下标假设仍未落断言（上一轮记的，本轮没动）。
2. 真卡复测仍欠：`device_peak.py` + `gpu_bench.py` 要一张机器安静时的算子表。
3. 下一个 CPU 侧瓶颈已经是 `store` 与 `load` 本身（profile 里 `add` 62.4%→0），
   继续提速要么改数据布局（把 float32 分批到 NL 通道一次算），要么上执行器分层。

**本轮实际改动**：`src/gkern/compiler/codegen.py`（`Affine` 视图 + `_affine_run`/
`_proven_masks`/`_proven_values`/`_dead_tiles`/`_fill_missing`/`_views_in_use` 与两处执行器
接线）、`tests/test_affine_fastpath.py`（+4 例，共 18 例）、`README.md`（新增「访存快路径」
一节，含三臂表与三道保险的边界）。**未 push。**

---

## 9. 第四轮复核（2026-12-04 晚）：把「跑了几趟」当成瓶颈量出来

上两轮把 CPU 侧的地址算术消掉了，这一轮回到真卡，做「全做」里剩下的两件：bf16 softmax
那一格、以及融合 MLP 的 roofline 缺口。环境：卡空闲（15 MiB / 6144 MiB，util 8%），
CPU 侧 load average 11–20（另一会话），GPU 计时用 CUDA events + 预热。

**Q1 性能 ×100**：不采纳，但换来了两个**可解释**的百分比。①`softmax bf16 4096×1024`
0.0582 ms 读 288.2 GB/s = 分母的 91.6%，同形状 fp32 是 307.7 GB/s（97.8%）——bf16 省的是
字节（时间减半 1.87×），带宽效率反而低 6 个点；②融合 MLP：Triton 把 bias+gelu 搬进
`tl.dot` 循环尾部，`1024×512×1024` fp32 从 0.2193 ms 降到 0.1861 ms（**1.18×**），
预测「省掉一趟 C 的读写 = 26.7 µs」、实测省 33 µs，**预测与实测对得上**才是这条改动的证据；
`2048³ fp16` 到 **92.6%** 峰值。

**Q2 删一半代码**：不采纳。这一轮反而是加代码（`benchmarks/triton_fused_mlp.py` 约 230 行），
但它是**独立可跑的对照实验**，不是执行器的一部分——按第 34 条的思路，新增测量工具不算成本，
把测量塞进主路径才算。

**Q3 边界与漏洞**（四条，全部来自实际撞墙）：①`tl.math.tanh` 在 Triton 3.8 里没了（只剩
`erf`），要显式 `from triton.language.extra import libdevice`；②kernel 里读全局常量必须
`tl.constexpr(...)`，否则 `NameError: Cannot access global variable GELU_C`；③`record()`
的主体里有个叫 `rows` 的结果列表，我在新增的分支里写了 `rows, cols = 4096, 1024`，直接
`AttributeError: 'int' object has no attribute 'append'`——**同名遮蔽在批处理脚本里比在库里
更常见**；④`softmax 64×列` 那一组全贴在 8–15 µs 启动地板上，bf16 与 fp32 的差只是地板噪声，
所以另加 `4096×1024` 一组让工作集真的读 HBM（33.5 MB，按峰值该 0.107 ms）。

**Q4 无限时间重审方案**：真正的做法是**不做两段式**——把 epilogue 融进 GEMM 是唯一不需要
额外带宽的方案，这一轮已经做了；再往前是「按 5% 显存预警把算子分批」，也就是执行器分层的
另一半。fp32 大形状上 Triton 输 9%（`ieee` 的 `tl.dot` 用不上张量核）说明：**融合的收益有
上限，GEMM 本身的调优差距会把它吃回去**——要赢这一行得换 autotune（`triton.autotune` 扫
分块）而不是继续手调常数。

**Q5 顶级工程师打磨**：`triton_fused_mlp.py` 与 `gpu_bench.py` 共用同一套分母规矩（设备名 +
24 h 保鲜）、同一套计时口径（CUDA events + 预热）、同一张「占峰值百分比」表；
`bytes_softmax` 加了 `itemsize` 参数并写清「别拿 fp32 的字节数除 bf16 的耗时」；
README 的两处读数都带形状，不写「提升了 X%」这种没有形状的话。

**本轮新增待办**

1. `triton.autotune` 扫分块，看 fp32 2048³ 那 9% 的差距能不能追平（本轮手写死 64×64×32）。
2. `_scalar_of` 的 id→下标假设仍未落断言（第三轮就记了）。
3. 算子表与 `triton_fused_mlp.json` 同属「卡必须空」的产物，重跑前先看 `resource-guard`。

**本轮实际改动**：`benchmarks/gpu_bench.py`（`bytes_softmax(itemsize)` + bf16 行 + 大行归约组）、
`benchmarks/triton_fused_mlp.py`（新增）、`benchmarks/results/{device_peak.json,gpu_*.{json,md},
triton_fused_mlp.json}`（重跑）、`README.md`（算子表换成本次运行 + 融合 MLP 一节 + bf16 那格的补注）。
**未推送。**

---

## 第 10 节：autotune 追不平那 9%（2026-12-04 19:35，对话维度复核 8236f1a）

上一轮把「fp32 2048³ 输 9%」归因为「手写死 64×64×32」，并留了待办「换 autotune」。
这一轮把它做完了，**结论是待办里的假设只对了一半**。

**Q1 性能×100**：扫了 8 个形状 × 8 个配置（`$TMPDIR/sweep_all.py`，同进程 min-of-3）。
`2048³ fp32` 的最优配置确实是 128×128×32/w8（2.7647 ms），写死的 64×64×32 是 2.9403 ms
——换配置**只追回 6%，不是 9% 里的大头**；同场 torch 2.9206 ms，所以追平后是 **1.06×**。
真结论：IEEE fp32 的 `tl.dot` 没有张量核可用，cuBLAS 的 SIMT GEMM 就是这个卡上的天花板，
**融合 epilogue 的收益（省一趟 C 的读写）在 fp32 大形状上只有 5–10%，再多也没有**。

**Q2 删一半**：这一轮**没删代码，反而多了**——`pick_config()`（三档阈值）+ 一个测试文件
（42 行）。理由可复算：不加这张表，`2048³ fp16` 上 autotune 会选 128×128/w8（同进程
0.9062 ms）而 64×128/w4 是 0.8143 ms，**差 11%**；`512³ fp16` 上 128×64 比 32×64 慢 44%。
用 40 行常量换 11–44% 的稳定收益，比「删掉它去追 −50%」划算。

**Q3 边界与漏洞**：①`triton.autotune` 的 `do_bench` 在这台共享卡上**会被别人的负载带偏**
——同一配置在两次运行里 0.8143 / 0.93 ms；②计时顺序也有偏置：先量 Triton 再量 torch，
比值能从 0.80× 翻到 1.01×，所以改成**交替 3 轮取最小**；③`64×32×48` fp32 是唯一输的一格
（0.70×），因为启动地板 11.5 µs 已经超过「省掉的那趟 epilogue」（0.1 µs）——**融合只在
工作集大到一趟读写不可忽略时才成立**，这条边界以前只是嘴上说，现在有数。

**Q4 无限时间重审**：更彻底的做法是**不写分块表**，而是让 `pick_config` 每次运行前用
`do_bench(warmup=200ms, rep=500ms)` 自己量 8 个配置——代价是每形状多 5 s，收益是换卡/
换形状自动跟上。本轮没做，因为本机负载让「量一次」比「读常量」更不可信；**如果哪天搬
到独占的卡，这个顺序应该反过来**（先实测再选，而不是先选再实测）。

**Q5 顶级工程师打磨**：这张表现在有测试钉住边界（`tests/test_triton_fused_mlp.py`，
三档 + 4e6 边界各一例），选中的配置写进每行 JSON 的 `config` 字段——**表里任何一行都能
复现**，而不是「当时用了什么，忘了」。

**本轮新增待办**

1. `pick_config` 的阈值只在 RTX 3060 Laptop 上扫过一次；换卡或换形状量级时先 `--tune`。
2. `_scalar_of` 的 id→下标假设仍未落断言（第四轮记了）。
3. 若搬到独占卡，把「实测选配置」放回默认路径（见 Q4）。

**本轮实际改动**：`benchmarks/triton_fused_mlp.py`（`pick_config` + `--autotune` + 交替计时）、
`tests/test_triton_fused_mlp.py`（新增，5 条用例）、`benchmarks/results/triton_fused_mlp.json`
（重跑 8 行）、`README.md`（融合 MLP 表 + 分块策略 + 口径）、`docs/jd-mapping.md`（计数）。
提交 `8236f1a`；**未推送**。

---

## 第 11 节：TF32 值 1.45×，但换不到「赢 cuBLAS」（2026-12-04 19:52，复核 0b30982）

上一节结论是「fp32 大形状追不平，因为 IEEE 的 `tl.dot` 用不上张量核」。这一轮把它换成可测的
问题：**开 TF32 到底值多少、代价多少**。新加 `--precision-scan`，三档
（`ieee` / `tf32` / `tf32x3`）× 三个形状，同时报耗时与相对 fp64 的误差。

**Q1 性能×100**：TF32 相对 IEEE **1.44–1.49×**（512³ 0.0504→0.0347、1024×512 0.1847→0.1286、
2048³ 3.5538→2.3822）。这个倍数与形状无关，说明它是「张量核 vs SIMT」的比值，**不是调参余量**
——想再快只能换算法（分块≈不变、epilogue 已融合），不是换常数。

**Q2 删一半**：这一栏**没有删代码净收益**，但它把「该不该继续在 fp32 上调 Triton」这个问题
一次问完了——答案是「不值得」：即使开了 TF32，`2048³` 上 cuBLAS 的 TF32（2.2432 ms）仍比
Triton TF32（2.3822 ms）**快 6%**。也就是说我们的优势只剩「少跑一趟 epilogue」，而 GEMM 本体
永远差一点。**结论是可删的范围**：不再为 fp32 大形状调 Triton 分块。

**Q3 边界与漏洞**：①`tf32x3` 误差回到 4e-6，但**比 IEEE 还慢 3 倍**（9.47 vs 3.55 ms）——
「精度和速度都要」在这张卡上不成立，列出来当反例；②`torch fp32 (TF32)` 在
`1024×512×1024` 上反而**比 IEEE 慢**（0.2558 vs 0.1906），说明 cuBLAS 在这个形状上没走
张量核——**「开了开关」≠「走了那条路」**，这类判断必须实测；③`占 IEEE 峰值` 这一列对 TF32
行没有意义（分母是 IEEE 的持续峰值，TF32 行会显示 156–181%），所以列名改成
`frac_of_ieee_peak` 并在 README 写明只对 IEEE 行有效。

**Q4 无限时间重审**：更彻底的做法是把「精度」做成显式参数一路传下去（`run_case(..., precision=)`
而不是只在扫描里出现），这样表里每一行都自带精度标签，不会出现「同一张表混着两种精度还不
自知」。本轮做了 `--precision-scan` 的隔离表，是因为主表是 fp16/fp32 混排、加一列精度会让
「谁跟谁比」更难读——**这是取舍，不是最优**。

**Q5 顶级工程师打磨**：扫描函数与主路径共用 `pick_config`/`time_cuda`/分母校验；
每行 JSON 带 `variant`，能复现；README 的表只留三列读数（倍数/误差/对照），细节在 JSON。

**本轮新增待办**

1. ~~给 `--tune` 加 TF32 档~~（本轮完成，见上）。
2. `_scalar_of` 的 id→下标假设仍未落断言（第五轮记了）。
3. fp32 大形状的分块调优到此为止；要再快只能换 TF32 或换 GEMM 实现（见 Q2）。

**本轮实际改动**：`benchmarks/triton_fused_mlp.py`（`precision_scan()` + `--precision-scan`）、
`benchmarks/results/triton_precision_scan.json`（新增）、`README.md`（精度一节 + 复现命令）。
提交 `0b30982`；**未推送**。

## 第 12 节：哨兵化与「id==下标」断言（2026-12-04 20:2x，复核 548de79）

> 触发：用户「全做」。上一轮结尾列了三件，本节收掉前两件（第三件是 99 个项目的五问欠账，
> 另派批次在跑）。

**Q1 性能还能不能翻一百倍**

不能，而且这一轮连「再快 20%」都拿不到。刚才那次画像（`$TMPDIR/prof3.py`，monkeypatch 包住
`_fast_tiles`/`_proven_masks`/`_dead_tiles`/`_proven_values`/`_eval`/`_scatter`/`_affine_load`/
`_affine_store`/`run`）在 `vector_add` n=262144、BLOCK=1024、单次 3.77 ms 里给出：

| 阶段 | 耗时 | 占比 |
|---|---|---|
| `run()` 合计 | 3.031 ms | 80.5% |
| `_eval`（5 次） | 1.255 ms | 33.3% |
| `_scatter`（1 次） | 1.025 ms | 27.2% |
| └ `_affine_store` | 1.009 ms | 26.8% |
| `_proven_values` | 0.238 ms | 6.3% |
| `_proven_masks` | 0.228 ms | 6.0% |
| `_affine_load`（2 次） | 0.209 ms | 5.6% |
| `_dead_tiles` / `_fast_tiles` | 0.036 / 0.017 ms | 0.9% / 0.4% |
| `run()` 之外（`ascontiguousarray`×2、`empty_like`、编译缓存） | 0.734 ms | 19.5% |

能砍的只有 `_proven_values` 那 6.3%——它当时给每个「已证明恒真」的 mask 造一个
`(nb,)+shape` 的 bool 数组，262144 个元素。改成共享的 **0 维 True 哨兵**之后：

| 用例 | 旧（整块 ones） | 新（0 维哨兵） | 倍数 |
|---|---|---|---|
| vadd 65536 | 1.889 ms | 1.813 ms | 1.042× |
| vadd 262144 | 5.602 ms | 5.295 ms | 1.058× |
| softmax 64×1024 | 1.910 ms | 1.903 ms | 1.003× |
| gelu 65536 | 5.314 ms | 5.251 ms | 1.012× |

（同进程交替 15 轮、`time.process_time()`、每模式取最小 20% 均值；脚本 `$TMPDIR/ab_sentinel.py`。）

**剩下的 33% 是 `_eval` 的逐条 numpy 调用本身**——`add` 一条就是一次 262144 元素的
`np.add`，但外面还套着 5 次 `_eval` 分发、`values` 字典存取、`_ensure` 规整。这是
**执行器分层**的问题（把「一条 IR = 一次 numpy 调用」改成「一个表达式 = 一次 numpy 调用」），
不是本轮能顺手解决的东西。100 倍不在这一层：现在 `vector_add 4.19M` 已经跑到
**310.8 GB/s = 实测峰值 98.7%**，内存带宽就是天花板。

**Q2 砍一半代码还能不能保留功能**

这一轮真删的只有「造整块 ones 数组」那几行（`_proven_values` 从 5 行变 1 行），加上把
`_scalar_of` 里隐式的 `program.instrs[tid]` 换成 `tile_at(...)`——**代码净增**（`tile_at`
带断言与线性兜底，22 行 + 61 行测试）。不硬凑。

**Q3 边界与漏洞**

- 0 维哨兵的边界一共踩到两次，都当场修了：①「无 mask」也被当成「已证明」→
  `IndexError: index 4096 is out of bounds for axis 0 with size 4096`（`test_out_of_bounds_falls_back_to_masked_gather`
  抓到，改回「无 mask 仍夹取 + where」）；②0 维 mask 先过 `_align` → `IndexError: tuple index
  out of range`（`codegen.py:199`），把 `ndim == 0` 分支提到前面即修好。
- `id == 下标` 这个假设以前**破了不会报错**，只会静默摸到另一条指令上——`tile_at` 现在先断言、
  破了退化线性查找、找不到抛 `KeyError`。测试里把整表 id 全 +1000 来验证兜底路径。
- 仍未覆盖：`StoreInstr`/`SmemStoreInstr` 没有 `id` 字段，`tile_at` 用 `getattr(node, "id", None)`
  兜住；若将来给它们加 id，`tile_at` 的语义要重新想（它现在只该被用来取值指令）。

**Q4 无限时间重审**

更彻底的做法是不在「已证明」上打哨兵，而是**在编译期把 mask 从 IR 里删掉**（真值已证明，
消费者直接不传 mask），这样运行时连「这是不是一个哨兵」都不用判。本轮没做是因为 pass 层
没有「删参数」的机制，加它要动 `passes.py` 的签名与 `_copy_tile` 的重编号——超出「顺手」。

**Q5 顶级工程师打磨**

`_PROVEN_TRUE` 是模块级常量而非每次 `np.ones(())`；`_scatter` 里 0 维 False 也没有漏
（映射成 0 维 False，走原 gather 分支）；两个新分支都配了能红的测试。

**本轮新增待办**

1. 执行器分层：把同一条链上的逐条 `_eval` 合成一个 numpy 表达式（`add`/`mul`/比较/`where`
   不做归约的那部分）；预期收益要看「链长 × 元素数」，先量再改。
2. `run()` 之外那 19.5% 的固定开销（两份 `ascontiguousarray` + `empty_like`）——输入本来就
   连续时这两次复制是可以省的，但要先证明调用方不会拿非连续数组进来。
3. ~~`_scalar_of` 的 id→下标假设~~（本轮完成，见 Q3）。

**本轮实际改动**：`src/gkern/compiler/codegen.py`（哨兵 + 三处消费分支）、
`src/gkern/compiler/ir.py`（`tile_at` + `_scalar_of` 改走它）、`tests/test_ir_ids.py`（新增 4 例）、
`README.md` 与 `docs/jd-mapping.md`（172 函数 / 207 用例）。提交 `548de79`；**未推送**。

## 第 13 节：两处「固定成本」——追踪缓存与 mask 证明解绑（2026-12-04 20:5x，复核 841b1c0）

> 第 12 节收掉哨兵化之后，画像里剩下的 19.5%「run 之外」查下去是**每次重新追踪**；
> 顺带发现 mask 证明错借了视图的字节门槛。两处都不是算法改动，是把固定成本拿掉。

**Q1 性能还能不能翻一百倍**

这一节拿到的是 **1.07–1.47×**，而且证据很干净：

| 改动 | 配对 A/B（中位比值） | 说明 |
|---|---|---|
| `compile_kernel` 追踪缓存 | vadd 4096 **1.38×**、65536 **1.15×**、262144 1.04×、softmax 64×1024 1.14× | 单次追踪 **189 µs**；vector_add 65536 整条才 1.3 ms |
| `_proven_masks` 解绑字节门槛 | vadd 4096 1.07×、8192 1.07×、65536 **1.47×**、gelu 65536 1.10×、softmax 0.99–1.00× | 25 轮配对中位，四分位见脚本输出 |

关键的一件事：**旧判据把「能不能证明 mask 恒真」和「这次数据量够不够走视图」绑在一起**
（`_proven_masks` 里直接用了带 32 KiB 门槛的 `_fast_hits`）。于是小块上 `lt`、`clip`、
`where` 三样照付——4096 元素那档光 `load` 一条就要 66.6 µs。拆成 `_affine_known`
（只看地址花纹算不算得出来）+ 让 `_dead_tiles` 在有证明时也跑（`lt` 因此可跳过）之后，
小块从 0.80× 变成 1.07×，而且没有一例变慢。

100 倍仍然不在这一层。顺手量了纯 numpy 地板（同一元素数、`$TMPDIR/floor2.py`）：
`262144` 个元素一次 ``np.add`` fp32 **46 µs**、int64 稠密 59.5 µs、int64 广播 105 µs、
`clip` 199 µs、`buf[idx]` 456 µs、`np.where` 188 µs。也就是说**一条访存指令的下限就是
50–450 µs**，而 `vector_add 4.19M` 现在是 0.1615 ms——它早就贴着 98.7% 带宽，
不再吃这些固定成本。继续压的只有「小形状、多指令」那一档，天花板是 Python 里逐条发
numpy 调用的开销，不是内存。

**Q2 砍一半代码**

`compile_kernel` 加了 60 行（缓存 + 键 + 清缓存），`_proven_masks` 净减 2 行（判据换成
`_affine_known`）。**净增**，不硬凑。

**Q3 边界与漏洞**

- 缓存键不含缓冲区**内容**，只含形状/dtype/标量/常量/grid。这是对的（`trace` 只用
  `Ptr(name, shape, dtype)`），但因此**返回的是同一份 `Program`**——我自己的
  `test_ir_ids.py` 里那个「把 id 全 +1000」的用例立刻踩到：它改的是缓存里的那份，
  后面的测试全跟着错。已改成先 `copy.deepcopy`，并在 `compile_kernel` 文档里写明
  「想改先 deepcopy」。
- `_dead_tiles` 的早退改成 `if not _views_in_use(...) and not proven`——只放宽到
  「有证明时也跑」，没有把「视图」和「证明」彻底解耦（视图不成立时 offsets 仍然必须算，
  因为要走 gather）。
- 新增 `tests/test_trace_cache.py` 四例：命中返回同一对象、换一组数据复用 IR 结果逐元素
  相等、不同形状/常量不串、`GKERN_NO_TRACE_CACHE=1` 真的关掉。

**Q4 无限时间重审**

真正的执行器分层还是没做。现在能说清它值多少：小形状上每条指令 ~10–25 µs 里有相当部分
是**逐条 numpy 调用 + 字典存取**，把它们合成一个表达式树（只对 elementwise 链、不碰归约）
能把「k 条指令」压成「1–2 次调用」。上界就是这个表：4096 元素时一次 `np.add` 46 µs 里
真正的算术不到 5 µs。但这是新执行器，不是顺手改。

**Q5 顶级工程师打磨**

缓存有 256 条 FIFO 上限与 `clear_trace_cache()`；键用 `repr` 兜住不可哈希的常量；
`_affine_known` 与 `_fast_hits` 的差别写进了 docstring（免得下一个人又把两者混用）。

**本轮新增待办**

1. 执行器分层：elementwise 链合成一次 numpy 表达式（上界见 Q1 的地板表），先量再改。
2. `run()` 之外那 13–19% 的固定开销（两份 `ascontiguousarray` + `empty_like`）：输入本来就
   连续时那两次复制可以省，但要证明调用方不会拿非连续数组进来。
3. 缓存键对**内核闭包变量**是不设防的（`repr(fn)` 里有 `qualname`，闭包里改了值不会失效）——
   目前仓库里的 kernel 都不闭包捕获变量，将来要捕获就得把闭包变量并进键。

**本轮实际改动**：`src/gkern/compiler/__init__.py`（追踪缓存 + `clear_trace_cache`）、
`src/gkern/compiler/codegen.py`（`_affine_known` + `_proven_masks` 解绑 + `_dead_tiles` 早退条件）、
`tests/test_trace_cache.py`（新增 4 例）、`tests/test_ir_ids.py`（deepcopy）、
`README.md` 与 `docs/jd-mapping.md`（176 函数 / 211 用例）。提交 `841b1c0`；**未推送**。

## 第 14 节：执行器分层到底值多少（2026-12-04 21:0x，只量不改）

> 第 13 节把「执行器分层」列为下一件大事，但没量过它值多少。这一节只做测量，不改代码——
> 免得又落进「先改再找收益」的老坑。

**量法**：同一个算法（`scale_gelu` 的 tanh 近似）两种实现，同进程交替各跑 15 次取中位比值：
①走 IR（`ops.run_scale_gelu`，22 条指令）；②手写成一次 numpy 表达式
（`0.5*y*(1+np.tanh((y+0.044715*y*y*y)*K))`，`y = x*scale`）。

| n | IR / 手写融合（中位） |
|---|---|
| 4096 | **15.71×** |
| 65536 | **3.12×** |
| 262144 | **2.51×** |

**钱花在哪**（`$TMPDIR/prof9.py`，gelu n=4096 单次 793 µs、22 条指令）：

| 项 | 耗时 | 次数 |
|---|---|---|
| `_eval` 合计 | 347 µs | 22 |
| └ `_ensure` | **109 µs（占 `_eval` 31%）** | 20 |
| └ `_operands` | 44 µs | 11 |
| `eval:const` | 108 µs | — |
| `eval:mul` | 134 µs | — |
| 其余（`run()` 之外：`ascontiguousarray`×2、`empty_like`） | 446 µs | — |

`_ensure` 里最贵的一步是 `np.broadcast_to`：本机实测**一次 6.5 µs**（与元素数无关，是
numpy 造 ndarray 的固定成本），20 条指令就是 130 µs。也就是说**一条指令的固定成本约
10–16 µs，其中真正算数不到 2 µs**——这正是「一条 IR = 一次 numpy 调用」的代价。

**结论（可引用）**：执行器分层（把 elementwise 链合成一次求值）的上界是
**小块 15.7×、65536 元素 3.1×、262144 元素 2.5×**，且倍率随元素数下降——
跟「访存已到 98.7% 峰值」是同一件事的两面：大块是带宽绑死，小块是调用开销绑死。

**为什么这一轮不实现**：改执行器要动 `_eval` 的调度模型（把指令图变成表达式），
且必须同时保住三道运行时保险（基址非负/界内/批内连续）、`_fill_missing` 的补算、
以及 211 条测试的语义。这是独立一轮的活，不是顺手改；本轮已把「值多少」钉死在
上面这张表上，下一轮可以直接拿它当验收标准（做出来必须先复现 15.7×/3.1×/2.5× 的量级）。

**待办**（接第 13 节）：①按上表实现 elementwise 链融合，验收＝小块 ≥10×、65536 ≥2.5×；
②`_ensure` 的 `np.broadcast_to` 可以缓存（同一条 const 指令在每个 chunk 里算一次就够）；
③`run()` 之外那 446 µs 里有两份 `ascontiguousarray` + `empty_like`，输入本来就连续时可省。

## 第 15 节：第 14 节的解释是错的——瓶颈不是「一条指令的固定成本」（2026-12-05，复核 5096f4e）

第 14 节把倍率随元素数下降解释成「一条指令固定成本 10–16 µs、真正算数不到 2 µs」，
并据此把执行器分层（指令图 → 一条表达式）定为下一轮的主要工作。**这个解释被实测否证**。

**否证过程**（同一台机器、同进程）：

1. `_eval` 逐条计时 vs 裸 numpy 做同样的事（`$TMPDIR/prof16.py`，同一批操作数、按
   `codegen._align` 对齐后裸量）：`mul` 871.5 µs vs 788.3 µs、169.7 vs 862.2、
   245.5 vs 804.7、538.9 vs 976.8，`add` 231.8 vs 942.8，`tanh` 651.5 vs 1283.3。
   **两者同一量级、互有胜负** ⇒ 解释器那层薄开销（`_ensure`/`_operands`）不是主因。
2. 三臂对照（`$TMPDIR/ws2.py`，n=262144，21 轮交替取 p20）：手写一条 numpy 表达式
   **1725 µs**、同样 10 条调用但中间值全留 **5381 µs**、同样 10 条调用但用完即 pop
   **1871 µs**。指令条数完全一样，`keep/release = 2.88×`。
3. 四臂版加「中间值来自预先触碰过的缓冲池」（`$TMPDIR/pool.py`）：`keep` 3.12× →
   `keep_pool` 2.09×，且 **minor page fault/次 从 1752 降到 0**。⇒ 两条原因各占一半：
   工作集超出缓存、以及每次新分配的首次触碰页错误。
4. 真实执行器里做原型（`$TMPDIR/live.py` → `execute_live`）：n=262144 单次
   **12928.7 → 6430.7 µs（2.01×）**，输出逐位一致；随机顺序各 40 轮复核
   **13514.5 → 3942.3 µs（p20 比 0.29×，median 比 0.47×）**。

**所以真正的工作不是「把指令合成表达式」，而是「别让所有中间结果同时活着」。**
前者要重写调度模型、保住三道运行时保险，后者只是一张读者表。落地见 `5096f4e`。

**落地后的读数**（README「执行器的用完即扔」一节，随机顺序 A/B 各 30–40 轮取 p20）：
`scale_gelu` n=262144 14.71→7.20 ms（**2.04×**）、`matmul` 256³ BM=BN=16
59.45→30.69 ms（**1.94×**）、BM=BN=32 27.51→19.38 ms（**1.42×**）、
`scale_gelu` n=65536 1.20×；`vector_add` n=262144 与 `scale_gelu` n=4096
那两档 0.93–0.95× 是噪声（同噪声区里单独 40 轮测 vadd 得 1.019×）。

**三问答复（按 AGENTS 24A）**

- **X（字面）**：第 14 节的 15.7×/3.1×/2.5× 不是「解释器开销的上界」，它是
  「工作集代价的上界」；本轮已拿到其中 2.0×，剩下的是同一条链上还没做的两件小事。
- **Y（要的判断）**：执行器分层（指令图 → 表达式）该不该做？**不该按原计划做**——
  它解决的是已经证明不是瓶颈的那一项（`_eval` 与裸 numpy 同量级）。同样收益可以靠
  「值生命周期 + 缓冲池复用」拿到，成本低一个数量级。这条判断有 `path:line` 级的
  对照数据支撑（上表 2 与 3）。
- **Z（可顺带做）**：
  1. **中间结果复用缓冲池**：判据＝`keep_pool` 那一臂的 2.09× 能在真实执行器里复现
     一半（≥1.4×，n=262144）；预期省掉剩下那 1752 次 page fault；成本约 0.5 天
     （要给每个 tile 按 `(shape, dtype)` 分池、并在值被释放时归还）。
     命令：`PYTHONPATH=src python3 $TMPDIR/ab_rel.py` 加一条 pool 臂。
  2. **`_ensure` 的 `broadcast_to` 缓存**：判据＝const 指令在 1364 个 chunk 里的
     总耗时减半（`prof13.py` 记到 5 次 const 共 257 µs）；预期省 100–150 µs/次执行；
     成本约 2 小时。
  3. **`run()` 外的两份 `ascontiguousarray`**：判据＝输入已连续时省掉它们且
     `pytest` 全绿；预期省 200–400 µs（第 14 节量到 run 之外共 446 µs）；成本约 1 小时。

**边界（诚实）**：本节所有倍数都在**同一台机器、同一进程、随机顺序交替**下取得；
跨进程/跨树的对比在这台机器上不可信（顺序偏置能把 0.80× 翻成 1.01×，见第 14 节的记录）。
`matmul` 那两档的绝对耗时波动很大（同配置不同轮次 26–69 ms），倍率只在同一次 A/B
内部可比。测试用例总数 218 是「构建了 C++ 扩展」的口径，移走 `.so` 后是 196 passed /
1 skipped——`2ba5278` 已把 README 写清楚，`verify_numbers.py` 的 `doc_test_count`
只数函数个数（182），抓不到这种「有条件写成无条件」的口径错。

## 第 16 节：剩下的是「固定成本」，不是「解释器开销」（2026-12-06，复核 8adb0f1）

**一 问题是什么**

第 15 节把「一条指令固定成本 10–16 µs」这个解释否掉了，但没说清剩下的差距在哪。
本轮要回答：n=4096 那档对 `scale_gelu` 仍是 16.96×，这 16 倍是谁的。

答案：**是每次 execute 都要重算一遍、但和数据内容无关的那几样东西。**
放行表、释放表、批大小、死代码集合，四者只依赖指令表与缓冲区的形状/类型。
第 15 节把它们算进「run() 之外」，其实它们都在 run() 之内。

**二 基线（改动前，同机同进程）**

`PYTHONPATH=src python3 -m pytest --ignore=tests/test_repo_hygiene.py` → 218 passed（2f67b6f）。
小块排他画像（`$TMPDIR/prof_small.py`，n=4096，total 1192 µs）：`_eval` 205.04 µs（17.2%）、
`_ensure` 140.46（11.8%）、`_batch_blocks` 129.56（10.9%）、`_operands` 83.76、`_align` 62.11。
单独量 `cg._batch_blocks(prog)`：**129.08 µs/次**（`$TMPDIR/bb.py`，200 次取 p20）。

**三 改了什么（`src/gkern/compiler/codegen.py`，commit 8adb0f1）**

1. `_batch_blocks` 里的 `int(np.prod(node.shape))` 换成纯 Python 连乘 `_numel(shape)`。
   单次 `np.prod((256,))` = 6.182 µs、`math.prod` = 1.659 µs，23 个 Tile 差 130 µs。
   实测 `_batch_blocks` 73.02 → 12.62 µs（`$TMPDIR/ab_bb.py`，30 轮交替）。
2. `_ensure` 补完前导批轴后若 `res.shape == target` 直接返回，省掉第二次 `broadcast_to`。
3. `_PLAN_CACHE`：键 `(id(program), 缓冲区形状/类型)`，值
   `(program, fast, releases, step, dead缓存)`；取出时 `hit[0] is program` 再校验一次
   （键里带 id 会回收复用，这是唯一的正确性前提）。死代码集合按 `(nb, frozenset(proven))`
   另存一档——整批路径按 chunk 连算十几次，除尾巴外 proven 全同。
4. `_release` 在热循环里内联（每条指令一次函数调用值 2 µs）。

**四 收益（同进程逐轮交替 25 轮取 p20；括号内为单独隔离该改动的比值）**

| 用例 | 关 | 开 | 合计 |
| --- | --- | --- | --- |
| `scale_gelu` n=4096 | 357.8 µs | 271.1 µs | **1.33×**（计划缓存 1.26×、`_ensure` 1.07×） |
| `scale_gelu` n=16384 | 428.9 µs | 344.5 µs | **1.21×**（1.23×、1.07×） |
| `scale_gelu` n=65536 | 649.6 µs | 556.0 µs | **1.15×**（1.13×、1.06×） |
| `scale_gelu` n=262144 | 1635.9 µs | 1462.1 µs | 1.10× |
| `vector_add` n=4096 | 240.0 µs | 201.9 µs | **1.14×** |
| `vector_add` n=65536 | 312.9 µs | 278.5 µs | 1.11× |
| `vector_add` n=262144 | 377.9 µs | 344.7 µs | 1.11× |

**收益随尺寸下降**：大块早被带宽绑死，缓存省的是固定成本。这也解释了本仓此后的方向——
单核 numpy 执行器在 262144 上已与手写 numpy 打平（1.00×，第 15 节），剩下只有
「小 kernel 的固定成本」与「换执行后端」两条路。

**五 边界与踩坑**

- **缓存察觉不到 monkeypatch**：`tests/test_affine_fastpath.py::test_dead_tiles_are_not_evaluated`
  红过一次（`AssertionError: 没少算：{'on': 5, 'off': 5}`），因为计划缓存把上一次的放行表
  留住了。修法是新增 `clear_plan_cache()` 并在换实现处显式调用，同时把这条约束写进
  `_plan`/`clear_plan_cache` 的 docstring。
- **`_numel` 不是 `math.prod` 的重复**：`math.prod` 对 tuple 也要走一遍迭代器协议，实测
  两者差 0.1 µs 以内；选纯 Python 是为了不新增 import 且保持 shape 为 numpy int 时也安全。
- 新增 `tests/test_plan_cache.py` 四条：同 program 同形状命中同一对象、换缓冲区形状必重建、
  冷热结果逐元素相同、死集合按 `(nb, proven)` 缓存且 proven 变了要重算。
- 全套：**222 passed**（构建了 `gkern_cpp`）／**200 passed + 1 skipped**（移走 `.so`）；
  `eval/run_cases.py` 20/20；`scripts/verify_numbers.py` 全部数字复算通过。
- 本轮**没有**动 `_operands`/`_align`（每条指令重新对齐）——它们现在是小块剩余的最大一项，
  但改法要动 `_eval` 的操作数协议，属独立一轮。

**三问答复（按 AGENTS 24A）**

- **X**：小块还剩的 16.96× 里，这一轮拿回 1.33×；剩下的主要是「每条指令都重新 `_align`
  一遍操作数」与「`_eval` 分派」。
- **Y**：该不该继续抠小块？**该，但只剩一次机会**——`_operands`/`_align` 合并后若仍旧
  是每指令一次版本化，收益会在 1.2–1.4× 见顶；再往下必须换执行后端（Numba/C++ 扩展/直接把
  整块 kernel 编译成一条表达式），那是另一个数量级的工程。
- **Z（可顺带做）**：
  1. **操作数对齐合并**：判据＝n=4096 上 `_operands`+`_align` 合计从 134 µs 降到 <50 µs，
     且 222 条测试全绿；预期端到端再 1.1–1.2×；成本约 3 小时。
  2. **表达式融合（elementwise 链编译成一条 numpy 表达式）**：判据＝`scale_gelu` n=4096
     从 271 µs 降到 <120 µs（对第 15 节手写 8 条 numpy 的 25.7 µs 地板留 4× 余量）；
     预期 2×以上，但要处理 `load`/`store`/mask 与 `_fill_missing` 的交互；成本约 1.5 天。
  3. **bf16 softmax 那一格的真卡数字**：判据＝`benchmarks/gpu_bench.py` 出一行 bf16
     `4096×1024` 的 GB/s 与占实测峰值百分比；预期 88–92%（fp32 同形状实测 97.8%）；
     成本约 20 分钟（需 GPU 空闲以避开时钟爬升）。

---

## 第 17 节 · 计时器错了，前面几节的「胶水开销」结论要跟着改（2026-12-06）

### 一、问题是什么

第 15/16 节量出「小块 n=4096 有 52 µs 与数据无关的固定开销」，并把它拆成
`_ensure`/`_operands`/`_align` 三块，写成「每条指令 10–16 µs 的胶水」。这一节先说
那组读数为什么不成立，再给成立的那一版。

### 二、计时器的问题（可复算）

之前的写法是「每次调用前后各取一次 `time.process_time()`」：

    t0 = time.process_time(); fn(); dt = time.process_time() - t0

用空 lambda 标定：本机 `time.process_time()` 自身约 **1.3 µs**，于是空 lambda 被量成
**1.331 µs**，而用「一次计时包 N 次」测得真值 **0.035 µs**（差 38 倍）。凡是接近或低于
1.3 µs 的读数全部失真：`_align` 被量成 2 µs（真值 0.082 µs）、np.zeros((16,256)) 被量成
6 µs（真值 0.645 µs）。

改对的写法（`$TMPDIR/harness.py`）：预热后，一次 `process_time()` 包住 N 次重复再除以 N，
多轮取最小值。

### 三、改对之后 n=4096 的真实去向

`execute` 全程 **163 µs**；按「把某个函数换成桩，看掉了多少」逐级剥：

| 换成桩的函数 | 剩余 | 说明 |
| --- | --- | --- |
| 原样 | 163 µs | 基线 |
| float 计算复用同一块内存 | 194 µs* | 与基线同量级，说明 `_eval` 的数值计算不是主项 |
| 再桩 `_scatter` | 194 µs | 写回几乎免费（视图直写） |
| 再桩 `_proven_masks` | 173 µs | **省 39 µs** |
| 再桩 `_dead_for` | 133 µs | 省 37 µs（缓存未命中时） |

\* 该行是另一轮运行的基线（329.5 µs），单独观测：数组分配占了其中约 87 µs。

单项（正确计时器）：`_proven_masks` **38.2 µs**、`_affine_run` 11.6 µs、term 的 `_eval`
0.3 µs、遍历 24 条指令 1.9 µs、`_plan` 命中 1.58 µs、`_dead_for` 命中 0.20 µs、
`_proven_values` 0.14 µs、`_grid_offsets` 0.98 µs、`compile_kernel` 命中 5.34 µs。

结论：**剩下的最大一项是 `_proven_masks`，不是 `_eval`，也不是 `_align`。**

### 四、改了什么

`_proven_for(plan, program, buffers, pid_coord, nb)`：按 `(nb, pid 向量的字节)` 缓存在
计划对象的第 6 个槽位（上限 64 档）。同一个 chunk 每次 execute 的 pid 向量完全一样，
所以命中是常态。`_plan` 的返回值从 5 元组扩成 6 元组。

### 五、实测（同进程、一次计时包 N 次、多轮取最小）

| 量 | 关 | 开 |
| --- | --- | --- |
| `_proven_masks` 单次 | 38.20 µs | 0.66 µs（命中） |
| `vector_add` n=4096 | 155.6 µs | 93.8 µs（**1.66×**） |
| `vector_add` n=65536 | 254.9 µs | 186.8 µs（1.36×） |
| `scale_gelu` n=4096（三次重跑） | 242/248/307 µs | 235/212/190 µs（中位 **1.17×**） |
| `scale_gelu` n=16384（三次重跑） | 448/488/416 µs | 342/452/308 µs（中位 **1.31×**） |
| `scale_gelu` n≥65536 | — | 0.56–1.30×，全在噪声里 |

**能钉住的只有 37.5 µs/次的固定节省**；端到端倍率按中位报，不按最好那次报。这台机器
当时 load 12、另有会话在跑，同一配置三次重跑能差 60%。

### 六、边界与反证

- 反证：把缓存键里的 pid 向量去掉，`test_proven_cache_is_keyed_by_the_pid_vector`
  必红（实测 `AssertionError: pid=255 的缓存结果与现算不一致`）。
- 新增三条用例：命中等于现算、不同 chunk 分开缓存、开关缓存输出逐位相同。
- 全套 **225 passed / 0 skipped**（移走 `gkern_cpp` 扩展时 203 passed / 1 skipped）。

### 七、待办

1. **`_proven_masks` 自己还能更快**：它现在对每个 fast 条目重跑 `_affine_run`（11.6 µs），
   而放行表已经在 `_fast_tiles` 里算过同一组 `(first, step, span)`。判据＝把这段存进
   放行表条目后单次 <10 µs；预期省 25–30 µs；成本约 1 小时。注意 `first` 依赖 pid 向量，
   只有「span/步长」那部分可以预存。
2. **执行器分层的剩余部分**（第 15 节列过）：手写一条 numpy 表达式在 n=4096 上是 25.7 µs，
   当前 163 µs。判据＝降到 <120 µs；成本约 1.5 天。
3. **bf16 softmax 真卡那一格**：判据＝`benchmarks/gpu_bench.py` 出一行 bf16 `4096×1024`
   的 GB/s；预期 88–92%（fp32 同形状实测 97.8%）；成本约 20 分钟（需 GPU 空闲）。
