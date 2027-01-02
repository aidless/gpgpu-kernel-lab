# GPU 基准：NVIDIA GeForce RTX 3060 Laptop GPU

分母出处：**file**（`benchmarks/results/device_peak.json`），量于 unix 1796439779；带宽口径来自该文件自己记录的 method 字段，不在这里重述。

分母现量（1796439779）：HBM **314.7 GB/s**、fp16 **22.48 TFLOP/s**、fp32 **4.62 TFLOP/s**；预热 1534 ms（SM 时钟 1425.0→1335.0 MHz）之后测；启动地板 **15.1 µs**、L2 **3072 KiB**。

`roofline×` = 实测时间 ÷ 峰值下界，越接近 1 越说明这个算子已经吃满硬件。
**`bound` 列必须一起读**：`launch-bound` 表示这个形状小到测的是启动开销而不是带宽，它的 `roofline×` 大不代表实现差；`cache-resident` 表示工作集装进了 L2，此时的 `GB/s` 可以超过 HBM 峰值——那不是超频，是没在测 HBM。

`roofline×` 略小于 1 是可能的：分母是**持续负载**下量的峰值，而短 kernel 跑在 boost时钟上——笔记本 80 W 功耗墙下，这中间的差就是被功耗吃掉的频率。

| 算子 | ms | GB/s | TFLOP/s | roofline_ms | roofline× | bound | max_abs_err |
|---|---|---|---|---|---|---|---|
| vector_add n=4096 | 0.005 | 9.8 | 0.0 | 0.0002 | 32.13 | launch-bound | 0.0 |
| vector_add n=65536 | 0.0061 | 128.0 | 0.0 | 0.0025 | 2.46 | launch-bound | 0.0 |
| vector_add n=262144 | 0.0044 | 714.4 | 0.0 | 0.01 | 0.44 | launch-bound | 0.0 |
| vector_add n=4194304 | 0.1615 | 311.6 | 0.0 | 0.1599 | 1.01 | bandwidth-bound | 0.0 |
| softmax 64x64 | 0.0049 | 6.7 | 0.0 | 0.0001 | 47.21 | launch-bound | 0.0 |
| softmax bf16 64x64 | 0.0066 | 2.5 | 0.0 | 0.0001 | 126.86 | launch-bound | 0.00195 |
| softmax 64x256 | 0.005 | 26.1 | 0.0 | 0.0004 | 12.05 | launch-bound | 0.0 |
| softmax bf16 64x256 | 0.0058 | 11.3 | 0.0 | 0.0002 | 27.78 | launch-bound | 0.000488 |
| softmax 64x1024 | 0.0045 | 117.7 | 0.0 | 0.0017 | 2.67 | launch-bound | 0.0 |
| softmax bf16 64x1024 | 0.0047 | 56.3 | 0.0 | 0.0008 | 5.59 | launch-bound | 0.000732 |
| softmax 64x4096 | 0.008 | 262.6 | 0.0 | 0.0067 | 1.2 | launch-bound | 0.0 |
| softmax bf16 64x4096 | 0.0079 | 133.0 | 0.0 | 0.0033 | 2.37 | launch-bound | 0.000183 |
| softmax fp32 4096x1024 | 0.1091 | 307.7 | 0.0 | 0.1066 | 1.02 | bandwidth-bound | 7.45e-09 |
| softmax bf16 4096x1024 | 0.0582 | 288.2 | 0.0 | 0.0533 | 1.09 | bandwidth-bound | 3.05e-05 |
| matmul fp32 256x256x256 | 0.0166 | 47.4 | 2.023 | 0.0073 | 2.28 | launch-bound | 1.53e-05 |
| matmul fp16 256x256x256 | 0.0156 | 50.5 | 2.156 | 0.0025 | 6.23 | launch-bound | 0.0306 |
| matmul fp32 1024x1024x1024 | 0.4192 | 30.0 | 5.123 | 0.4648 | 0.9 | compute-bound | 6.1e-05 |
| matmul fp16 1024x1024x1024 | 0.1452 | 86.7 | 14.79 | 0.0955 | 1.52 | compute-bound | 0.0714 |
| matmul fp32 4096x4096x4096 | 29.276 | 6.9 | 4.695 | 29.7487 | 0.98 | compute-bound | 0.000336 |
| matmul fp16 4096x4096x4096 | 6.9958 | 28.8 | 19.646 | 6.1138 | 1.14 | compute-bound | 0.163 |
| fused_mlp 64x32x48 | 0.0182 | 1.5 | 0.011 | 0.0001 | 213.91 | launch-bound | 2.86e-06 |
| fused_mlp 512x512x512 | 0.068 | 46.3 | 3.948 | 0.0581 | 1.17 | compute-bound | 3.81e-05 |
| fused_mlp 1024x512x1024 | 0.1909 | 44.0 | 5.624 | 0.2324 | 0.82 | compute-bound | 7.63e-05 |
