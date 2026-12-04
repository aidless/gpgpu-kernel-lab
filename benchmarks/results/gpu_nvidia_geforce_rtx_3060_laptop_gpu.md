# GPU 基准：NVIDIA GeForce RTX 3060 Laptop GPU

分母出处：**file**（`benchmarks/results/device_peak.json`），量于 unix 1796397638；带宽口径来自该文件自己记录的 method 字段，不在这里重述。

分母现量（1796397638）：HBM **314.8 GB/s**、fp16 **22.69 TFLOP/s**、fp32 **4.59 TFLOP/s**；预热 1537 ms（SM 时钟 1425.0→1245.0 MHz）之后测；启动地板 **11.5 µs**、L2 **3072 KiB**。

`roofline×` = 实测时间 ÷ 峰值下界，越接近 1 越说明这个算子已经吃满硬件。
**`bound` 列必须一起读**：`launch-bound` 表示这个形状小到测的是启动开销而不是带宽，它的 `roofline×` 大不代表实现差；`cache-resident` 表示工作集装进了 L2，此时的 `GB/s` 可以超过 HBM 峰值——那不是超频，是没在测 HBM。

`roofline×` 略小于 1 是可能的：分母是**持续负载**下量的峰值，而短 kernel 跑在 boost时钟上——笔记本 80 W 功耗墙下，这中间的差就是被功耗吃掉的频率。

| 算子 | ms | GB/s | TFLOP/s | roofline_ms | roofline× | bound | max_abs_err |
|---|---|---|---|---|---|---|---|
| vector_add n=4096 | 0.0078 | 6.3 | 0.0 | 0.0002 | 49.84 | launch-bound | 0.0 |
| vector_add n=65536 | 0.0076 | 103.1 | 0.0 | 0.0025 | 3.05 | launch-bound | 0.0 |
| vector_add n=262144 | 0.0082 | 381.6 | 0.0 | 0.01 | 0.82 | launch-bound | 0.0 |
| vector_add n=4194304 | 0.1619 | 310.8 | 0.0 | 0.1599 | 1.01 | bandwidth-bound | 0.0 |
| softmax 64x64 | 0.0089 | 3.7 | 0.0 | 0.0001 | 85.09 | launch-bound | 0.0 |
| softmax 64x256 | 0.0084 | 15.5 | 0.0 | 0.0004 | 20.29 | launch-bound | 0.0 |
| softmax 64x1024 | 0.0086 | 61.3 | 0.0 | 0.0017 | 5.13 | launch-bound | 0.0 |
| softmax 64x4096 | 0.0089 | 236.8 | 0.0 | 0.0067 | 1.33 | launch-bound | 0.0 |
| matmul fp32 256x256x256 | 0.0193 | 40.9 | 1.743 | 0.0073 | 2.63 | launch-bound | 1.53e-05 |
| matmul fp16 256x256x256 | 0.0188 | 41.7 | 1.781 | 0.0025 | 7.54 | launch-bound | 0.0257 |
| matmul fp32 1024x1024x1024 | 0.3017 | 41.7 | 7.119 | 0.4679 | 0.64 | compute-bound | 6.1e-05 |
| matmul fp16 1024x1024x1024 | 0.1892 | 66.5 | 11.348 | 0.0946 | 2.0 | compute-bound | 0.0724 |
| matmul fp32 4096x4096x4096 | 29.2438 | 6.9 | 4.7 | 29.9431 | 0.98 | compute-bound | 0.00032 |
| matmul fp16 4096x4096x4096 | 5.9542 | 33.8 | 23.083 | 6.0572 | 0.98 | compute-bound | 0.167 |
| fused_mlp 64x32x48 | 0.0321 | 0.8 | 0.006 | 0.0001 | 376.86 | launch-bound | 2.86e-06 |
| fused_mlp 512x512x512 | 0.0665 | 47.4 | 4.039 | 0.0585 | 1.14 | compute-bound | 3.81e-05 |
| fused_mlp 1024x512x1024 | 0.2028 | 41.4 | 5.296 | 0.2339 | 0.87 | compute-bound | 6.87e-05 |
