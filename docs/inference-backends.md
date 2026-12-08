# 原生推理后端实测对比（XQ_b4c384 / RTX 2080 Ti）

本文汇总 TensorRT、ONNX Runtime（CUDA EP / WebGPU EP，含原始导出图与 Px0 风格手写静态图两代实测）、自有 CUDA 后端与 PyTorch+Triton 编译版在 RTX 2080 Ti（Linux x86_64，独占算力）上的实测对比、图优化与算子融合瓶颈分析、运行库依赖体积，以及 WebGPU 跨平台可用性结论。

## 1. 结论摘要

- **NVIDIA 显卡路线（保留自有 CUDA）**：
  - **ONNX Runtime CUDA EP 1.32.0**：原始 `torch.onnx.export` 路线经三级图优化（`rayscan_fp16` + I/O Binding）后，batch=256 为 `5,440 evals/s`（PyTorch 的 48.7%），batch=32 仅 `1,006 evals/s`（受未启用 CUDA Graph 的 ~30 ms CPU 发射墙拖累）。改按 **Px0 标准手写静态图**（0 动态 `Shape`/CPU 回退、预转置 2D `MatMul`、3D 压平 `RayScan`、`SimplifiedLayerNormalization` / `SkipSLN` / `QuickGelu` + CUDA Graph）后，batch=32 跃升 **5.1×** 至 **`5,101 ~ 5,114 evals/s`**，batch=256 达 **`5,817 evals/s`**（`0/256` 局面超容差 PASS），但仍仅为自有 CUDA（`9,254 ~ 9,681 evals/s`）的 **55% ~ 63%**。逐模块子图拆账证明差距来自 ~16 ms 算子融合缺口（`RayScan` 7.5 ms + Turing 无 FlashAttention-2 的标准 SDPA/2D RoPE/深度卷积 17.1 ms），而非图构建开销；且在干净环境中运行 `Conv` 仍动态 `dlopen("libcudnn.so")`，连同 CUDA 13 运行库总解压体积达 **~2.0 GiB**。
  - **TensorRT 11.5**：原始 `rayscan_fp16` 在 batch 128/256 领先自有 CUDA 6.9%/9.4%，但有 32 个局面超容差；矩阵乘与卷积采用 FP32 累加后四档批量均通过 512 局面验收，CPU 往返吞吐（`7,553 / 8,443 / 8,849 / 8,951 evals/s`）分别落后自有 CUDA 18.4% / 12.8% / 6.0% / 3.7%，且需额外分发运行库与预构建计划并承担 ~365 ms refit 换权重开销。
  - 综合吞吐、精度、分发体积与热换权重速度，**NVIDIA 平台采用自有 CUDA 后端（`crates/tengen-infer`）**，不引入 ORT CUDA 或 TensorRT。
- **跨厂商（AMD / Intel）预研路线（ORT WebGPU 备选）**：
  - ONNX Runtime WebGPU EP 1.27.0 运行库体积极小（单文件 `libonnxruntime.so.1.27.0`，解压 **30.3 MiB**，zstd-9 压缩 **9.94 MiB**，零 CUDA/cuDNN 依赖）。
  - 改为 **Px0 风格手写静态图 + `raw` 输出（100% WebGPU，0 CPU 回退，CPU 侧完成掩码与 `LogSoftmax`）+ 关 Graph Capture** 后，FP32 吞吐由 `259 / 566 / 1,052 / 1,246` 提升至 **`1,136 / 1,264 / 1,527 / 1,645 evals/s`**（小批量提速 **4.4×**，256 局面 `0/256` 超差 PASS），约为自有 CUDA 的 **12% ~ 18%**。
  - WebGPU FP16 经 Px0 静图改造后速度反超 FP32（`1,717 ~ 2,002 evals/s`），但即便强制 RMSNorm、Head 与 RayScan `log_a` 走 FP32，**256 局面验收仍 FAIL**（`84/256` 超差，`max_lp = 0.1564 > 0.0597`），WGSL `f16` 矩阵乘累加精度不足。此外 Linux NVIDIA Vulkan 下 `enableGraphCapture=1` 每次调用泄漏约 21 个文件描述符且输出错误。若后续扩展 AMD/Intel 显卡，应走 **Px0 静态图 + `raw` + FP32 + 关 Graph Capture**。

---

## 2. RTX 2080 Ti 实测总表（XQ_b4c384）

测试条件：
- 模型与权重：`XQ_b4c384`（`u_dw_ray`，12 层，d_outer=384，d_inner=192，161 个有效权重输入，90 格 / 2062 着法）。
- 硬件口径：同一张独占 RTX 2080 Ti（250W，Linux x86_64，NVIDIA R580 驱动）；总表主口径均为 **CPU 往返吞吐（evals/s）**（输入从 CPU 送入，等待最终 `log_pi`/`value`/`draw` 回到 CPU）。
- 精度口径：均对比 PyTorch CPU float32 参考实现。旧版 ORT 使用 `minimax_flow/device_check.py` 4 局面校验（fp16 容差 0.0641，fp32 容差 ~1.9e-4）；Px0-v2 ORT 扩展至 256 局面全检（同一 `tolerance()` 公式，该检查点 fp16 容差 0.0597，fp32 容差 1.85e-4）；TensorRT 使用 `tests/native/inference.py` 的 512 局面验收。

| 后端与配置 | B=32 (evals/s) | B=64 (evals/s) | B=128 (evals/s) | B=256 (evals/s) | 热换权重 | 精度验收（相对 CPU FP32） | 相对自有 CUDA (B=32 / 256) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **PyTorch+Triton (fp16)** | 6,121 ~ 6,889 | 7,624 ~ 8,995 | 9,817 ~ 10,513 | 10,685 ~ 11,194 | ~10 ms | PASS（基准） | 70% / 118% |
| **自有 CUDA (`tengen-infer`)** | **9,254** | **9,681** | **9,415** | **9,291** | 毫秒级 | **PASS** | **100% / 100%** |
| **TensorRT 11.5 (fp16, FP32累加)** | 7,553 | 8,443 | 8,849 | 8,951 | 365 ms *(refit)* | **PASS**（512 局各 2 超差） | 81.6% / 96.3% |
| 旧 ORT CUDA 1.32 (`rayscan_fp16`) | 1,006 | 1,678 | 3,456 | 5,440 | 4.22 ms | PASS（4 局 `max_lp=0.0249`） | 10.9% / 58.6% |
| **Px0-v2 ORT CUDA 1.32 (fp16, Hillis, init+CG)** | **5,101** | **5,500** | **5,596** | **5,817** *(GPU-IO 5,873)* | 204 ms *(重建)* | **PASS**（256 局 `0/256`，`0.0368`） | **55.1% / 62.6%** |
| **Px0-v2 ORT CUDA 1.32 (fp16, MatMul, init+CG)** | **5,114** | **5,395** | **5,519** | **5,713** *(GPU-IO 5,770)* | 200 ms *(重建)* | **PASS**（256 局 `0/256`，`0.0315`） | **55.3% / 61.5%** |
| **Px0-v2 ORT CUDA 1.32 (fp16, MatMul, input+CG)** | **5,104** | **5,385** | **5,527** | **5,708** *(GPU-IO 5,764)* | **4.2 ms** | **PASS**（256 局 `0/256`，`0.0315`） | **55.2% / 61.4%** |
| 旧 ORT CUDA 1.32 (`rayscan_fp32`) | 2,361 | 2,507 | 2,601 | 2,748 | 6.87 ms | PASS（4 局 `1.10e-5`） | 25.5% / 29.6% |
| **Px0-v2 ORT CUDA 1.32 (fp32, MatMul, init+CG)** | **2,785** | **2,852** | **2,936** | **3,038** | 207 ms *(重建)* | **PASS**（256 局 `0/256`，`2.3e-5`） | **30.1% / 32.7%** |
| 旧 ORT WebGPU 1.27 (`clean_fp32`) | 259 | 566 | 1,052 | 1,246 | 195 ms | PASS（4 局 `1.24e-5`） | 2.8% / 13.4% |
| **Px0-v2 ORT WebGPU 1.27 (fp32, MatMul, raw)** | **1,122** | **1,260** | **1,494** | **1,645** | ~565 ms *(重建)* | **PASS**（256 局 `0/256`，`2.3e-5`） | **12.1% / 17.7%** |
| **Px0-v2 ORT WebGPU 1.27 (fp32, Hillis, raw)** | **1,136** | **1,264** | **1,527** | **1,600** | ~656 ms *(重建)* | **PASS**（256 局 `0/256`，`1.9e-5`） | **12.3% / 17.2%** |
| 旧 ORT WebGPU 1.27 (`rayscan_fp16`) | 150 | 276 | 596 | 967 | 328 ms | **FAIL**（`0.0776 > 0.0641`） | 1.6% / 10.4% |
| **Px0-v2 ORT WebGPU 1.27 (fp16, MatMul, raw)** | **1,717** | **1,550** | **1,643** | **2,002** | ~522 ms *(重建)* | **FAIL**（256 局 `84/256`，`0.1564`） | **18.6% / 21.5%** |

> 注：旧版 ORT 首次启动时间（建会话 + 首跑）为 CUDA `0.95–1.03 s`、WebGPU `2.67–4.02 s`，峰值显存 CUDA `550–792 MiB`、WebGPU `607–985 MiB`。Px0-v2 单静态批量构建 + 建会话 + 首跑（B=256）为 CUDA `~0.39 s`（`0.10 + 0.13 + 0.16 s`）、WebGPU `~1.00 s`（`0.13 + 0.56 + 0.30 s`）；WebGPU 实测峰值显存 B=32/64/128/256 依次为 `243 / 348 / 725 / 1,222 MiB`（FP32）与 `219 / 280 / 442 / 1,041 MiB`（FP16）。

---

## 3. ORT 两代图优化演进与天花板归因

### 3.1 第一代：`torch.onnx.export` 渐进优化（外部权重）

最初通过 `torch.onnx.export` 导出外部权重图（161 个张量名与 `state_dict` 对齐），经五步渐进优化：

1. **原始导出图（`raw`，5,552 节点，1.0 MB）**：
   - `Mixed2DRoPEAttention._rotate_slice` 使用就地切片赋值与 `einsum`，导出 16 个 `ScatterND` 与 8 个 `Einsum`。
   - `BoardTransformer` 的 `move_table` 策略头用 `(q[:, src] * k[:, dst]).sum(-1)` 构造 `(B, 2062, 384)` 巨型中间张量（fp32），batch=256 达 **2.43 GB**，BFC 膨胀到 **4,274 MiB** 并 OOM。
   - 无 I/O Binding 时每次 `run()` 重复通过 PCIe 拷贝 27 MB 权重。
2. **`clean`（去 ScatterND/Einsum + 策略头矩阵化）**：改用 `MatMul(q_m, k_m^T)` 得到 `(B, 90, 90)`（batch=256 仅 8.3 MB）再 1D 索引出 2,062 着法，节点数 5,552 → 4,213，峰值显存 >4,274 → **786 MiB**。
3. **GPU I/O Binding（权重常驻显存）**：CUDA `clean_fp32` B=32 从 `1,116 → 2,377 evals/s`（2.13×），热换权重降至 `10.35 ms`（fp16 `4.22 ms`）。
4. **`rayscan`（批量 8 向 Hillis-Steele 并行前缀扫描）**：消除 `CumSum`/`Log`/`Exp`/`Where`，启动时间 `1.44 s → 0.95 s`，fp16 规避数值风险。
5. **`nodwconv`（9 路 NHWC 移位切片替代 8 个 3×3 深度卷积）**：**负收益**（CUDA fp32 从 `2,748 → 1,525 evals/s`，fp16 从 `5,440 → 4,884 evals/s`），展开成 72 组 `Slice+Mul+Add` 反而大幅拉高内核发射与显存读写开销。
6. **`fp16` 转换**：CUDA B=256 升至 `5,440 evals/s`，但 B=32 反而跌至 `1,006 evals/s`（31.8 ms/批）。原因：动态 batch 产生 8 个 `MemcpyFromHost` 与 9.3% CPU 形状计算节点，彻底阻断 CUDA Graph，留下约 **30 ms/批的固定 CPU 发射墙**；WebGPU 则因 68 个外部权重未预转置导致 `Transpose(W)` 占 22% 耗时。

### 3.2 第二代：按 Px0 标准手写静态 ONNX 图（Px0-v2）

参照 Px0（Lc0 系）的 `onnx::Builder` 范式，完全抛弃 `torch.onnx.export`，直接用 `onnx.helper` 按固定批量桶手写计算图：

- **0 动态形状 / 0 CPU 回退 / 0 `MemcpyFromHost`**：预计算完整 93-token 位置编码表（含 CLS + EdgeDistance + 2 Registers）和 93-token 2D RoPE `cos/sin` 表（CLS/Register 处为 1/0，省去切片拼接）；折叠 `sc_ada` 的 `+1.0` 到偏置；将 `1/sqrt(32)` 拆为 `32^-0.25` 折进 `q_norm`/`k_norm` 权重省掉 8 次注意力缩放核；融合 `v_proj + out_gate + w_a`（`192→400`）与 `move_q + move_k`（`384→768`）。
- **Px0 风格 2D `MatMul`**：将所有投影拍平为 `(B*S, K) @ (K, N)`。因为序列长 `S=93`（及 `90`）不是 TensorCore 块大小倍数，3D `MatMul (256,93,192)@(192,1024)` 走 StridedBatched 时每批按 `M=93` 补齐浪费算力（12 层实测 `6.84 ms`），拍平为 2D `(23808,192)@(192,1024)` 降至 **`5.94 ms`（-13.2%）**（`12× SwiGLU` 从 `13.18 → 10.73 ms`）。
- **3D 压平 `RayScan` 避开 4D `Pad` 慢路径**：微基准实测 ORT CUDA 的 4 次 4D `Pad (B,720,2,12)` 竟耗时 **20.99 ms**，压平为 3D `Pad (B,720,24)` 仅 **0.38 ms（提速 55×）**；配合 1D 索引的 3D `Gather/Scatter`（`0.74 ms`），将 4 层 `RayScan` 从 `30.44 ms` 压至 **`7.48 ms`（Hillis）** / **`8.14 ms`（3D Batched MatMul）**。
- **CUDA Contrib 算子与 Turing 避坑**：使用 `SimplifiedLayerNormalization`（默认域 `""`，`stash_type=1` 内部 FP32 累加）、`com.microsoft::SkipSimplifiedLayerNormalization` 与 `com.microsoft::QuickGelu(alpha=1.0)`（ORT 自动融合为 16 个 `SwiGLU`），开启 `enable_cuda_graph=1` + 持久化 GPU `OrtValue` 绑定。**必须禁用 `com.microsoft::MultiHeadAttention`**：在 Turing（SM 7.5，2080 Ti）上因不支持 FlashAttention-2，该单算子实测吃掉 **49.8 ms（占全图 60%）**；改用标准 `MatMul + Softmax + MatMul` 8 层仅耗时 **3.32 ms**。
- **预转置外部权重输入 vs 静态常量（CUDA）**：只要权重提前转置且位置/RoPE 表预计算传入，`weights_mode=input`（`5,708 evals/s`）与 `weights_mode=init`（`5,713 evals/s`）吞吐差距仅 **0.1%**，同时保留 **4.2 ms** 热换权重（无需 `init` 模式 ~200 ms 重建会话）。

### 3.3 B=256 FP16 逐模块耗时拆账（为何 ORT CUDA 卡在 44 ms，追不上自有 CUDA 的 27.6 ms）

Px0-v2 ORT CUDA（B=256 FP16，Hillis，100% `CUDAExecutionProvider`，0% CPU 回退）实测 GPU-IO 单批 **43.59 ms**（CPU 往返 **44.01 ms** = **5,817 evals/s**），独立子图计时合计精确对齐：

| 模块 | ORT CUDA v2 耗时 | 占比 | 与自有 CUDA / TensorRT 的融合差距来源 |
| --- | ---: | ---: | --- |
| **8× Attention + 2D RoPE + 深度卷积** | **17.11 ms** | 39.2% | Turing 无 FlashAttention-2，标准 SDPA 两次落 HBM（`3.32 ms`）；2D 分头 RoPE 无法复用通用 `RotaryEmbedding`，拆为 128 个显存带宽小核（`~4.0 ms`）；8× 深度卷积含 `Slice+Transpose+Conv+Transpose+Pad+Add`（`2.27 ms`）；其余为 QKV/Proj/QKNorm（`~7.5 ms`）。 |
| **12× SwiGLU FFN** | **10.73 ms** | 24.6% | 2D `w13` + 融合 `SwiGLU` + 2D `w2`，已接近 cuBLAS 极限。 |
| **4× RayScan** | **7.48 ms** *(Hillis)* / **8.14 ms** *(MatMul)* | 17.2% | 融合单核 CUDA/Triton 仅需 **~0.5–1.0 ms**；通用算子图每层仍要二十余次显存读写。 |
| **24× SkipSLN + 26× SLN** | **2.92 ms** | 6.7% | ORT 融合归一化核，开销已足够低。 |
| **4× 外层 down/up + cond_mod + Head** | **~5.4 ms** | 12.4% | `Add`/`Mul`/`Concat`/`Gather(2062)` 未与相邻 GEMM 融合。 |
| **合计** | **43.64 ms** *(实测 43.59 ms)* | **100%** | **RayScan 多花 ~6.5 ms + Attention/RoPE/dwconv 缺融合 ~8 ms + 外层零散 op ~1.5 ms ≈ 16 ms**，扣掉后正好与自有 CUDA（27.6 ms）及 TensorRT FP32-accum（28.6 ms）吻合。 |

**结论**：Px0 的主力网络以大 `MatMul` + 标准 MHA 为主，通用 ORT 能接近 cuBLAS 上限；而 Tengen `u_dw_ray` 含 **8 向 RayScan + 2D 分头 RoPE + V-Branch 3×3 深度卷积 + 窄通道（`d_inner=192`）**，通用算子图框架必然承受 ~16 ms 的中间张量显存往返税，只有手写融合内核（自有 CUDA）或全图代码生成编译器（TensorRT）才能消除。

---

## 4. ORT 运行库依赖与安装体积明细（含 cuDNN 事实勘误）

早期测试因宿主机环境残留 PyTorch 的 `libcudnn.so`，曾误判 ORT 1.32.0 CUDA EP 可免 cuDNN 运行 `Conv`。在**完全隔离的干净虚拟环境**复测确认：

- **`onnxruntime-gpu 1.32.0`（CUDA 13 构建）虽不在 `DT_NEEDED` 中硬链接 `libcudnn`，但执行 `Conv` 算子时仍动态 `dlopen("libcudnn.so")`**；缺少 `nvidia-cudnn-cu13` 时立即报错 `RequireCudnnHandle: dlopen failed for libcudnn.so`。
- 因此若保留 `Conv`，ORT CUDA 1.32.0 实际分发需在 997 MiB CUDA 13 运行库基础上**另加 ~1.0 GiB 解压体积的 cuDNN 9（合计 ~2.0 GiB）**；若走 `nodwconv` 去掉 `Conv`，吞吐还会再掉约 10%。

| 后端与文件清单（Rust `load-dynamic` 最小分发集） | 解压体积 (MiB) | `zstd -9` 压缩体积 (MiB) | 备注 |
| --- | ---: | ---: | --- |
| **ORT WebGPU 1.27.0** | | | pip wheel 24.0 MiB（含 Python 绑定） |
| └ `libonnxruntime.so.1.27.0` | 30.3 | 9.94 | 仅依赖 glibc/libstdc++；运行时 `dlopen` `libvulkan.so.1` |
| **ORT WebGPU 合计** | **30.3** | **9.94** | Linux 需系统或随包提供匹配驱动的 Vulkan ICD |
| **ORT CUDA 1.32.0（不含 cuDNN）** | | | pip wheel 240 MiB（不含 CUDA 13 与 cuDNN 运行库） |
| └ `libonnxruntime.so.1.32.0` | 33.23 | 11.13 | 核心运行时 |
| └ `libonnxruntime_providers_shared.so` | 0.01 | 0.00 | EP 共享桩 |
| └ `libonnxruntime_providers_cuda.so` | 268.61 | 171.93 | 含 sm_75/80/86/89/90/120 cubin |
| └ `libcublasLt.so.13` | 516.51 | 336.88 | `DT_NEEDED` 硬依赖 |
| └ `libcublas.so.13` | 51.67 | 45.45 | `DT_NEEDED` 硬依赖 |
| └ `libcurand.so.10` | 126.55 | 43.12 | `DT_NEEDED` 硬依赖（模型实际不用） |
| └ `libcudart.so.13` | 0.67 | 0.18 | `DT_NEEDED` 硬依赖 |
| **ORT CUDA 合计（不含 cuDNN / 含 cuDNN 9）** | **997.25 / ~2,000** | **608.69 / ~1,080** | 运行 `Conv` 实测需 `nvidia-cudnn-cu13` 动态加载 `libcudnn.so` |

> Linux 无头主机运行 WebGPU EP 注意事项：仅装 compute-only NVIDIA 驱动缺少 `/usr/share/vulkan/icd.d/nvidia_icd.json` 时，可从同版本 `libnvidia-gl-*-server` 包提取 `libEGL_nvidia.so.0`（而非无 X11 报 `vkCreateInstance` 失败的 `libGLX_nvidia.so.0`）写局部 ICD JSON，配合 `VK_ICD_FILENAMES`、`LD_LIBRARY_PATH` 及 `DRI_PRIME=pci-XXXX_XX_XX_X` 选卡。

---

## 5. WebGPU EP 实测缺陷与跨厂商可用性评估

### 5.1 本机 NVIDIA Vulkan（ORT WebGPU 1.27.0）实测踩坑

1. **`enableGraphCapture=1` 不可用**：在 100% WebGPU 落图的 `raw` 模式下实测，每调用一次推理线性泄漏约 **21 个文件描述符**（15 次推理进程 fd 从 `75` 涨到 `373`，默认 `ulimit -n=1024` 很快报 `Too many open files`），且提额到 `65536` 后输出数值依然全错（`max_lp = 6.55`）。必须保持关闭。
2. **2D×1D `MatMul` 数值 Bug**：图内计算 `value = MatMul(v_probs[B,3], [-1,0,1])` 在 WebGPU 1.27 会产出错误结果（误差 `0.196`，而同图 `log_pi` 误差 `1.3e-5`、`draw` 为 `0`）；改为 2D `[3,1]` 或走 `raw` 输出在 CPU 完成收尾后彻底消除。
3. **进程退出与多会话析构崩溃**：Linux NVIDIA Vulkan 下 Dawn 销毁会话（或同进程重建第二个会话）会触发段错误，长期服务需注意进程级生命周期管理或升级新版 Dawn/ORT。
4. **FP16 精度硬伤**：即使强制 RMSNorm、Head 与 RayScan `log_a` 均用 FP32，仅主干 `MatMul`/Attention 走 WGSL `f16`，256 局面仍有 **84/256 超容差（`max_lp = 0.1564 > 0.0597`）**；同一检查点在 ORT CUDA FP16（Tensor Core FP32 累加）为 `0/256`（`0.0315`）。因此 WebGPU 生产路线只能用 **FP32**。

### 5.2 AMD、Intel 与 Windows 平台评估（公开文档/Issue 整理，未真机实测）

> **实测范围声明**：本文仅在 **Linux x86_64 + NVIDIA RTX 2080 Ti（Vulkan）** 上做了真机实测；**AMD 显卡、Intel 显卡（核显/Arc）与 Windows 平台均未实测**，下表依据 ONNX Runtime 官方文档与公开 issue 整理。

| 平台 / 硬件 | 底层路径 | 已知问题与风险 | 可用性判断 |
| --- | --- | --- | --- |
| **Windows + NVIDIA / AMD / Intel**（未实测） | Google Dawn 默认走 **Direct3D 12**，可选 Vulkan（[ORT WebGPU EP 文档](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html)）。 | ① D3D12 依赖 `dxcompiler.dll` / `dxil.dll` 版本匹配；② 存在 GPU TDR（2 秒超时重置），大 batch 着色器易触发设备丢失；③ 多会话切换在 Dawn buffer 回收上存在显存滞留报告。 | **理论上可用，需真机验证**，建议限制单批尺寸防 TDR 并核对 DXC DLL。 |
| **AMD 显卡（Linux RADV / Windows D3D12）**（未实测） | Linux 经 Vulkan/Mesa RADV，Windows 经 D3D12。 | RDNA1 在 D3D12 开 `shader-f16` + subgroups 存在 fp16 精度 issue；部分复杂算子偶发着色器编译异常。 | **FP32 可作跨厂商候选（需跑 `device_check`）**；FP16 风险高。 |
| **Intel 显卡（Arc 独显 / 核显）**（未实测） | Linux 经 Mesa ANV/Xe，Windows 经 D3D12。 | 旧核显可能缺扩展导致静默回退 CPU；`maxStorageBufferBindingSize` 常为 128–256 MiB（必须先做策略头矩阵化）。 | **Arc 独显 FP32 有潜力，核显不保证可用或达标**，上线前需 `probe()` + `device_check`。 |

---

## 6. TensorRT 11.5 实测

TensorRT `11.5.0.63` CUDA 12 构建实测支持 RTX 2080 Ti（Turing，SM 7.5）。以动态批量 ONNX 图为基础，用与对照相同的 BF16 safetensors 检查点填充权重，按图定义精度构建引擎。每个计划覆盖 batch 32–256，针对 batch 128 优化，工作区上限 384 MiB。除另行注明，构建优化级别为 2，冷构建从空的 TensorRT 计时缓存开始。

### 6.1 吞吐与分层耗时

吞吐取预热后五轮的中位数。主口径每批从 CPU 复制局面、合法着法与温度，等待策略、局面价值与和棋概率全部回到 CPU。TensorRT 复用已分配的 I/O 缓冲。GPU I/O 口径在计时前完成输入拷贝，每批等待 GPU 完成，输出留在 GPU。两种口径的主数据均用普通提交。

三套后端在每个批量下交替运行，使用同一组局面。PyTorch 2.6.0 CUDA 12.4 未回落到 eager。总表采用通过验收的 FP32 累加版的 CPU 往返结果。

| 批量 | TensorRT FP16 + FP32 累加，CPU 往返 | TensorRT GPU I/O | 自有 CUDA CPU 往返 | PyTorch+Triton CPU 往返 |
| --- | ---: | ---: | ---: | ---: |
| 32 | 7,553 | 7,930 | 9,254 | 6,659 |
| 64 | 8,443 | 8,686 | 9,681 | 9,077 |
| 128 | 8,849 | 9,125 | 9,415 | 10,453 |
| 256 | 8,951 | 9,103 | 9,291 | 10,953 |

首次 batch 128 运行时，三套后端同时降至约 5,100–5,400 局面/秒，表中采用带 GPU 监控的复测结果。原始 `rayscan_fp16` 同窗 CPU 往返是 `8,675 / 9,057 / 9,956 / 10,176`，自有 CUDA 为 `9,545 / 9,374 / 9,313 / 9,300`，PyTorch+Triton 为 `6,357 / 7,696 / 9,994 / 10,901`。

单独运行各 TensorRT 计划得到下列吞吐：

| 固定权重图 | CPU 往返 32 / 64 / 128 / 256（局面/秒） | GPU I/O 32 / 64 / 128 / 256（局面/秒） | 冷构建（秒） |
| --- | ---: | ---: | ---: |
| `clean_fp16` | 7,573 / 7,964 / 8,493 / 8,553 | 8,016 / 7,960 / 8,641 / 8,725 | 46.9 |
| `rayscan_fp16` | 8,978 / 9,129 / 9,945 / 10,223 | 8,075 / 9,677 / 10,385 / 10,450 | 49.6 |
| `nodwconv_fp16` | 8,924 / 9,193 / 10,045 / 10,172 | 9,310 / 9,559 / 10,226 / 10,368 | 48.8 |
| 自定义 ray scan 插件 | 8,791 / 9,397 / 10,164 / 10,408 | 9,341 / 9,821 / 10,431 / 10,599 | 41.7 |
| `rayscan` 混合精度残差 | 8,712 / 9,215 / 10,020 / 10,062 | 9,235 / 9,544 / 10,112 / 10,290 | 59.3 |
| `clean` 混合精度残差 | 7,187 / 7,565 / 8,436 / 8,443 | 7,562 / 7,935 / 8,644 / 8,605 | 45.5 |
| `rayscan_fp16`，矩阵乘和卷积 FP32 累加 | 7,331 / 8,320 / 8,754 / 9,054 | 7,877 / 8,587 / 9,020 / 9,225 | 51.7 |

`rayscan_fp16` 启用 CUDA Graph 后，CPU 往返为 `8,842 / 9,313 / 10,037 / 10,179` 局面/秒，GPU I/O 为 `9,375 / 9,618 / 10,295 / 10,450` 局面/秒，batch 256 收益接近零。另用独立 C++ 程序复测 batch 256，普通提交 CPU 往返 **10,203 局面/秒**，与上述数值相差 0.2%。用默认构建优化级别 3 重测 `rayscan_fp16`，冷构建用 38.9 秒，CPU 往返为 `8,802 / 9,270 / 10,025 / 10,169` 局面/秒，仍有 32 个局面超容差。

逐层用 TensorRT profiler 计时并按 Engine Inspector 记录的 ONNX 节点归因：在 batch 256，`clean_fp16` 的四组 ray scan 占 **6.53 ms / 29.40 ms（22.2%）**（37 个有计时层）；并行前缀扫描将其降至 **1.56 ms / 24.57 ms（6.3%）**（20 层），其余大头为矩阵乘（6.41 ms）、融合 RoPE（3.05 ms）和布局变换等其余层（12.33 ms），八个深度卷积合计 0.48 ms（2.0%）。自定义 ray scan 插件（内部 FP32 累加）将扫描及其相邻融合层进一步降至 **0.78 ms**（3.2%），CPU 往返升至 10,408 局面/秒（+1.8%）。

### 6.2 512 局面精度

使用 `tests/native/inference.py` 的验收数据和门槛，将策略、局面价值、和棋概率逐项与 CPU float32 比较。PyTorch CUDA FP16 有 1 个局面超容差，候选引擎允许 3 个，且三项输出各自的 p50、p99、最大误差须在该基线的 1.5 倍以内。表中策略误差只取合法着法，非法着法按正式后端接口置为 `-inf`。

| 图 | 最大绝对误差（策略 / 价值 / 和棋） | 超容差局面 | 验收 |
| --- | ---: | ---: | --- |
| PyTorch CUDA FP16 | 0.2369 / 0.009395 / 0.008694 | 1 | 基线 |
| `clean_fp16` | 0.2363 / 0.01783 / 0.01067 | 22 | FAIL |
| `rayscan_fp16` | 0.2826 / 0.01549 / 0.01456 | 32 | FAIL |
| `nodwconv_fp16` | 0.2826 / 0.01549 / 0.01446 | 32 | FAIL |
| 自定义 ray scan 插件 | 0.2309 / 0.01272 / 0.009112 | 28 | FAIL |
| `rayscan` 混合精度残差 | 0.3977 / 0.01255 / 0.01445 | 41 | FAIL |
| `clean` 混合精度残差 | 0.5579 / 0.01266 / 0.01573 | 36 | FAIL |
| `rayscan_fp16`，矩阵乘和卷积 FP32 累加 | 0.1595 / 0.007132 / 0.005034 | 2 | **PASS** |

通过验收的图将 84 个 MatMul、7 个 Gemm 和 8 个 Conv 的输入提升到 FP32 累加再转回 FP16。四种批量分别跑完 512 个局面各有 2 个超容差，batch 128 的 `log_pi` p99 绝对误差从 0.1439 降到 0.07056，batch 256 分层耗时从 24.57 升到 27.64 ms（独立吞吐从 10,223 降到 9,054 局面/秒）。参考 [TensorRT 精度控制](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/inference-library/precision-control.html)。

### 6.3 换权重与分发

Refit 计划将 161 个模型张量标记为可换，图中常量保持固定。在同一引擎上交替加载原检查点和扰动检查点共 8 次，FP32 累加版完整运行时 refit API 加同步中位数 **351 ms**，计入读取本地 safetensors 与转换张量为 **365 ms**（314–401 ms），换回后 512 局面输出逐元素重现，batch 128 有 3 个超容差局面通过验收。

| FP32 累加版引擎 | 冷构建（秒） | 计划大小（原始 / zstd -9，MiB） |
| --- | ---: | ---: |
| 完整运行时，固定权重 | 51.7 | 20.30 / 10.53 |
| 完整运行时，refit | 48.4 | 21.94 / 10.57 |
| Lean 运行时，refit | 62.7 | 22.56 / 10.57 |

固定计划在新进程中加载至首次 CPU 输出用 0.73 秒。三种 FP32 累加计划在同一进程中交替执行 7 轮，完整 refit 对稳态吞吐的影响在 0.3% 以内，Lean 在 batch 64–256 与完整 refit 相差不到 0.3%：

| CPU 往返批量 | 固定计划（局面/秒） | 完整运行时 refit（局面/秒） | Lean refit（局面/秒） | 完整 refit 相对固定 | Lean refit 相对完整 refit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 7,707 | 7,701 | 7,607 | −0.27% | −1.22% |
| 64 | 8,388 | 8,388 | 8,406 | +0.02% | +0.22% |
| 128 | 8,868 | 8,887 | 8,909 | +0.28% | +0.12% |
| 256 | 8,965 | 8,999 | 9,016 | +0.17% | +0.20% |

| 运行库（Linux x86_64，CUDA 12） | zstd -9 压缩（MiB） | 解压（MiB） |
| --- | ---: | ---: |
| 完整运行时 `libnvinfer.so.11` | 236.25 | 639.65 |
| Lean 运行时 `libnvinfer_lean.so.11` | 17.13 | 105.81 |

独立 C++ 程序验证两套运行时均只额外加载对应的单个 `.so`；FP32 累加版 Lean 计划加运行库压缩后合计约 27.70 MiB，batch 32/64/128/256 超容差局面数为 1/1/3/1 均通过验收，独立进程单次 refit API 耗时为完整运行时 846 ms、Lean 881 ms。完整构建 wheel 为 4.09 GiB，Lean wheel 为 44.34 MiB。参考 [引擎兼容性](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/inference-library/engine-compatibility.html) · [最低驱动](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/installing-tensorrt/prerequisites.html) · [静态库变更](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/getting-started/release-notes-11/11.0.0.html)。

---

## 7. 原型代码归档说明

Rust `ort` crate（`load-dynamic`，支持 `ort-cuda` / `ort-webgpu` 双 feature，热换 safetensors 权重）原型实现不并入 `main`，避免在采用自有 CUDA 的主干中保留未维护依赖与过期接口代码。若后续面向 AMD / Intel 显卡启动 WebGPU 后端，应直接基于本报告验证的 **Px0 风格手写静态图 + `raw` 输出 + FP32 + 关 Graph Capture** 方案构建，不再沿用 `torch.onnx.export` 路线。
