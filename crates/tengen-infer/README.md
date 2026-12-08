# 原生多棋种推理

`open(Backend::Cuda, device, weights)` 读取一份 BF16 safetensors 权重，通过 Linux NVIDIA 驱动加载随程序编入的 PTX。`device` 按进程可见的 CUDA 设备编号。下棋程序只需驱动。CPU 参考前向使用 Rust 的 float32 矩阵乘，支持按 PyTorch autocast 的运算位置加入 float16 或 bfloat16 舍入，供设备自查标定。

当前原生支持两个棋种：
- `xiangqi`：输入为 90 格棋子编号（0..15）与 2,062 个动作的合法掩码，`move_table` 策略头；`XQ_b4c384`、`XQ_b6c512` 共用同一套核。
- `gomoku15_multirule`：输入为 225 格棋子与规则编码（`base + 3 * rule_mode`，`rule_mode ∈ 0..4` 对应无禁/标准/连珠黑/连珠白）与 225 个落子合法掩码，`rule_cls_emb` 条件注入 CLS token，`place` 策略头与长序列 `tiled_attention_256` 核；`GM15_b3c320`、`GM15_b4c384`、`GM15_b6c512` 共用同一套核。

输出是给定温度下的合法动作对数概率、行棋方价值和和棋概率。非法动作返回负无穷。每份权重的 `config` 决定通道数、层数、注意力头和前馈层宽度。客户端根据张量形状校验网络。

同一规格在 `load` 时读取新张量，更新位置编码与旋转角度，上传权重后切换到新版本。失败会保留原权重。改变层数或宽度时，发布包含新规格的权重并重新 `open`。新增算子时发布包含该算子和参考实现的新客户端。

## 权重声明

首次加载和换权重都按下表检查。正式权重包含完整的训练配置；可选构造参数缺省时采用训练侧的默认行为。文件中出现非有限 BF16 权重，或线性层参数转为实际使用的 float16 后溢出，错误会指出张量名，并保留当前模型。

| 配置字段 | 支持的值或约束 |
|---|---|
| `game`、`arch` | `xiangqi` 或 `gomoku15_multirule`；`u_dw_ray` |
| `pos_mode`、`stem_mode` | `edge_dist`、`none` |
| `cond_mode`、`cond_norm` | `sc_ada`、`false`。`cond_start_layer` 决定从哪个外层块开始使用条件调制。 |
| `value_bins`、`loop_mid_iters` | `3`、`1` |
| `agg_mode`、`geom_mode` | `softmax`、`rope_2d` |
| `use_cls_pool`、`slot2_full_tokens` | `true`、`false` |
| `slot2`、`static_decay`、`inner_v_dwconv` | `ray`、`false`、`true` |
| `action_mode`、`rule_cond_modes` | `xiangqi` 为 `move_table` 且规则条件数为 0 或 1；`gomoku15_multirule` 为 `place` 且规则条件数为 4（附 `rule_cls_emb.weight` `[4, d_model]`）。 |
| `d_outer_override`、`n_heads_override` | 显式声明时分别等于 `d_model`、`n_heads`。 |
| `n_registers` | 显式声明时等于 `registers` 张量中的注册标记数，最多 16 个。 |
| `n_outer_override`、`depth` | 每个外层块含三个内层块，`depth = 3 × n_outer_override`。 |
| `d_model`、`d_inner_override`、`ffn_hidden_override`、`n_heads`、`edge_dist_k` | 按声明的维度核对权重形状；CUDA 的每个注意力头宽 32。 |

学习率、搜索参数、训练辅助头和初始化方式不影响此处输出的策略与 WDL。权重轮换只比较决定前向计算的配置和张量。

## 设备与构建

PTX 7.8 由 CUDA 11.8 生成。Linux 驱动要求 520.61.05 或更新，RTX 50 系列要求 R570 或更新。WSL2 使用 Windows 主机上的 NVIDIA 驱动。`probe` 在领单前让驱动加载公共 PTX 和所选显卡使用的矩阵乘模块，并解析实际运行需要的核入口。SM 6.0 起可用平铺矩阵乘，SM 7.5 起使用张量核心。象棋与五子棋的注意力头宽度均为 32（序列长度 ≤ 112 走 `tiled_attention_full` / `tiled_attention`，113..=256 走 `tiled_attention_256`）。PTX 的跨代装载依据是 CUDA 驱动的向前兼容机制。[CUDA 11.8 发布说明](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-toolkit-release-notes/index.html) · [NVIDIA Turing 兼容性说明](https://docs.nvidia.com/cuda/archive/12.3.0/turing-compatibility-guide/index.html) · [RTX 50 系列驱动](https://www.nvidia.com/en-us/drivers/details/240524/) · [CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

常规 Rust 构建直接使用仓库中的 PTX。修改核后，在有 Python 3 和 pip 的 Linux x86_64 开发机上，从仓库根目录运行以下命令。脚本在临时目录安装固定版本的 NVRTC、CUDA 头文件与 CUTLASS，编译三个模块后清理工具。构建机可以没有显卡。

```sh
crates/tengen-infer/kernels/regenerate.sh
git diff --exit-code -- 'crates/tengen-infer/kernels/*.ptx'
```

脚本使用 NVRTC、CUDA Runtime 和 NVCC 头文件 11.8.89、CCCL 11.8.89.post1、CUTLASS 3.5.1.0。普通 Rust 构建和发布客户端无需这些开发工具。指定开发环境时可以设置 `PYTHON`，选择 PyPI 镜像可以设置 `PIP_INDEX_URL`。

矩阵乘实例化 NVIDIA CUTLASS 的 Turing 模板。源码和生成模块保留 BSD-3-Clause 许可。搜索方攒齐一批局面后调用推理，接口与 Lc0 的批量计算方式相近。KataGo 的 CUDA 实现也按设备能力选择注意力路径。[CUTLASS 3.5.1](https://github.com/NVIDIA/cutlass/tree/v3.5.1) · [KataGo CUDA 后端](https://github.com/lightvector/KataGo/blob/master/cpp/neuralnet/cudabackend.cpp) · [Lc0 批量计算接口](https://github.com/LeelaChessZero/lc0/blob/master/src/neural/network.h)

## 推理对照

`cargo run --release -p tengen-infer --example infer -- --help` 列出对照工具参数。工具按输入文件的逐行温度运行，按原序输出小端 float32 文件。基准模式另外报告冷加载和首次返回的时间、每个批量的吞吐及进程显存。

选型对照使用 PyTorch 2.6 导出独立于权重的完整 ONNX 图。B4 为 1,001,478 字节，有 161 个独立权重输入，B6 为 1,467,234 字节，有 235 个权重输入。ONNX Runtime CPU 在一个会话内验过两组不同权重。B4 实训权重的四个规则局面、温度 1 和 0.5 上，策略相对 PyTorch CPU float32 的最大绝对误差为 0.000021。B6 的此项测试使用初始化权重及其扰动。

Linux x86_64 的 onnxruntime-webgpu 1.27.0 下载包为 25.2 MB。onnxruntime-gpu 1.20.2 下载包为 291.5 MB，解压后的 CUDA 执行库约 733 MiB。其动态链接表直接要求 cuBLAS、cuDNN 9、cuFFT、cuRAND 和 NVRTC。所测试的官方 CUDA 包必须提供 cuDNN。[ONNX Runtime CUDA 依赖说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

### RTX 2080 Ti 实测

XQ_b4c384 使用同一份 BF16 权重和合法局面。GPU 由测试独占，原生程序与 PyTorch 2.6、Triton 3.2 编译版交替运行，输入和三项输出均经过主机内存。表中吞吐是每秒评估的局面数，比值取每组配对测速比的中位数。

| 每批局面数 | 原生 | PyTorch | 比值 |
|---:|---:|---:|---:|
| 32 | 8,790 | 6,242 | 1.459 |
| 64 | 9,676 | 7,961 | 1.218 |
| 128 | 9,530 | 9,943 | 0.960 |
| 256 | 9,452 | 10,942 | 0.864 |

固定的 512 个真实局面包含不同温度。原生客户端保持全部非法着法为负无穷，按学习端现有公式逐行比较，超限 0 行。相对 PyTorch CPU float32，合法动作对数概率、价值和和棋概率的最大绝对误差分别为 0.113905、0.006484、0.002478，是同权重 PyTorch CUDA 对照误差的 0.481、0.690、0.285 倍。相同输入在前一版超限的四行均已通过。以原生 CPU 的 float32 与 float16 输出每四行独立标定时，512 行中有 1 行超限，第 291 行的合法着对数概率误差为 0.03481，该组容差为 0.02172。

在 256 个另行生成的合法局面上，独立 Rust CPU float32 与 PyTorch CPU float32 的上述三项最大误差分别为 0.0000201、0.00000491 和 0.00000291。B6 另外以非零合成权重和混合温度核验完整前向。设备实测限于 2080 Ti；SM 6.1、7.5、8.6、8.9、12.0 已做离线汇编检查。

价值头保留 float32 累加结果后，四档实测换权重为 0.148–0.167 秒。

在审查前的推理版本上，同一进程在批量 256 下连续运行 300.024 秒，共完成 10,459 批，轮换权重 60 次。三份权重分别是实训权重和两份只改变胜局偏置的对照，程序逐次核对输出与相应版本一致。每次切换完成后的进程显存均为 432 MiB，另行采样观测到换权期间最高 474 MiB。
