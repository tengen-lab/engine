# 安装和发布客户端

## 在工作节点安装

支持采用 glibc 2.17 或更新版本的 Linux x86_64 和 WSL2。发布后，在终端把 YOUR_HUB 换成训练服务的地址。需要 POSIX shell、curl 或 wget、sha256sum 和 CA 证书。安装使用当前用户的目录。

```sh
curl -fsSL https://tengen.atoma.one/install.sh | sh
```

首个计划公开的版本为 v2，v1 保留为草稿。安装脚本校验该版客户端的 SHA-256，再用客户端内置的 Ed25519 公钥核对版本清单。安装完成后登录并领取任务。`~/.local/bin` 需要在 PATH 中。

```sh
tengen login --hub YOUR_HUB
tengen join
```

- **原生下棋节点**使用主机 NVIDIA 驱动运行象棋 u_dw_ray 网络。客户端从权重头读取结构，支持 XQ_b3c320、XQ_b4c384 和 XQ_b6c512。
- **学习和评测节点**运行 `tengen setup --with-learner` 安装 Python 环境。驱动报告支持 CUDA 12.4 或更高时用 cu124，11.8 至 12.3 用 cu118。运行包固定 CPython 3.12.13、PyTorch 2.6.0 及 NumPy 2.2.6。客户端附带 uv，将 Python、依赖缓存和引擎装入 `~/.local/share/tengen`。CPU 安装预留 2 GiB，CUDA 预留 12 GiB，另计压缩包解包空间。
- **CPU 节点**可用 `tengen setup --with-learner --device cpu` 和 `tengen join --device cpu`。`tengen join --driver rust-rollout` 可直接运行基础对局。外部评测程序和权重由有评测权限的节点按 README 配置。
- **安装目录和镜像**可分别通过 `TENGEN_HOME`、`TENGEN_BIN_DIR` 和 `TENGEN_RELEASE_BASE` 指定。发布镜像使用与 GitHub Releases 相同的路径结构，提供 `latest/download/latest.json` 和 `download/v<版本>/<附件名>`。客户端、引擎、签名清单、CPython 先从天元发布站取，失败后再试对应的 GitHub Release。Hub 返回 426 后，主站若仍提供正在运行的版本，也会查备用站。显式设置 TENGEN_RELEASE_BASE 时只使用该地址。网络请求支持 HTTP_PROXY、HTTPS_PROXY 和 NO_PROXY。引导脚本用 getconf 检查 glibc 版本。
- **开发检出**可通过 `--engine-dir` 和 `--python` 指定代码及解释器。发布包里的 ENGINE_COMMIT 标记了引擎来源，原生规则扩展采用 Python 3.11 起的稳定 ABI，构建目标是 manylinux2014。
- **更新与修复**在启动、每天一次的任务间隙和 Hub 返回 426 时检查发布版本。学习会话平时等续训存档发布后再切换。客户端核对签名、大小、指纹及引擎提交，在独立目录完成自检后原子切换 current，previous 指向上一版。仍有进程使用的目录保留到后续清理。更新失败时继续使用可用的安装；Hub 已拒绝该版时会报告原因及修复方法。手动执行 `tengen setup` 可重新安装。安装中断后，下次在更新锁内清理未完成的候选目录。

### 首次下载和 CUDA 自检

CPython 3.12.13 的 Linux x86_64 压缩包与客户端同版发布。uv 从安装器已核对的本地归档安装解释器。压缩包按固定 SHA-256 缓存，每次使用前核对大小和指纹，损坏后重新下载。每个候选版本从归档单独安装解释器，已有进程继续使用自己的版本。CPU、cu118 和 cu124 的依赖均由 uv 按锁文件执行 `pip sync --require-hashes`。以下是为 Linux CPython 3.12 选定的实际文件大小。发布清单中的客户端与引擎大小另计，安装时会打印冷安装合计；抽样、网络重试和 TLS 流量另计。

| 环境 | 轮子数 | 全部轮子（字节） | 含 CPython（字节） |
|---|---:|---:|---:|
| CPU | 11 | 205,519,565 | 239,665,484 |
| cu118 | 24 | 3,035,398,588 | 3,069,544,507 |
| cu124 | 26 | 3,159,932,258 | 3,194,078,177 |

自动模式分别对 PyPI 和 PyTorch 测速。每个候选的采样用时最多 2 秒，从标准索引找到锁定的大轮子后请求前 1 MiB。首包延迟、吞吐和预计时间按组打印。PyPI 候选为清华、阿里云、南大和官方；PyTorch 候选为南大和官方，阿里云的 cu124 目录能下载轮子，但 `/cu124/torch/` 返回 404。配置中排除了这个平铺目录。uv 负责下载进度、缓存和重用。仅当整次同步失败时，才改用下一组索引重试一次。用 `TENGEN_MIRROR=cn` 或 `global` 强制选择一组；单独设置 PIP_INDEX_URL 或 UV_DEFAULT_INDEX 会固定常规包来源，PyTorch 仍选择对应 CPU 或 CUDA 的专用索引。显式设置 UV_INDEX 或 PIP_EXTRA_INDEX_URL 时使用指定的附加索引。

CUDA 环境随附 Zig 0.13.0 及其 Linux 编译目标所需的头文件和链接器，下载 80,896,325 字节。0.14.1 也通过了真实 Triton 启动器链接检查。0.14.1 和 0.15.2 的同平台轮子分别为 83,184,072、93,508,126 字节。TinyCC 只编译 C，无法提供这里同时配置的 C++ 编译器和完整目标工具链。CPU 环境省去 Zig、Triton 和 NVIDIA 依赖，三个环境均未包含 torchvision。

安装版通过自身的 Python 启动脚本设置 CC、CXX，将 Zig、Triton、TorchInductor 和临时文件放在安装目录内。开发检出沿用用户环境。安装或诊断 CUDA 版 PyTorch 环境会在新编译缓存中执行一个 Triton 核和一次 `torch.compile`，比对实际输出。纯原生客户端的 `tengen doctor` 直接检查 NVIDIA 驱动和原生 CUDA 内核。首次登录前，`doctor` 会提示配置 Hub。安装器按 CUDA 驱动 API 版本选择 PyTorch 运行时，设备编号遵循 `CUDA_VISIBLE_DEVICES`。RTX 50 系（Blackwell）可以运行原生自对弈，当前锁定的 PyTorch 2.6.0 不支持在这些 GPU 上训练。安装器会在下载运行环境前报告这一限制。

运行需要 NVIDIA 驱动提供的 `libcuda.so.1`；安装器将其链接到私有驱动目录，Triton 可直接定位它。PyTorch 的本地扩展还需要兼容的 glibc、libstdc++ 和 libgcc，libgomp 位于 PyTorch 轮子内，ptxas 位于 Triton 轮子内。安装路径必须允许执行文件。系统 /tmp 可以挂载为 noexec。命令行引导需要 POSIX shell、curl 或 wget 和 sha256sum。发布包通过 ENGINE_COMMIT 识别引擎版本。需用外部评测引擎的节点另按 README 安装对应引擎。

无显卡 Ubuntu 验收先确认 PATH 中没有 cc、gcc、clang、ld。Triton 3.2.0 的轮子含头文件和 libdevice，没有 libcuda 链接桩。测试从固定 SHA-256 的 NVIDIA cuda-driver-dev 包提取真实链接桩，用随附的 Zig 编译 Triton 实际生成的 C 启动器，并检查生成共享库的 CUDA 链接依赖。桩只用于测试，工作节点始终加载真实驱动。

## 维护者发布

分发版本采用语义化版本 `vMAJOR.MINOR.PATCH`（例如 `v0.17.0`、`v1.0.0`），并向后兼容历史正整数标签（`v1`–`v16`）。清单中的 `release` 字段保持单调递增正整数：历史版本为其数值本身，语义化版本映射为 `1_000_000_000 + MAJOR * 1_000_000 + MINOR * 1_000 + PATCH` 并附带 `version` 字段，用于降级保护与 426 升级比较。训练协议版本由 `hub_client_version` 单独定义。仓库名集中在 `release/repository`，Ed25519 发布公钥在 `release/public-key`，FIPS 204 ML-DSA-65 发布公钥在 `release/mldsa65-public-key`。签名覆盖 manifest.json 的原始字节，包括发布版本、协议版本、引擎提交、平台、客户端、引擎及 CPython 附件的名称、大小和 SHA-256。`latest.json` 包含清单（`manifest`）、Ed25519 签名（`signature`），以及在配置 ML-DSA-65 公钥后强制附带的 ML-DSA-65 签名（`mldsa65_signature`），均为标准 Base64；客户端内嵌 ML-DSA-65 公钥后强制要求两把签名同时通过。

发布前的检查分在三个工作流里，打标签时不重复已经通过的工作：

- **Workspace tests**（`test.yml`）：每次推送到 main 都运行，见 [testing.md](testing.md)。
- **Release candidate**（`candidate.yml`）：每次推送到 main 都用内存临时密钥构建两个测试版本并签名，再在四个并行任务里做下面的容器验收；同时按 `release/next_versions.py` 推测的下一个版本号（上一个正整数加一，或语义化版本的补丁、次版本、主版本加一）预先构建正式附件。改动发布相关文件的 PR 运行同样的验收，只预构建第一个推测版本，并按打标签时的步骤核对、采用这份预构建，同时用 PR 基准提交演练对检查结果的查询。每晚定时任务按改动前的完整流程从零执行：全新容器测试、无缓存构建、两次测试构建与正式构建核对同一引擎指纹、四项容器验收。
- **Build, sign and publish release**（`release.yml`）：推送形如 `v0.17.0`（或兼容过渡期正整数 `v16`）的标签时触发一条龙发布。标签必须打在已推送到 main 的提交上：
  1. `build`（无密钥）：等待该提交由推送触发的 `test.yml` 与 `candidate.yml` 通过（失败、取消或不存在都会中止）；优先通过 `release/check_prebuilt.py` 复用预构建正式附件，否则用构建缓存现场构建；随后核对正式引擎包与验收测试过的引擎包 SHA-256 相同，并并发在 Ubuntu 22.04、Debian 12、Rocky 9 上运行正式客户端自检。
  2. `publish`（GitHub 环境 `release-signing`，仅允许 `v*` 标签，持有 `RELEASE_SIGNING_KEY` 与仅限 `tengen-releases` 单桶的 R2 凭据）：通过管道把 Ed25519 私钥喂给 `release/sign.py` 生成 `latest.json`（同时接受原始 PEM 与 Base64 编码 PEM），重算 `SHA256SUMS`，用 `release/verify_published.py` 对照标签源码端到端验签并逐字节核对清单和 `install.sh`，然后**并发**执行两路发布——一路发布公开的 GitHub Release，一路通过 `release/sync_site.py` 并发上传到不可变版本路径 `v<版本>/`、并发从 `https://tengen.atoma.one` 回读校验 SHA-256、切换站点 `latest` 并等待生效。
- **Sync release site**（`site.yml`）：手动兜底与回滚入口（`workflow_dispatch`，使用仅含 R2 凭据、不含私钥的 `release-site` 环境，指定已公开标签和是否切换 `latest`），用于补同步 R2 或紧急把 `latest` 切回旧版本；PR 改动发布同步脚本时只下载最新已公开版本演练 `release/verify_published.py`，不上传。

`release/build.sh` 在 manylinux2014 构建 GNU 客户端和 abi3 引擎包。设置 `TENGEN_BUILD_CACHE` 时保留 Rust 工具链、依赖、编译目录、pip 缓存和固定下载；源码的修改时间每次重置为当前时间，所以本仓库的包总是重新编译，只有锁定的第三方依赖来自缓存。构建用 objdump 检查动态库及 glibc 符号版本上限 2.17。TLS 使用 rustls。Ubuntu 22.04、Debian 12、Rocky 9 各用普通用户完成登录、随机走子、从 `v1` 到 `v0.2.0` 的 426 跨格式更新、损坏回退和缺少驱动提示检查。Ubuntu 另跑一次真实 PyTorch 学习和外部编译器检查。验收日志记录从安装到首次领任务和完成首盘的时间、外网接收字节及本地发布镜像字节。验收签名使用内存中生成的临时密钥。

如遇 GitHub Actions 凭据不可用等应急场景，仍可从草稿下载六个未签名附件，在本机用 `release/publish.sh` 离线签名并公开：

```sh
gh release download "v$VERSION" --repo "$(cat release/repository)" --dir "$REVIEWED"
(cd "$REVIEWED" && sha256sum -c SHA256SUMS)
# 将密钥管理器输出的原始 PEM 或 Base64 PEM 直接通过 stdin 传入。
read_release_key | bash release/publish.sh "$VERSION" "$REVIEWED"
```

独立签名可以使用 `python3 release/sign.py manifest.json`，从标准输入读取相同格式的密钥。

在有 Docker 的 Linux 机器上也可以复跑完整验收。输出目录使用绝对路径。

```sh
bash release/test.sh
bash release/build.sh "$VERSION" "$OUT"
python3 release/acceptance.py "$OUT"
```

`acceptance.py` 也可以分步运行：`--fixtures DIR --build-only` 只构建并签名两个测试版本，`--fixtures DIR --system ubuntu` 只跑一种系统，`"$OUT" --fixtures DIR --official-only` 只核对正式附件。

本机已用临时签名验证错误签名、损坏文件和 426 更新。v2 的正式草稿、三种发行版容器验收及主站分发以 v2 标签工作流和维护者签发结果为准。

### GNU 客户端的跨发行版实测

同一份 GNU 候选二进制使用 `cargo zigbuild --target x86_64-unknown-linux-gnu.2.17` 构建。GNU objdump 检出的最高符号版本为 GLIBC_2.17，动态依赖为 ld-linux-x86-64、libc、libdl、libm 和 libpthread。

在普通 Linux 用户权限下，以 PRoot 运行三个固定的官方镜像根文件系统。Ubuntu 22.04 使用 glibc 2.35，Debian 12 使用 2.36，Rocky 9 使用 2.34。每套系统都安装并验证签名，登录测试 Hub，使用随机走子驱动完成四份租约。错误签名和损坏的客户端均被拒绝，原版本继续工作。收到 426 后切换到新版本，用第 2 轮权重完成 27 盘。三个环境手动选择 CUDA 时均提示检查 NVIDIA 驱动或使用 CPU。标签工作流另在 Docker 中执行同一组三系统验收，并覆盖受限磁盘及 Ubuntu 的 PyTorch 路径。

### 无系统编译器的显卡机实测

在 2080 Ti 上使用全新的 HOME、uv 缓存和安装目录，PATH 中移除了 gcc、cc、clang、C++ 编译器和 ld。该次测试使用切换到 GNU 目标前的静态客户端，引擎和 CPython 由本地签名测试镜像提供。轮子从真实公网索引下载，两组均选中了南大。cu124 安装从引导到运行完两个真实 CUDA 编译检查共 77.80 秒，占用 5.6 GiB。该次候选客户端和引擎合计 78,272,452 字节，全部必需文件共 3,272,350,629 字节。正式附件大小以发布清单为准。

同一安装用 `tengen join --once` 完成黑白棋 8×8 mini 三份连续租约。初始化首轮 84.17 秒，自对弈 30.51 秒，实际下完 19 盘、1,613 次评估，提交 221 行；第 2 轮学习 21.68 秒，棋谱通过校验，训练 512 个根样本。三个数字均包含客户端启动、签名检查和交单。另在空编译缓存下单独运行 doctor，11 秒内完成两个编译和计算检查。进程映射确认 glibc、libstdc++、libgcc_s、libcuda 来自主机，libgomp 来自 PyTorch。
