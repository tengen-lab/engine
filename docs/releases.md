# 安装和发布客户端

## 在工作节点安装

支持 Linux x86_64 和 WSL2。发布后，在终端把 YOUR_HUB 换成训练服务的地址。需要 POSIX shell、curl 或 wget、sha256sum 和 CA 证书。安装使用当前用户的目录。

```sh
curl -fsSL https://github.com/tengen-lab/engine/releases/latest/download/install.sh | sh -s -- --hub YOUR_HUB
```

安装脚本校验该版客户端的 SHA-256，再用客户端内置的 Ed25519 公钥核对版本清单。登录后第一次 join 自动准备引擎、自检并领任务。如果只安装程序，去掉 `-s -- --hub YOUR_HUB`，然后运行以下命令。`~/.local/bin` 需要在 PATH 中。

```sh
tengen login --hub YOUR_HUB
tengen setup
tengen doctor
tengen join
```

- **NVIDIA 节点**只需主机驱动。驱动报告支持 CUDA 12.4 或更高时用 cu124，11.8 至 12.3 用 cu118。运行包固定 CPython 3.12.13、PyTorch 2.6.0 及 NumPy 2.2.6。客户端附带 uv，将 Python、依赖缓存和引擎装入 `~/.local/share/tengen`。CPU 安装预留 2 GiB，CUDA 预留 12 GiB，另计压缩包解包空间。
- **CPU 节点**可用 `tengen setup --device cpu` 和 `tengen join --device cpu`。PyTorch 任务需要 glibc 系统。静态 musl 客户端可在 Alpine 上用 `tengen join --driver rust-rollout` 运行基础对局。外部评测程序和权重由有评测权限的节点按 README 配置。
- **安装目录和镜像**可分别通过 `TENGEN_HOME`、`TENGEN_BIN_DIR` 和 `TENGEN_RELEASE_BASE` 指定。发布镜像使用与 GitHub Releases 相同的路径结构，提供 `latest/download/latest.json` 和 `download/v<版本>/<附件名>`。Python 安装沿用 PIP_INDEX_URL、PIP_EXTRA_INDEX_URL 与 uv 的索引配置，网络请求支持 HTTP_PROXY、HTTPS_PROXY 和 NO_PROXY。引导脚本应来自可信发布地址。
- **开发检出**可通过 `--engine-dir` 和 `--python` 指定代码及解释器。发布包里的 ENGINE_COMMIT 标记了引擎来源，原生规则扩展采用 Python 3.11 起的稳定 ABI，构建目标是 manylinux2014。
- **更新与修复**在启动、每天一次的任务间隙和 Hub 返回 426 时检查发布版本。学习会话平时等续训存档发布后再切换。客户端核对签名、大小、指纹及引擎提交，在独立目录完成自检后原子切换 current，previous 指向上一版。仍有进程使用的目录保留到后续清理。更新失败时继续使用可用的安装；Hub 已拒绝该版时会报告原因及修复方法。手动执行 `tengen setup` 可重新安装。

## 维护者发布

分发版本为单调递增的正整数，标签为 `v<版本>`。训练协议版本由 `hub_client_version` 单独定义。仓库名集中在 `release/repository`，发布公钥在 `release/public-key`。签名覆盖 manifest.json 的原始字节，包括发布版本、协议版本、引擎提交、平台、两个附件的名称、大小和 SHA-256。latest.json 包含清单与签名，两者均为标准 Base64。

向 `tengen-lab/engine` 推送形如 `v1` 的正整数版本标签时触发 Build and verify release。GitHub Actions 在 Linux 容器执行工作区测试，构建静态 rustls 客户端、abi3 引擎包和安装脚本。干净 Ubuntu 使用真实 PyTorch，Alpine 使用同一款 musl 客户端的 rust-rollout。两组均以非 root 用户登录本地测试 Hub，完成棋局，验证 426 更新、签名错误、文件损坏和磁盘不足时保留原版本。验收日志记录从安装到首次领任务和完成首盘的时间、外网接收字节及本地发布镜像字节。验收签名使用内存中生成的临时密钥。引擎包在正式构建和两次验收构建间核对同一 SHA-256，正式客户端也要在两个系统执行版本自检。

通过后，工作流创建草稿并附上 install.sh、tengen-x86_64-unknown-linux-musl、engine-<版本>.tar.zst、manifest.json 和 SHA256SUMS。维护者先下载草稿并核对本地检出的标签提交。下例中的已审目录必须保存全部五个文件。签发需要 gh、Python 3.11 或更高版本及支持 Ed25519 的 OpenSSL。

```sh
gh release download "v$VERSION" --repo "$(cat release/repository)" --dir "$REVIEWED"
(cd "$REVIEWED" && sha256sum -c SHA256SUMS)
# 将密钥管理器输出的 Base64 PEM 直接通过 stdin 传入。
read_release_key | bash release/publish.sh "$VERSION" "$REVIEWED"
```

其中 read_release_key 代表维护者读取发布密钥的命令。脚本重新下载并逐文件比对草稿，核对清单提交、文件大小、指纹和公钥。随后以签好的 latest.json 替换草稿清单，更新 SHA256SUMS 的文件列表，再公开含五个附件的版本。私钥的内容只经过本机管道和内存。独立签名可以使用 `python3 release/sign.py manifest.json`，从标准输入读取相同格式的密钥。

在有 Docker 的 Linux 机器上也可以复跑完整验收。输出目录使用绝对路径。

```sh
bash release/test.sh
bash release/build.sh "$VERSION" "$OUT"
python3 release/acceptance.py "$OUT"
```

本次交付已在 Mac 用临时密钥验证两版客户端的签名安装、升级、回退和含 3 盘完局的 PyTorch CPU 任务。真实 GitHub Actions 上的 Linux 构建、干净 Ubuntu 和 Alpine 验收、首次安装下载量与用时、草稿附件上传，均待首次推送发布标签时验证。正式签名和公开 Release 由维护者在草稿核对后执行。
