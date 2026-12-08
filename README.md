# tengen/engine

天元实验室主力统一训练、自对弈搜索与外部评测引擎仓库。

## 模块结构

- `rust_core/`：Rust PyO3 高性能棋盘状态与搜索核心（编译后产出 `pgrm_core`）
- `minimax_flow/`：统一多棋种神经网络底座（`Clean U_ray2` + `纯 6B` Gumbel 搜索/训练、`arena.py`、`idea30_kit.py`、外部引擎对接 `katago_gtp.py` / `gomoku_external.py` / `xiangqi_external.py` 以及分布解耦模块 `distributed.py`）
- `scripts/`：缩放训练/评测入口、旁路评测守护进程与跨机/本地 Actor Worker
- `data/`：各棋种冻结开局库与官方规则用例

## 三角色解耦流水线（Actor – Learner – Evaluator）

- **单卡独立模式**（不传 `--actor-spool-dir`）：自对弈与训练单进程轮流独占 GPU（保留 CUDA Graph 满利用率）。
- **旁路评测守护进程**（`scripts/run_evaluator_daemon.py`）：独立监听里程碑权重 `_e{M}.pt` 并执行天梯与外部引擎对局，训练卡零停顿直冲 16M。
- **跨卡 Actor–Learner 协同**（`--actor-spool-dir` + `scripts/run_actor_worker.py` + `scripts/colab_actor_bridge.py`）：多张 GPU（含可抢占 Colab 卡）并行产棋谱回传，Learner 在每轮开头按严格回放比锁死消费、本地兜底补齐余量。

## 安装发布版

使用 glibc 2.17 或更新版本的 Linux x86_64 和 WSL2 用户可在发布后用以下命令安装、登录并领取任务。把 YOUR_HUB 换成训练服务的地址。

```sh
curl -fsSL https://tengen.atoma.one/install.sh | sh
tengen login --hub YOUR_HUB
tengen join
```

程序装到当前用户的 `~/.local/bin`。`tengen join` 默认使用 `--driver auto`，支持的 GPU 可直接领取象棋和五子棋（`gomoku15_multirule`）的原生自对弈任务，纯原生节点只需显卡驱动。已装 Python 引擎的机器也可领取其他棋种、学习与评测任务（其中象棋纯内战天梯及象棋/五子棋预算探针同样走原生 CUDA 加速，五子棋对 Rapfi、象棋对 Pikafish、9 路围棋对 KataGo 走外部引擎评测），具体取决于账号权限。训练线换用原生端尚不支持的网络时，已装训练环境的客户端会改用 Python 下棋。纯原生客户端交回这份任务，继续领取其他训练线，重启后重新检查网络。学习机和评测机用 `tengen setup --with-learner` 安装托管环境，也可以用 `--engine-dir` 和 `--python` 指定现有环境。系统要求、镜像、修复及离线签名见[安装与发布](docs/releases.md)。原生数值与棋谱的复测方法见[原生客户端验收](docs/native-acceptance.md)。

## Hub 分布式任务

客户端 `tengen` 从 Hub 领取自对弈、学习、评测与评测校验任务。Rust 二进制和 Python 仓库使用同一个 `hub_client_version`，升级后需重新编译。分片字段、统计证据和结论见 [Hub 数据校验](docs/hub-data-verification.md)。

- **训练配置**：一律是 scale 脚本 `--continual` 的配置，两边共用 `train_cfg_from_args`。`run.target_rounds` 只是停止点，0 表示一直训，不影响任何超参。`config_overrides` 只接受 `run_hub_task.py` 里列出的键，其他键直接报错。
- **自对弈**使用 schema 3 传完局棋谱和稀疏搜索树。Hub 根据节点速度派发约 90 秒的预算。每份分片从新开局下到终局，只用一轮权重，最多含 65,536 个完整搜索根。原生端在 CPU 上并行推进多盘搜索，将待评估局面合批送入显卡。RGSC 开局池按训练线和 epoch 存在进程内。学习节点按每手的权重重放、抽检、重建训练行，按完局计贡献。重复棋只收一次。[KataGo 批推理实现参考](https://github.com/lightvector/KataGo/blob/master/cpp/neuralnet/nneval.cpp)
- **文件传输**：任务做完后先向 Hub 报大小和 SHA-256，领到短期链接再上传。学习机以 safetensors 发布对弈权重，Python 引擎也可读取历史 `.pt` 权重。分片、对弈权重、续训存档由 Rust 客户端用 zstd 压缩，报告保留原始 JSON。第 1 轮、轮次为 16 的倍数和里程碑轮均上传存档。如果派发学习任务时距上份已确认存档已满 10 分钟，也在该轮结束时上传。其余轮次在同一 Python 进程的学习会话里直接推进。任务目录用完即删，下载缓存最多占 20 GB。内容和指纹不符的分片会单独剔除，不让整轮失败。
- **学习额度**由 Hub 按核准的新根局面发放。首轮发布初始权重；以后默认每个新局面发 4 条训练额度，每轮最多学 65,536 条。学习机不补棋，过剩的合格局面全部进入回放缓冲区。
- **评测**：里程碑与同一训练线最近十份可用权重对弈。五子棋另对 Rapfi，9 路围棋另对 KataGo，象棋首个里程碑对 Pikafish。开局库、搜索预算和外部档位见 `data/external_eval_ladder.json`。黑白棋与未训练网络对局来验证流程。

客户端交付时可直接领取下一份任务。租约有效十分钟，每两分钟续约。执行期间收到取消会停止任务。交单后以 Hub 的交付响应为准，即使心跳先返回取消，客户端也会接着执行响应里的下一份任务。空闲时按 Hub 给出的时间等待，原因变化时打印一次。

自对弈遥测中的 `avg_batch_size` 表示每轮仍在下的盘数，`avg_inference_batch` 表示每次送入推理器的真实局面数，不计补齐。`inference` 是原生推理调用的累计耗时，包含在 `run` 内。原生端的 `gpu_peak_bytes` 取本进程显存采样峰值，GPU 利用率取整卡采样。任务耗时、设备采样和学习数据可从 Hub 导为 JSON 或 CSV。客户端工作目录的 `logs/tasks.jsonl` 按租约保存结果，`logs/worker.log` 保存运行日志。

版本 5 的学习节点和导入工具都能读取旧的稠密存档和新的紧凑存档，上传时使用紧凑格式。版本 4 无法恢复新格式，上线前需升级学习节点并将 Hub 的最低客户端版本设为 5。[存档实测与上传间隔](docs/continual-resume.md)

每份配置同一时刻只允许一个进程登录、领单或导入。重复启动会在注册前报错，原进程退出后可立即重启。每个客户端有自己的常驻执行器。默认领取账号获准的全部角色，传入 --roles 可以收窄。

引擎路径用命令行参数或环境变量指定。客户端注册时上报可用的引擎；缺引擎时评测任务直接失败。

评测报告收录全谱。外部评测中象棋与五子棋每批最多 16 盘，围棋按局评测。内战将同一份权重的着法合批搜索。学习节点逐盘核对开局、终局及各档成绩，并抽查外部对局中的天元着法和内战双方着法。当前各棋种记录着法分歧，规则和统计矛盾直接拒收。正式线校验通过后公布成绩。

| 参数 | 环境变量 | 内容 |
|---|---|---|
| `--rapfi-bin` | `TENGEN_RAPFI_BIN` | Rapfi 可执行文件 |
| `--pikafish-bin` | `TENGEN_PIKAFISH_BIN` | Pikafish 可执行文件，`pikafish.nnue` 放在旁边 |
| `--katago-bin` | `TENGEN_KATAGO_BIN` | KataGo 可执行文件 |
| `--katago-nets-dir` | `TENGEN_KATAGO_NETS_DIR` | 存放档位表里列出的 KataGo 网络文件，按 SHA-256 校验 |

### 从现有训练存档继续

管理员按存档中的累计数建立带 `import` 的暂停训练线。创建者使用有学习权限的工作密钥登录，然后运行 `tengen import --run <id> --resume <原始名称_resume.pt>`。同目录应有对应的 `*_meta.json`，文件改名时可用 `--meta <路径>`。客户端在本地核对身份、配方、模型、步数、优化器和回放缓冲后才上传。导入完成后训练线仍暂停，管理员确认后启用，从原轮次的下一轮开始按 Hub 的训练额度学习。

天元自有代码采用 MIT 许可证。第三方引擎、依赖和数据来源另列。[LICENSE](LICENSE) · [第三方材料](THIRD_PARTY.md)

## 从源码运行测试

在 Linux x86_64 或 Apple Silicon Mac 上安装 Rust 1.96 和 Python 3.12，再从仓库根目录运行。编译开发用的 Rust 扩展需要系统链接器。

```sh
python3.12 -m venv .venv
. .venv/bin/activate
case "$(uname -s)" in
  Linux) python -m pip install --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -r release/locks/cpu.txt ;;
  Darwin) python -m pip install --only-binary=:all: 'torch==2.6.0' 'numpy==2.2.6' 'filelock==4.3.2' 'safetensors==0.8.0' ;;
esac
bash scripts/test.sh
```

脚本编译当前源码的棋规扩展，运行整个 Rust 工作区和 Python 的 unittest，Python 警告按错误处理。Python 测试按 CPU 核数并行，`bash scripts/test.sh python -k 片段` 只跑名字含该片段的测试。普通 CPU 环境可运行全部内置棋规和训练测试。设置 `TENGEN_RAPFI_BIN` 后会同时运行 Rapfi 对照，有 CUDA 时会运行 GPU 数值对照。推送到 main 和提交 PR 都会触发独立的 CPU 回归。[测试覆盖及历史失败原因](docs/testing.md)
