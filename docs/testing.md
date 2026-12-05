# 公开测试

从干净检出运行 `bash scripts/test.sh`。依赖安装命令见 [README](../README.md#从源码运行测试)。它会重新编译本次检出的 Rust 棋规，运行整个 Cargo 工作区，然后用 `scripts/run_tests.py` 执行与 `python -W error -m unittest discover` 相同的测试。各测试方法互不依赖，脚本按记录的耗时从长到短分给多个工作进程，工作进程沿用 `-W error`，每个测试的输出只在失败时打印。`bash scripts/test.sh python` 只跑 Python，`-j` 指定进程数，`-k` 按名字片段筛选，`--shard K/N` 取按耗时均分的第 K 份。

## CI 怎样跳过没变的测试

推送到 main 和 PR 都运行 Workspace tests。`scripts/ci_units.py` 把每个测试模块和 Rust 工作区各算作一个单元，单元的指纹覆盖所有可能改变结果的文件：锁文件、数据和本工作流等非代码文件（`release/` 下的打包文件只计入发布测试和 Rust），Python 测试加载的原生扩展源码，以及该模块的 Python 依赖闭包（任意位置的 import，加上字符串里出现的仓库模块名和脚本文件名，逐层展开）。通过过的指纹记在 Actions 缓存的台账里，之后同一指纹直接跳过；其余单元按耗时分到若干并行任务。每晚定时运行和手动选择 full 的运行忽略台账、跑全部测试。推送到 main 的运行不互相取消，发布标签依赖它们的结果。

测试里以 `python 脚本` 方式调用仓库脚本的地方使用 `minimax_flow/script_runner.run_script`。在 Linux 上，它从一个只导入了 torch 和 numpy 的干净解释器分叉出子进程执行脚本，按调用方的目录和环境运行，返回值与 `subprocess.run` 相同；遇到无法等价复现的情况（其他系统、需要标准输入或超时、会影响 torch 导入的环境变量不同）改用真实子进程。设置 `TENGEN_TEST_NO_ZYGOTE=1` 可全部改用真实子进程。

## 原有十项失败

公开基线 `d802114` 在 CPU 上执行 121 项 Python 测试，出现两个断言失败、八个错误，另跳过一项 CUDA 测试。下表按原测试名列出原因及当前覆盖。

| 原测试名 | 原因与当前覆盖 |
|---|---|
| `test_01_rapfi_adversarial_renju_forbids_and_white_exemption` | 开头要求本机装有 Rapfi。现在先验证黑棋禁手及白棋豁免，有 Rapfi 时再逐盘对照。 |
| `test_02_rapfi_cross_validation_2200_dense_positions` | 2,200 个局面的独立对照需要 Rapfi。缺少可执行文件时明确跳过这项测试。 |
| `test_04_all_7_opening_rules_and_swap2board` | SWAP2BOARD 命令依赖 Rapfi。七种开局规则照常验证，只在缺引擎时跳过外部命令。 |
| `test_07_codex_audit_regressions` | 配对对局需要启动 Rapfi。缺引擎时跳过该子项，其余棋规、模型和命令行断言继续执行。 |
| `test_08_round2_audit_regressions` | 空开局配对用例也会启动 Rapfi。缺引擎时跳过该子项，后续存档、开局和评测回归继续执行。 |
| `test_interleaved_artifact_replacement` | 引用了未随仓库发布的 run_idea29。现在对公开训练入口的 JSON 写入函数验证并发写入各自的临时文件。 |
| `test_training_publication_and_rejected_resume` | 依赖同一个旧实验入口。现在用公开训练入口验证模型和元数据落盘、训练锁以及被拒绝的恢复对已有结果的保护。 |
| `test_cli_skip_existing_and_unsupported_arm_guards` | 已撤下的实验命令才有 skip-existing 选项。公开命令对四种无效配置的拒绝断言保留在 `test_cli_rejects_unsupported_arm_flags`。 |
| `small_exact.test_small_exact` | 模块导入时引用已撤下的 A6 实验、专用指标和运行器。五项公开测试覆盖完整小棋盘求解、独立极小极大对照、实际训练、Rust/Python 搜索一致性及和棋目标传播。 |
| `test_resume_validation_buf_cap_and_zero_scale_scaler_guards` | 梯度溢出时训练器将缩放因子限制在 1 以上，导致反复溢出时不能继续降低。现在沿用缩放器配置的退避系数，分别用 0 和 0.5 验证连续溢出时优化器和 SWA 都不更新。 |

缺少 Rapfi 时，详细输出标记一项完整测试与四项子测试并给出环境变量名。CUDA 对照通过 PyTorch 检查设备，无设备时单独标记。配置了 Rapfi 的环境仍会执行全部引擎比较，并报告引擎运行错误。

## 跨平台的测试输入

同一批黑白棋小网络权重在不同 CPU 上可能选出不同着法。分片集成测试在当前平台用相同权重和随机状态独立启动两个 actor，逐手比对它们的完局，再核实重复盘的训练和评估贡献均为零。另一台模拟 actor 按完局补足学习额度，测试继续要求本地自对弈次数为零、不同 actor 在回放缓冲中的轨迹编号互不重合。

五子棋天梯测试用两种已经形成四连的合法开局验证配对、里程碑切换、历史成绩和缓存更新，三种规则均执行真实搜索。环回 Hub 单独保存各节点的交付回执，连接超时后的重交只确认同一份结果。这样可以同时验证故障重试和后续任务的续约。


## 如何解读测试输出

正常退出时脚本打印测试数量和 `OK`，跳过数写在括号里。六个跳过中有四个是子测试，所在方法的其余断言仍执行。设置 `TENGEN_RAPFI_BIN` 和可用的 CUDA 环境后，详细日志会显示对应对照的执行结果。

发行版固定的 PyTorch 2.6.0 在某些环境下会在解释器退出时报告一次临时目录的 ResourceWarning。在全新虚拟环境里只创建一个 AdamW 优化器也可复现。该输出发生在 unittest 报告之后，进程退出码为零。测试脚本保留 `-W error` 和原始输出。
