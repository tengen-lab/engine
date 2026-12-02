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
