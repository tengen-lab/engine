# tengen/engine Agent 指南

1. 实验与 GPU 测试只在授权 Linux 显卡机器（WSL / Spin GPU 0,1 / Colab）上运行，不在 Mac 本机跑重算力训练或编译覆盖他人工作目录。
2. 严禁修改、停掉或抢占 Spin GPU 2 以及已经在跑的实验工作目录（如 `tengen-idea39-*`）。
3. 严禁在仓库内写入个人家仓库或 `infra/` 里的私有主机名、IP、密码或 Colab token；严禁提交 `.pt`、`.npz`、`.so`、`work_*` 或运行日志。
4. 改动评测管线或异步分片摄取逻辑时，坚持第一性原理与 `-W error` 全套单元测试回归，严禁做无因果的启发式补丁。
5. 更改训练方法、自对弈分片格式或 Hub 通信协议时，把仓库根目录的 `hub_client_version` 加一，并重新编译客户端。
