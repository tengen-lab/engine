# 公开天梯的对局机

`scripts/public_ladder.py` 让各家象棋引擎和天元的权重互相对局，并把结果传给 hub。接口见 hub 仓库的 `docs/public-ladder.md`。

```sh
python scripts/public_ladder.py --root ENGINES --out STATE --worker-config worker.json --workers 7
```

- **选手** 写在 `data/public_ladder_xiangqi.json`。每个计算量是一名选手，编号用过后不要改含义；引擎升级时加一个新编号。
- **引擎程序** 按 `dir` 放在 `--root` 下，不随仓库分发。支持 UCI 和 UCCI。elephantfish 没有协议，把 `scripts/elephantfish_uci.py` 复制到它的目录。悟空需要在目录里放一个 `node`。
- **强度档位** 用固定计算量，换机器也能重放。最高一档约为每步 1 秒。Pikafish 在 10 到 100 节点之间走法几乎相同，1 节点时总走第一个着法，所以低端档位用较弱的引擎填。
- **配对** 先让每两名选手下一组（同一开局红黑各一盘），再一直选最能缩小误差的一对。每对最多下满 50 个开局。
- **裁判** 是 `XiangqiGame`。引擎不给着法算认输，走出违规着法判负。
- **天元的权重** 每条在练的线每隔 64 轮进一个，取最近评测完的那个，用 `--evals` 指定每步评估次数。每条线只有最近两个继续下棋，更早的保留分数，不再安排对局；训练线归档后全部停下。同一权重不同评估档位共用一份显存权重、稀疏局面评估缓存（默认严格按原朝向，`--symmetry-cache` 可按需开启左右镜像规范化）与低精度预转 CUDA Graph 推理队列（`--precision auto|fp32|fp16|bf16`，SM ≥ 7.0 默认 `--nn-threads 2` 双 stream 重叠流水线），按搜索波次动态合批；可用 `--gpu-workers` 独立控制网络对局并发（默认 8），混合对局会按需预留 CPU 引擎余量。
- **断点** 对局逐盘写进 `STATE/games.jsonl`，重启后接着下。上传失败会在一分钟后重试，重复上传不会重复计数。
