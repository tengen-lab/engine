# 原生象棋客户端验收

标准来自 Python Hub actor、学习机的 `verify_games` 和[分片校验说明](hub-data-verification.md)。工具在仓库根目录运行，使用引擎的 Python 环境、PyTorch、NumPy、safetensors 和与当前规则匹配的 `pgrm_core`。CPU 可完成小样本校验，CUDA 用于真实权重的对局与低精度对照。下文的 `W` 指向学习机发布的 1,600 万评估 BF16 safetensors 权重，`REF` 指向已保存的 Python 基准目录。在待验收的提交上运行以下命令。

## 推理

`tests/native/data/xiangqi-512.json.gz` 包含 512 个不重复的真实自对弈输入、行棋记录指纹和手数、合法着法上的 CPU float32 输出、容差和 Python CUDA float16 对照结果。标准数据对应 XQ_b4c384，权重 SHA-256 为 `491744a3d403d3ce3b0d8367f9365ddae60c5cf5db19086b6b3c9cc07497ae46`。两个温度 1 和 0.25 各占一半。107 个局面在前 12 手，182 个在 12 手后且棋子多于 14 枚，223 个最多剩 14 枚棋子，170 个正在被将军，184 个至多有 3 个合法着法。类别有重叠。

```sh
OUT="$(mktemp -d)"
cargo build --locked --release -p tengen-worker -p tengen-infer --bins --example infer
python tests/native/fixture.py unpack tests/native/data/xiangqi-512.json.gz "$OUT/input"
target/release/examples/infer --backend cuda --device 0 --precision float16 \
  --weights "$W" --input "$OUT/input" --output "$OUT/infer"
python tests/native/inference.py compare --fixture "$OUT/input" --candidate "$OUT/infer" \
  --precision float16 --report "$OUT/inference.json"
```

`manifest.json` 的 `n`、`n_cells`、`n_actions` 定义维度。本组维度为 512、90、2062。各文件按 C 行序连续排列、无文件头，四字节浮点数使用小端。按相同温度分批调用后恢复原行序。

| 文件 | 类型和形状 | 内容 |
|---|---|---|
| tokens.u8 | uint8 [n,n_cells] | 己方视角的棋子编码 |
| legal.u8 | uint8 [n,n_actions] | 合法为 1，其余为 0 |
| tau.f32 | float32 [n] | 该行策略温度 |
| log_pi.f32 | float32 [n,n_actions] | 已归一化的对数概率，非法动作必须是负无穷 |
| value.f32、draw.f32 | 各 float32 [n] | 行棋方价值、WDL 中间类别的和棋概率 |

冻结的推理对照按每四行一组标定历史容差。生产自查的抽样规则见设备误报率一节。CPU 按温度分批测 float32 及提交精度，以四行合法 log_pi、value、draw 的最大精度差调用生产 `tolerance`。待测输出不参与标定。报告并列列出 Python CUDA 与候选的绝对误差分布、超限元素和局面数，并给出 `exp(log_pi)` 后的最大概率差。每个字段分别比较中位数、p99 和最大绝对误差。候选的某个比较量小于 4.9×10⁻⁴ 时，该项免查比值；达到该值时，该项不得超过 Python 对应值的 1.5 倍。每个局面的 `device_check` 超限照常计数。至少一项超限的局面数上限为 Python 的两倍加一。非法着法输出错误、有效输出非有限或文件尺寸错误直接失败。报告的 `max_rows_over_tolerance` 给出本批上限。

生成新局面组时同时保存它自己的 CUDA 对照。CPU 重放可将第二条命令改为 `--device cpu --precision float32` 并另选输出目录。生成和重放都会核对输入或权重指纹。

```sh
python tests/native/inference.py generate --weights "$W" --shards baseline/*.npz --out new-fixture
python tests/native/inference.py pytorch --fixture new-fixture --weights "$W" --device cuda:0 \
  --precision float16 --out cuda-output --report new-fixture/cuda-fp16.json
python tests/native/fixture.py pack new-fixture new-fixture/cuda-fp16.json new-sample.json.gz
```

## 对局与学习机

每份基准调用 Python Hub 的完整租约流程，独立设种、从空 RGSC 池开始。使用目标 150,000 次评估，按预估成本一次开盘，下完该批才交付，实际花费随盘长变化。参考组和候选组要使用相同权重、配方、轮次、目标预算和开局池历史。跨多个租约复用一个开局池时，独立实验单位应取整个会话，此处的单租约置换检验适用于独立启动的租约。分片自身不含独立可核对的权重指纹。

```sh
mkdir -p "$OUT/native"
for i in 1 2 3 4 5 6 7 8; do
  python tests/native/client.py --binary target/release/tengen --weights "$W" --lease "$i" \
    --target 150000 --out "$OUT/native/lease-$i.npz" --report "$OUT/native/delivery-$i.json" || exit 1
done
python tests/native/compare_games.py --python "$REF"/python-0[1-8].npz \
  --candidate "$OUT"/native/lease-*.npz --report "$OUT/games.json"
python tests/native/verify.py --weights "$W" --device cuda:0 --shards "$OUT"/native/lease-*.npz \
  --repeats 2 --report "$OUT/learner.json"
```

需要新建 Python 对照时，按独立租约调用 `python tests/native/baseline.py "$W" "$REF/python-01.npz" --lease 1`，每份更换输出名和租约号。环回验收需要命令行工具 zstd。真实客户端用 `join --driver native --roles actor --device cuda:0 --once` 对接本进程的环回 Hub。工具按正式传输格式准备权重，保存客户端实际上传的分片，核对注册与交付的后端名称、轮次、评估数、行数、盘数和签名。加上 `--check-unsupported` 可先派发一份新结构权重，检查客户端交回该租约、在下次领单时排除这条训练线，并交付另一条线的完局。CPU 小样本可设 `OMP_NUM_THREADS=1` 运行校验。

默认轮次为 1。若实际租约不同，用 `--round` 和 `--target` 指定租约值。对照默认要求两组提交的每手精度标记均为 float16。`--reference-precision` 和 `--precision` 可指定实际使用的精度。输入为解压后的 schema 3 NPZ。每次运行均读取原件，不消费分片。

棋谱检验以整份租约为单位给两组重新分配标签。每份分别计平均盘长、盘长分布、先手负平胜、完整手比例、每盘核实和提交评估数、完整手策略熵、完整手根访问数、着法分布、完整手中的树内样本率、开局来源分布和每盘自愿结束次数。核实评估数取非终局展开、快速手和提升探测；提交评估数还含开局花费。策略熵单位为 nat，着法分布只计自对弈实际落子。每份报告保留自愿结束原始次数、每个线字段的范围和精度标记。象棋规则的自愿结束计数为零。

标量效应量为候选组均值减参考组均值，分布效应量为总变差距离。长局和短局均保留，盘长区间边界为 30、60、90、120、180 手，开局来源按 schema 顺序。小样本穷举置换，其余默认做 9,999 次随机置换。12 个棋谱指标使用 Holm 校正，共用 0.025 的显著性水平。报告以参考组租约间标准差、双侧 Bonferroni 临界值和正态近似估计 80% 功效能检出的差及检出 3% 盘长差所需的每组份数。方差估不出时留空。样本不足时，未检出差异仍可能与实际存在 3% 盘长差相容。

学习机以 `check_level="high"` 逐份执行原版 `verify_games`，记录拒收原因、最大误差与容差之比、回放训练字段的范围、计功评估数与抽样树数。首遍按输入顺序累计 log_e 并重算 Hub 的报警量，重复抽查单列。两种秩统计直接记录原函数的返回值；所有重复样本给十分位计数，均匀性检验各取每个独立租约首遍的一个秩，以 10,000 次均匀抽样计算 KS 的 Monte Carlo p 值。两个秩检验共用其余 0.025 并作 Holm 校正。完局选择对均匀性的影响与生产文档相同。分开验证的独立租约报告可用 `verify.py --merge a.json b.json --report total.json` 合并；跨份去重需要按顺序在同一进程验证。

命令返回 0 表示该次检验通过；推理的 `pytorch` 命令用于测量对照，`compare` 才执行相对门槛。小样本的检验力见输出中的 `mde80_pct_of_reference`。

## 2080 Ti 整单实测

提交 `bfeaff3` 的 Linux x86_64 GNU 客户端使用 BF16 XQ_b4c384 权重，在独占算力的 RTX 2080 Ti 上向环回 Hub 交付完局。每档使用同一份权重、同一租约种子、32 次完整搜索预算，目标均为 150,000 次评估。每批都下到终局，实际评估数因而略有不同。整单耗时包含权重传输、下棋、设备自查和上传。

| 并行盘数上限 | 完局 | 实际评估 | 整单秒数 | 整单评估/秒 | 纯下棋评估/秒 | 平均 CPU 核数 | 平均 GPU 利用率 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 164 | 150,217 | 34.69 | 4,330 | 5,069 | 0.86 | 63.9% |
| 64 | 164 | 152,848 | 30.63 | 4,991 | 5,582 | 0.84 | 64.0% |
| 128 | 169 | 152,590 | 29.73 | 5,132 | 5,954 | 0.82 | 63.3% |
| 256（默认） | 150 | 148,209 | 25.57 | 5,795 | 6,719 | 0.89 | 65.8% |

默认档根据历史成本一次开 150 盘。每次推理平均送入 28.8 个实际局面，推理调用占纯下棋耗时的 84.6%。各档进程显存采样峰值均为 432 MiB。该配置的整单吞吐比 128 盘上限高 12.9%，因此保留 256 的默认上限。默认档的 22.06 秒下棋时间中，推理以外约占 3.4 秒。全部与推理重叠，整单吞吐的理论上限也只提高约 15%。若能重叠其中三分之一到三分之二，预计整单可提高约 5% 至 10%。据此保留现有单批循环。

同一构建另通过设备码登录并连续用三个轮次的不同权重交付。第 4 单在 6,855 次评估后取消，第 5 单在 6,882 次评估后被强制终止，这两单均无上传。新进程复用原配置登录态并交付第 6 单。整段用时 20.54 秒。

## RTX 4070 Ti SUPER / WSL2 实测

公开标签 `v3`（`50e9505`），Windows WSL2，NVIDIA 驱动 610.88，glibc 2.39，i5-13600KF，显存 16,376 MiB。三种模型均用固定种子初始化，再按仓库发布流程导出 BF16 safetensors。以 PyTorch 2.15.0+cu132 和 Triton 3.9.0 作同机 FP16 对照。每档按照原生、PyTorch、PyTorch、原生的顺序测量，表中取各自两次的平均值。

| 模型 | 指标 | 批量 32 | 批量 64 | 批量 128 | 批量 256 |
|---|---|---:|---:|---:|---:|
| XQ_b3c320 | 原生 / PyTorch 次/秒 | 21,684 / 18,933 | 29,884 / 26,283 | 36,267 / 32,064 | 36,692 / 30,406 |
| | 原生相对吞吐 | 1.15× | 1.14× | 1.13× | 1.21× |
| XQ_b4c384 | 原生 / PyTorch 次/秒 | 14,408 / 13,753 | 20,083 / 17,255 | 22,438 / 19,257 | 20,561 / 19,944 |
| | 原生相对吞吐 | 1.05× | 1.16× | 1.17× | 1.03× |
| XQ_b6c512 | 原生 / PyTorch 次/秒 | 8,047 / 7,464 | 9,636 / 9,093 | 10,029 / 9,385 | 9,229 / 9,311 |
| | 原生相对吞吐 | 1.08× | 1.06× | 1.07× | 0.99× |

每种模型使用相同的 512 个真实局面，两次独立 CPU 参考逐字节一致。三种模型的原生 CUDA 和 Python CUDA 均为 0 行超差。XQ_b4c384 使用空驱动缓存的首次结果耗时 0.833 秒，第二次启动耗时 0.263 秒，两次输出逐字节一致。同结构换权重耗时 49–54 毫秒，换后输出与新进程加载一致。批量 256 时，三个模型的原生整卡显存增量依次约为 403、485、629 MiB，编译版 PyTorch 分别为 503–537、571、729 MiB。WSL 的整卡增量包括与客户端同时发生的显示显存波动。

真实客户端使用 XQ_b4c384 向回环 Hub 上传两份约 60,000 次评估的完整棋谱，实际 63,116 和 57,036 次，共 62 局。仓库 `verify_games` 的 `high` 审核每份各跑两轮，均通过。另以 450,000 次评估预算触及并行上限，同一种子按 64、128、256 盘和逆序各测一轮。64 盘为 8,315–8,833 次/秒，128 盘为 11,508–11,590 次/秒，256 盘为 11,612–11,802 次/秒。三档平均使用 1.04–1.07 个逻辑核，256 盘在两轮中分别比 128 盘快 1.8% 和 0.9%。整单时间包含权重传输、下棋、自查和上传。

## 验收工具自身的对照

```sh
python -W error tests/native/controls.py --report controls.json
```

Mac CPU 上，固定种子短训一张 32 通道的小网络，使用仓库开局库的真实着法和评分。每组生成 16 份单盘棋谱，上限 32 手，每个完整手预算 8。两组独立 Python 对照检查误报。另生成三种完整对局，分别让快步偏向最小合法动作、将完整搜索预算减半、将快步温度从 0.25 提到 20。另三种修改作用在提交文件上，分别翻转搜索值符号、删除树内样本、提前一手结束。删减时同步更新数组长度和偏移，工具要求出现对应的数值或规则拒收原因。默认进程返回码同时覆盖对照通过和六种错误的检出。用 `--out` 可以保留原始棋谱。对已上传的原生棋谱运行 `controls.py --mutate-shard native/lease-01.npz --out faults`，可得到符号翻转、缺失树内样本和提前终止三份文件，交给同一学习机复验。

该种子的 Mac CPU 实测中，正常对照 16/16 份通过学习机校验，棋谱指标最小校正 p 为 1。偏置着法和半预算的对应指标校正 p 均为 0.0012，错误温度的 `fast_p` 均匀性校正 p 为 0.00320。价值符号翻转达到容差的 595 倍，另两种坏谱分别因缺少树内样本和未到终局而被拒收。

设备自查的误报率和故障检出使用真实权重。下例的 `cuda-output` 与 `new-fixture` 必须来自同一批输入。每组从 512 个局面中等概率抽 4 或 8 个不同局面，重用冻结的输出，再用这一组的 CPU 高低精度误差重新计算容差；共抽十万组。程序统计 4 抽 1、4 抽 2、8 抽 2、8 抽 3，任何非有限输出立即判失败。按校准容差排序后，每个组合只归到其中顺序最大的一行，按超限行数和正常行数计算组合数，可得到这 512 行上的精确概率。程序在每组 4 至 16 行中，找出精确误报低于十万分之一且四项故障检出均不低于 4 抽 2 的最小组。该比率描述这批局面的重采样，生产长期误报率还取决于真实局面分布。

```sh
python tests/native/device_trials.py --fixture new-fixture --cuda cuda-output \
  --weights "$W" --device cuda:0 --profile device-errors.json.gz --report device-trials.json
python tests/native/device_rates.py device-errors.json.gz --report replay.json
```

已发布的逐局面容差及四种故障误差保存在 `tests/native/data/device-errors.json.gz`。直接运行 `python tests/native/device_rates.py tests/native/data/device-errors.json.gz --report replay.json` 可在 CPU 上复算十万组和精确概率。

正式 BF16 权重上的 8 抽 2，在十万组中有 3 组正常推理被判失败。对固定 512 局面计算全部组合，误报率为 1.2917×10⁻⁵。四种故障的十万组检出率分别为随机置零单个嵌入通道 94.528%、错用一层投影权重 100%、价值反号 99.929%、仅保留三位尾数 98.171%。1,546 组抽到非有限输出，全部立即失败。验收使用 8 抽 2。
