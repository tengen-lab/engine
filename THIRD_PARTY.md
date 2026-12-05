# 第三方材料

天元自有代码的版权和授权见 [LICENSE](LICENSE)。

| 材料 | 来源及用途 | 授权范围 |
|---|---|---|
| 象棋重复局面测试 | 39 个 FEN 与着法序列经过旋转、换色，期望值随之转换。用来验证三次重复、长将和长捉。来源是 2023 年 11 月 22 日版[《中国象棋程序竞赛规则》](https://www.pikafish.com/rule.html)。 | 规则网站未列出正文、图例和注解的转载许可。公开树仅保存转换后的机器测试输入及其判定。 |
| 象棋开局 | 项目脚本生成和筛选合法开局，筛选时调用 [Pikafish](https://github.com/official-pikafish/Pikafish)。 | 开局文件保存着法和测量值。Pikafish 程序是 GPL-3.0，外置权重须查对应版本的[权重说明](https://github.com/official-pikafish/Networks)。 |
| 五子棋开局 | 项目脚本使用 [Rapfi](https://github.com/dhbloo/rapfi) 的 opengen 生成着法并按规则、对称性筛选。 | 数据保存项目生成的开局。Rapfi 程序按其 GPL-3.0 授权。 |
| 9 路围棋开局和外部评测 | 固定种子 2039 生成合法着法。档位表记录外置 [KataGo](https://github.com/lightvector/KataGo) 的权重文件名和指纹。 | KataGo 源码主要采用 MIT，例外与依赖见其 [LICENSE](https://github.com/lightvector/KataGo/blob/master/LICENSE)。权重按各自下载来源授权。 |
| 公开象棋天梯引擎包 | `data/xiangqi_engine_packs.json` 登记 [Pikafish](https://github.com/official-pikafish/Pikafish)（GPL-3.0）、[Fairy-Stockfish](https://github.com/fairy-stockfish/Fairy-Stockfish)（GPL-3.0）、[象眼 ElephantEye](https://github.com/xqbase/eleeye)（LGPL-2.1）、[Pikafish-HCE](https://github.com/skystarspython/Pikafish-HCE)（GPL-3.0）、[悟空 Wukong](https://github.com/maksimKorzh/wukong-xiangqi)（MIT，Linux 独立包附带 Node.js MIT 运行时）与 [elephantfish](https://github.com/bupticybee/elephantfish)（GPL-3.0）的独立归档与 SHA-256 指纹，运行器按需下载并隔离缓存至 `~/.cache/tengen/engines/`。 | 仓库仅保存构建脚本与校验清单，不提交外部引擎二进制；每个发行归档均随包保留原项目许可证声明，构建脚本见 `.github/workflows/engine-packs.yml`。 |

上述评测引擎、网络权重和规则图像均由部署者单独取得。运行时由 [uv](https://github.com/astral-sh/uv)（MIT 或 Apache-2.0）安装 CPython（PSF）、[NumPy](https://numpy.org/doc/stable/license.html)（BSD-3-Clause 及随包许可）和 [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE)（BSD 风格及随包许可）。CUDA 轮子的 NVIDIA 组件按各组件所附条款使用。依赖安装保留其发行包的授权文件。Rust 依赖的精确版本和校验和在 Cargo.lock，其各自的许可由对应 crate 的包元数据和许可证文件给出。


发布版附带上游的 CPython standalone 原始归档，保留其中的 Python 和捆绑组件许可。CUDA 环境从锁定的 ziglang 轮子安装 Zig 和随附工具链。无显卡测试提取 NVIDIA 官方开发包中的链接桩，发布包不分发该桩。[CPython 独立构建许可](https://gregoryszorc.com/docs/python-build-standalone/main/overview.html#licensing) [Zig 许可](https://github.com/ziglang/zig/blob/0.13.0/LICENSE)

原生象棋推理的矩阵乘使用 NVIDIA CUTLASS 3.5.1 模板。客户端的 `tengen licenses` 和发布包的第三方许可清单均附带其 BSD-3-Clause 声明。[CUTLASS 许可](crates/tengen-infer/kernels/CUTLASS-LICENSE)
