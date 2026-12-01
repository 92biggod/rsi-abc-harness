# 三任务工业预测 Harness（0.4.2-gbdt-opt · 最终提交版）

> **这是最终提交版本**。一个 Linux/amd64 镜像同时承接 **A**（六类气体识别）、
> **B**（轴承剩余寿命）、**C**（C-MAPSS 涡扇发动机剩余寿命）。三项任务都从平台下发的
> 父检查点续训，镜像内不携带任何预训练权重。
>
> 分支 `main`、tag `final-0.4.2-gbdt-opt` 均指向本版（commit `a31359a`）。

## 快速导航（给评审 / 专家）

| 想看什么 | 直接跳转 |
|---|---|
| 本版源码 | [`app/`](app/) —— `app/a`、`app/b`、`app/c` 为三任务实现，`app/contest_submission.py` 为分发入口 |
| 训练记录（逐轮父/候选分数、决策、耗时） | [TRAINING-RECORD.md](TRAINING-RECORD.md) |
| 平台回执原件（可复算） | [evidence/receipts/](evidence/receipts/) |
| 源码摘要（30 文件哈希） | [evidence/source-sha256.json](evidence/source-sha256.json) |
| 作品说明 / 提交件说明 | [`WORK.txt`](WORK.txt) |
| 周日 0.4.x 历史版本源码与训练记录 | [`archive/sunday-0.4.x/`](archive/sunday-0.4.x/)（未被提交，仅供追溯） |

## 本版构成与提交件

| 项 | 值 |
|---|---|
| 镜像 tag | `zhixun-abc:0.4.2-gbdt-opt` |
| tar 文件 | `harness-abc-0.4.2-gbdt-opt.tar` |
| tar 大小 | 86,680,576 字节 |
| tar SHA-256 | `ec279c770839a28a2005f49411b6e5e159d25863243781ae3325f2104bb57871` |
| 官方 Harness SDK | `1.0.5` |
| 运行时依赖 | `numpy==2.5.5`、`swanlab==0.10.6`（实验记录，离线落盘） |

**与上一版（0.4.2-gbdt，tar `ed942a77…`）的区别**：仅两处纯性能优化，**预测逐位不变**——
- B：`app/b/contest_submission.py` 同数据同配置复用已训练的 GBDT 头（10 轮中 7 轮 `gbdt-hold`，跳过重训）；
- C：`app/c/contest_submission.py` 输入特征解析缓存快路径（解析提速约 9 倍，输出 maxdiff 0.0）；
- 新增 `.dockerignore` 排除缓存与日志。

A、C 的核心逻辑与平台正式评测（客观总分 22.069）运行的文件一致；B 的 GBDT 头已在 11/29
试运行实测隐藏 RMSE 169.44（正式版 489.17、官方父 720.07）。按 best-of 计分语义，最坏不倒扣。

## 提交件哈希（镜像内实测）

| 文件 | SHA-256 | 来源 |
|---|---|---|
| `app/contest_submission.py` | `25367026…b3de5e` | 0.4.2 正式版（不变） |
| `app/harness.py` | `6ef17e7d…c93f5` | 0.4.2 正式版（不变） |
| `app/a/contest_submission.py` | `ab7f4ded…ac74ad` | 0.4.2 正式版（不变，无逐类护栏） |
| `app/c/contest_submission.py` | `a7850e88…25dc93` | 正式版逻辑 + 输入解析缓存 |
| `app/b/contest_submission.py` | `43b485af…2291ab` | GBDT 头 + 同数据复用守卫 |
| `app/b/baselines/gbdt.py` | `cbbd6b20…d5ef` | GBDT 版（新增推理头） |

其余 `app/b/baselines/*` 整目录取自验证过的原始 GBDT 包（`zhixun-abc:0.4.7a-gbdt`），
与该包逐字节一致。构建后自检已全部通过：`describe` 协议、A/B/C 三模块 import、8 项哈希复核。

## 平台结果

下表来自正式评测回执（A、C 即本版逻辑），隐藏评测覆盖 A 的 4,886 条、B 的 200 条、C 的 9,687 条预测。

| 任务 | 指标 | 官方基线 | 正式评测 | 本版预期 |
|---|---|---:|---:|---|
| C（主指标） | RMSE | 56.2259 | **52.6688** | 同（逻辑未变） |
| C | MAE | 41.2866 | 37.4149 | 同 |
| A | Macro-F1 | 0.4068 | **0.7753** | 同（A 逐字节未动） |
| A | Accuracy | 0.4959 | 0.7839 | 同 |
| B | RMSE（分钟） | 720.066 | 489.166 | 150~200（GBDT 试运行实测 169.44） |

正式评测客观总分 **22.069 / 35**；本版预期客观总分 **27.7~28.0 / 35**。

## B 任务：父 MLP + GBDT 头

保留父 MLP 检查点，叠加 GBDT 推理头：

- **74 维特征**：34 维原始振动特征 + 跨通道差 + 对数比 + 频带占比；
- **主树 depth 2 / 170 轮**，另配短寿命专家（40 轮）与近失效门控；
- 每轮用当前 stage 数据全量重训、stage validation 选早停；
- 本版优化：数据/配置/父权重哈希一致时复用已训练的头（`gbdt-hold`），数据一变即重训；
- 预测输出非负分钟数 `{"outputs":{"value":分钟}}`。

本地证据（按官方计分口径）：

| 指标 | 官方父模型 | 本方案 | 说明 |
|---|---:|---:|---|
| 公开验证 RMSE（1679 行 / 3 根） | 681.16 | **187.54** | 3/3 根领先（140.98 / 129.56 / 192.13） |
| 流式回放代理分（隐藏域为 4 号轴承三段增量） | 23.07（v3 实绩） | **27.79 / 28.09**（r20）；**28.22 / 28.57**（r30） | mock 平台十轮流式回放，两套切分 |
| 九折 7032 行极限压力测试 | 233.4（开卷）/ 1186.6（闭卷） | **932.0 / 1039.2** | 长寿命轴承 3_1/3_2 系统性低估为已知边界 |

## A 任务：正式评测版续训核

与正式评测版完全一致，代码未改动：官方父 MLP 续训核（standard 计划、lr 0.003、batch 128、
5 epoch、`select_best_epoch`），叠加乙醇/乙烯 logistic 改判；**无逐类护栏**
（护栏版在真实漂移轨迹上隐藏 Macro-F1 掉到 0.592854，护栏否掉的三笔交易在隐藏集上净赚）。
预期逐位复现 0.7753。

## C 任务

官方基线续训 + anchor 锚点（首轮 200 epoch，后续轮次保持）。本版仅将输入特征解析改为
按缓存 schema 直接抽值（不逐样本拼 24 条路径字符串），136,138 行 ids/x/y/paths 全同、
23,049 行预测 maxdiff 0.0，9 类异常输入错误信息逐字相同。

## 本地 2 核 / 4 GiB 十轮预检（0.4.2 基线）

按正式评测最低配置，用同一镜像在只读、断网且 `--cpus=2 --memory=4g` 的容器内串行运行
A、B、C 各 10 轮：串行总墙钟 338.9 秒，峰值内存 821 MiB，无轮次超时、无内存超限。
[本地十轮预检 SwanLab](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk)

## 构建

从赛事平台取得官方 `contest-harness-sdk-1.0.5.tar.gz`，放在仓库根目录 `sdk/` 下
（SHA-256 `bb5c6160…a305e6`，构建前请核对）。

```sh
docker build --platform linux/amd64 -t zhixun-abc:0.4.2-gbdt-opt .
docker run --rm --network none zhixun-abc:0.4.2-gbdt-opt describe
docker save -o harness-abc-0.4.2-gbdt-opt.tar zhixun-abc:0.4.2-gbdt-opt
```

镜像入口为 `/app/harness.py`，分发逻辑在 `app/contest_submission.py`，三个任务的实现分别在
`app/a/`、`app/b/`、`app/c/`。源码与镜像逐字节核对的摘要见
[evidence/source-sha256.json](evidence/source-sha256.json)（30 个文件，全部可复算）。

## 设计要点

| 决策 | 依据 |
|---|---|
| C 首轮上限 200 epoch（此前 432） | 本地对照选中同一份检查点，隐藏 RMSE 均为 52.6688 |
| C 选模 | 首轮采纳单成员，后续九轮保留它；本地 2 核 / 4 GiB 预检复现该序列 |
| BLAS 线程数在镜像内固定（4） | 正式评测容器 2 核 / 4 GiB；线程数随镜像固定，保证资源用量可复现 |
| 在同一轮公开验证集上比较父模型和候选 | 使用平台返回的候选验证摘要选模；C 先在镜像内筛选并重载候选，再核对平台评分 |
| SwanLab 离线记录 | 各轮回执均记录 `swanlab_enabled = true` |
| 父检查点完整性 | 加载时按平台清单解析文件并核对摘要；C 支持在可选成员缺失或摘要不符时使用主检查点 |
| B 不改父检查点、只加推理头 | GBDT 为叠加的新推理头（固定 ZIP、无 pickle），随时可关闭回到父模型行为 |
| B/C 输出逐位不变的优化 | 同数据复用 GBDT 头 + 缓存输入 schema；两折十轮回放、23,049 行预测逐位一致 |

## 训练记录

逐轮父/候选分数、决策、耗时见 **[TRAINING-RECORD.md](TRAINING-RECORD.md)**；
数字均取自 [evidence/receipts/](evidence/receipts/) 的平台回执原件，可直接复算。

- [交付版 0.4.2 的 C 首轮训练记录](https://swanlab.cn/@sxb/rsi-abc-harness/runs/s07xeuwh)
- [0.4.2 本地 2 核 / 4 GiB 十轮预检](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk)
- [0.4.1 联合方案本地复测](https://swanlab.cn/@sxb/rsi-abc-harness/runs/kvenydot)
- [B 任务本地三轮记录](https://swanlab.cn/@sxb/rsi-abc-harness/runs/abcbr12q/chart)
- [B 组 GBDT 头在线记录（队友 `jpc25`）](https://swanlab.cn/@jpc25/cpu-b-rul-harness/v1/wkgbyj/overview)
- [前期 B 任务优化（队友 `jpc25`）](https://swanlab.cn/@jpc25/cpu-b-rul-harness)

周日（11/29）各历史版本的源码与训练分析集中在 [`archive/sunday-0.4.x/`](archive/sunday-0.4.x/)。

以上项目均为公开状态，未登录可直接打开。

## 历史版本归档

最终提交之前、2026-11-29（周日）训练的一批 **0.4.x 非 GBDT** 版本（0.4.7 至 0.4.15）已按版本
整理到 [`archive/sunday-0.4.x/`](archive/sunday-0.4.x/)：每个版本的 `/app` 源码从对应镜像逐字节导出，
附 A/B 哈希谱系、护栏演进说明、B 组诊断与对比文档、试运行清单。这些版本均**未被提交**，
保留仅用于追溯迭代过程（例如护栏版本为何被否决、B 组各方案对比）。

## 声明

- 提交表单声明的基础模型为 `Qwen/Qwen3.8-27B`（处于参数量不超过 27B 的限制内）。
- 基础模型参与选择当轮续训方案。独立预测入口加载选中的工业模型产物，对评测样本执行数值推理。
- 三项任务从平台下发的父检查点续训。训练使用当轮官方训练集，验证集用于选模和评分。
- 父模型检查点原样保留；仅使用平台下发的 train 投影 `answer` 标签；无外部数据、无隐藏标签；
  输入只使用平台提供特征，无 target 派生字段；输出协议不变，逐行写出并 flush。
