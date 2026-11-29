# 三任务工业预测 Harness（0.4.16-agt）

本仓库对应参赛镜像 `zhixun-abc:0.4.16-agt`：一个 Linux/amd64 镜像同时承接 **A**（六类气体识别）、
**B**（轴承剩余寿命）、**C**（C-MAPSS 涡扇发动机剩余寿命）。三项任务都从平台下发的父检查点续训，
镜像内不携带任何预训练权重。

- 官方 Harness SDK：`1.0.5`
- 运行时依赖：`numpy==2.5.5`、`swanlab==0.10.6`（实验记录，离线落盘）
- 提交镜像 `harness.tar`：85,764,608 字节，SHA-256 `7dda153cc47f990a37cb93742ed075704e0a2f6e9410cc6eeddbf1e294286d3e`
- 源码清单：[evidence/source-sha256.json](evidence/source-sha256.json)，30 个文件，全部与镜像内文件逐字节一致

> **本版与 0.4.2 的关系**：0.4.2 有完整的平台回执；本版在 0.4.2 之上换掉了 **B 的推理头**、
> 把 **A 的决策层回到 0.4.2 内核并加了一条冻结分支**，**C 一个字没改**。
> 本版尚未取得平台回执，B 与 A 的变化只有本地证据。
> 下面把「平台回执」与「本地验证」分开列，不混写。
>
> **w005b 修的是什么**：w005 里 `app/b/baselines/single.py` 的 gbdt 分支直接调 `gbdt.predict()`，
> 而加权写在 `rul.py` 的 `Predictor.predict()` 里。两条路径因此分叉——`Predictor.predict` 父模型调用 1 次，
> `single.build` 父模型 **0 次**。平台若走单快照前向，候选包里那份父权重就又变成「附带未使用的检查点」。
> w005b 把 `single.py` 改为走 `model.predict()`：实测 `single.build` 由 200.0（父 0 次）变为 195.0（父 1 次），
> `w=0` 时仍短路为 200.0（父 0 次）。源码清单同步更新（`single.py` 哈希 `cd9ed79a…`）。
>
> **A 的版本溯源**：包内 A 是 **0.4.16**（`contest_submission.py` 455 行、`baselines/train.py`
> 235 行），`app/a/baselines/` 的 7 个文件与 0.4.2 **逐字节相同**，0.4.15 新增的 `guard.py`
> 与三份测试已移除。也就是说：A 的训练代码就是正式测评版，**只换了提交层的决策**——
> 第 7 轮起冻结主干、只用最新批次的甲苯标注重拟一个门控，并与常规续训候选在当轮验证集上比优；
> 另加一条“每轮强制乙醇/乙烯逻辑回归复核”。三处都可用环境变量关掉，关掉后与 0.4.2 走同一条代码路径。

## 仓库结构

```
rsi-abc-harness-gbdt/
├── app/                          三任务实现，30 个文件，与镜像逐字节一致
│   ├── harness.py                入口（平台调用 describe / train / predict）
│   ├── contest_submission.py     任务分发
│   ├── a/                        A：气体识别（0.4.16；7 个 baselines 与 0.4.2 相同）
│   ├── b/                        B：轴承 RUL（含 baselines/gbdt.py）
│   └── c/                        C：发动机 RUL
├── Dockerfile                    只 COPY app/，文档不进镜像
├── sdk/                          SDK 放置处，contest-harness-sdk-*.tar.gz 不入库（构建前从平台下载）
├── evidence/
│   ├── receipts/                 平台回执原件（v5 对照 / v7 交付），可直接复算
│   ├── a/                        A 0.4.16：开关、门控、容器实测与失败边界
│   ├── gbdt/                     B 的 GBDT：公开验证、九折、两切分回放与复现脚本
│   ├── source-sha256.json        30 个源码文件的摘要（与镜像逐字节一致）
│   └── b-preliminary-runs-2026-11-24_11-27.csv   B 组前期实验的离线导出
├── README-0.4.16.md              本版自述（开关 / 哈希 / 构建）
├── A-0.4.16.diff                 正式版 A → 本版 A 的 unified diff（+211 / −10）
├── README.md                     本文
├── TRAINING-RECORD.md            逐轮记录与口径披露
└── WORK.txt                      参赛说明短版
```

## 一、平台回执（0.4.2，有据可查）

下表来自赛事平台 v5 与 v7 的试运行回执，隐藏评测覆盖 A 的 4,886 条、B 的 200 条、C 的 9,687 条预测。
v5 直接保留官方父产物，用于衡量 v7 续训带来的变化。回执中的正式总分字段为空。

| 任务 | 指标 | 官方基线（对照运行 v5） | 0.4.2（v7） | 变化 |
|---|---|---:|---:|---|
| C（主指标） | RMSE | 56.2259 | **52.6688** | −6.33% |
| C | MAE | 41.2866 | 37.4149 | −9.38% |
| C | NASA 非对称分 | 4.259e10 | 1.178e10 | −72.4% |
| B | RMSE（分钟） | 720.066 | **489.166** | −32.1% |
| B | MAE（分钟） | 518.721 | 375.873 | −27.5% |
| A | Macro-F1 | 0.4068 | **0.7753** | +90.6% |
| A | Accuracy | 0.4959 | 0.7839 | +58.1% |

- v7 回执 `trial/fb2c2573` 于北京时间 2026-11-28 11:52 创建，已完成训练和用量结算。
- 对照回执 `trial/2836cd99` 于北京时间 2026-11-27 22:32 创建，运行选项为 `BASELINE_CONTROL=1`。
- 两份回执原件在 [evidence/receipts/](evidence/receipts/)，除团队字段外未改写，可直接复算。

v7 回执的任务 CPU 用量为 A 1,094.4 秒、B 430.9 秒、C 2,059.8 秒。账单字段 `training_seconds`
为 2,435.4 秒，模型调用共 43,897 token。**这些数字属于 0.4.2，不是本版。**

## 二、本版改了什么

| 组 | 改动 | 依据 |
|---|---|---|
| A | 决策层回到 0.4.2 内核，另加「第 7 轮起冻结主干 + 甲苯门控」与「强制乙醇/乙烯复核」；训练代码与 0.4.2 逐字节相同 | 0.4.13–0.4.15 的逐类护栏在真实轨迹上把三次净赚的交易全否掉，0.4.15 试运行 A 掉到 0.649；常规续训救甲苯必伤乙醛（0.756→0.284），是 6 类全参数续训的结构性权衡，靠选模只能在同一条曲线上挑点。本版把「救甲苯」与「保旧类」拆开：权重不动，只重拟一个二分类门控，且**只有门控在当轮验证集上严格更高才启用** |
| B | 推理路径换成「父 MLP + GBDT 头」加权混合：固定 210 棵树、不用验证集早停，预测为 `max(0, 0.95×GBDT(x) + 0.05×父MLP(x))` | 父 MLP 在轴承跨域上泛化不足（681.16），GBDT 对寿命尺度更稳（188.80）；5% 父权重在长寿命轴承上补 GBDT 的过预测，pooled 降到 185.14，且父检查点在每次前向中真实参与 |
| C | 未改动 | C 的平台指标已优于基线 6.33%，且首轮 200 epoch 上限经 v6/v7 回执验证可复现同一检查点 |

A 的三个开关与门控实现在 `app/a/contest_submission.py`（`A_TOLUENE_GATE` / `A_FREEZE_FROM` /
`A_ETHANOL_ETHYLENE` / `A_GATE_L2`，默认全开）。本版**没有**随包的 A 测试：0.4.15 那三份测试
对应的是已删除的 `guard.py` 与 epoch 筛选，留着会指向不存在的实现，所以一并移除；
A 的验证改为容器内跑真实 SDK 协议，记录见 [evidence/a/](evidence/a/README.md)。
B 的 GBDT 实现见 `app/b/baselines/gbdt.py`（397 行，纯 numpy，无 sklearn 依赖），
加权混合在 `app/b/baselines/rul.py` 的 `Predictor.predict`。

逐文件对照 0.4.2（sha256 前 8 位，镜像内比对）：

| 状态 | 文件 | 0.4.2 → 本版 |
|---|---|---|
| 改动 | `app/a/contest_submission.py` | `ab7f4ded` → `cfc6684a`（+211 / −10） |
| 改动 | `app/b/contest_submission.py` | `a113f7e2` → `85961513` |
| 改动 | `app/b/baselines/rul.py` | `34f92c0a` → `a46bbfab` |
| 改动 | `app/b/baselines/single.py` | `d6c38ca3` → `cd9ed79a`（w005b：单快照路径改走 `Predictor.predict`，父权重不再被绕过） |
| 新增 | `app/b/baselines/gbdt.py` | —（397 行） |
| 新增 | `.dockerignore`、`README-0.4.16.md`、`A-0.4.16.diff` | —（文档与构建卫生，不进镜像） |
| 未变 | `app/a/baselines/` 全部 7 个文件、`app/harness.py`、`app/contest_submission.py`、`app/c/contest_submission.py`、B 的其余 `baselines/` | 逐字节相同 |

**A 的训练代码与 0.4.2 一个字节都没变**，变的是提交层的一个文件。这张表可以直接用
`evidence/source-sha256.json` 与 0.4.2 镜像的 `sha256sum` 复算。

## 三、B 组当前的把握（本地证据，未经平台验证）

| 评估 | 协议 | 结果 |
|---|---|---:|
| 公开验证集（**提交口径**） | 1,679 行，3 根轴承（1_4 / 2_4 / 3_4），与训练轴承不重叠 | pooled RMSE **185.14**（`0.95×GBDT + 0.05×父MLP`） |
| 同上，纯 GBDT 对照 | 固定 210 棵树、无早停 | pooled RMSE 188.80，macro 152.39，worst 193.70 |
| 同上，早停 195 棵（历史口径） | 用当轮验证集早停 | pooled RMSE 187.54，MAE 139.95，bias −7.13 |
| 九折（按轴承留一） | 7,032 行，9 根训练轴承，用公开验证集选轮次 | pooled RMSE **1,039.2**，macro 517.6，worst 1,340.9 |
| 九折（乐观上界） | 同上，但用留出轴承自身选轮次 | pooled RMSE 932.0，macro 483.8，worst 1,098.3 |
| 流式回放 · 切分 B | 3 折叠 × 3 阶段 × 1 轮，逐轮对父模型 | 平均 **+65.03%**，最差阶段均值 **+50.55%**，最小 +36.58% |
| 流式回放 · 切分 A | 同上，阶段行数切点不同 | 平均 +62.55%，最差阶段均值 +35.85%，最小 **−12.42%** |

逐轴承的权重扫描（w = 0 ~ 0.20）见 [evidence/gbdt/blend_sweep.json](evidence/gbdt/blend_sweep.json)：
w=0.05 时 1_4 / 2_4 / 3_4 分别为 138.03 / 133.69 / 189.62，纯 GBDT 为 139.04 / 124.43 / 193.70。
**加权的收益全在长寿命 3_4，代价全在短寿命 2_4**——这两行是同一个取舍的两面。

**必须说清楚的不确定性**：188.80 与 1,039 差了 5.5 倍，差别只在「评的是哪几根轴承」。
九折里 `xjtu_Bearing3_1`（bias −756）、`3_2`（bias −825）是误差主体，都是长寿命轴承；
公开验证集的三根轴承寿命尺度较短。**本版在隐藏集上的 B 分数强依赖隐藏域轴承的寿命分布**，
这一点无法用本地数据消除。逐轴承明细与早停口径披露见
[evidence/gbdt/README.md](evidence/gbdt/README.md)。

0.4.2 的平台 B 是 489.166，本版**没有**新的平台数字，不宣称优于或劣于它。

## 四、A 组当前的把握（本地证据，未经平台验证）

A 用容器内的真实 SDK 协议跑（宿主把上传的候选解开、在公开验证集上真评分，不是空 metrics）：

| 项 | 结果 |
|---|---|
| 关掉两个开关，第 1 轮 | 候选 **0.911592403968842**，与平台回执 `fb2c2573` 第 1 轮 `0.9115924` **逐位一致** |
| 默认开，第 1 轮 | 候选 **0.923892**（+0.0123） |
| 默认开，第 2 轮 | 候选 0.921009 < 父 0.923892 → **保留父模型**（与 0.4.2 的决策相同） |
| 默认开，第 7 轮（冻结分支） | 门控 **0.576984** vs 常规续训 **0.923892** → **回退常规续训**，流程不报错 |
| 镜像 / 源码 | `/app` 30 个文件，与源码树 **30/30 逐字节一致** |

**+0.0123 不是门控带来的**：只关 `A_TOLUENE_GATE`、开着 `A_ETHANOL_ETHYLENE`，第 1 轮还是 0.923892。
这一分来自“每轮强制乙醇/乙烯逻辑回归复核”。要复现正式版必须**两个开关都关**。

**门控在公开包上必输，原因已定位**：公开训练集只有 batch 01（445 行），验证集是 batch 02（1,244 行），
天然跨批。门控在 batch 01 上训练误伤率 0.54%，换到 batch 02 就把 1,239 个非甲苯里的 85 个推成甲苯，
Macro-F1 从 0.714030 掉到 0.576984。这是设计时就记录的跨批失效，防护是“只有门控严格更高才选”。
**所以 0.4.16 的现实预期是：0.4.2 的常规续训 + 强制复核，A 隐藏分在 0.7753 量级，不宣称 0.79。**
若门控在某轮真的胜出，它是在跨批验证上赢的，那时才可采信。

**为什么不继续用 0.4.15**：它在平台试运行拿到 **A Macro-F1 0.649**，比正式版 0.7753 低 0.126。
根因是删掉了熔断——训练期护栏每轮判“无合格 epoch”，A 一轮不前进，提交的其实是父模型。
**为什么不用 0.4.9**：它的逐类护栏在 10 轮回执上只翻转第 8 轮，反事实估算 +0.0743 Macro（总分约 +0.47），
但那是推演；且它自带 `PATIENCE=2` 熔断，第 10 轮（提交那一轮）仍可能放行一个崩类候选。
本版不动决策规则，失败时退化的就是 0.4.2 本身，这是它比前两版更可控的地方。
完整实测、边界与复现命令见 [evidence/a/README.md](evidence/a/README.md)。

## 五、本地 2 核 / 4 GiB 十轮预检（0.4.2 的既有结论）

按正式评测的最低配置，用 0.4.2 镜像在只读、断网且设为 `--cpus=2 --memory=4g` 的容器内串行运行
A、B、C 各 10 轮。预检由本地测试桩返回大模型决策，后续阶段按平台回执的样本量模拟。

| 项 | 结果 |
|---|---|
| 串行总墙钟 | 338.9 秒（5 分 39 秒） |
| C 十轮墙钟 | 243.7 秒 |
| 峰值内存 | 860,450,816 字节（821 MiB） |
| C 首轮 | 200 epoch，24.67 秒，选中 1 个成员 |
| C 轮次超时 | 无（`c_timed_out = false`） |
| 内存超限 | 无 |

C 十轮所选产物均为单成员，第 6 轮按策略直接保留父模型。首轮公开验证 RMSE 复现为 46.1248。
[本地十轮预检 SwanLab](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk)

**本版没有重跑这个预检。** B 的 GBDT 头回放记录里整轮约 28 秒（`evidence/gbdt/*.log` 中的
`seconds` 字段，含候选取模），而 0.4.2 预检里 B 十轮合计仅 39.5 秒。按每轮 28 秒粗算，
B 十轮约 280 秒，总墙钟会从 338.9 秒升到 580 秒量级——**这是推算，不是实测**，
2 核配额下应当仍有余量，但没有整轮预检数据支撑。

## 六、构建

从赛事平台取得官方 `contest-harness-sdk-1.0.5.tar.gz`，放在仓库根目录的 `sdk/` 下：

```
sdk/contest-harness-sdk-1.0.5.tar.gz
sha256 bb5c616081de975d8f932a20cc00fd489e701e7585b69fdb52982bd669a305e6
```

构建前请核对 SDK 的 SHA-256。[赛事平台 SDK 1.0.5 下载](https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.5.tar.gz)

```sh
docker build --platform linux/amd64 -t zhixun-abc:0.4.16-agt .
docker run --rm --network none zhixun-abc:0.4.16-agt describe
docker save -o harness-abc-0.4.16-agt.tar zhixun-abc:0.4.16-agt
```

镜像入口为 `/app/harness.py`，分发逻辑在 `app/contest_submission.py`，三个任务的实现分别在
`app/a/`、`app/b/`、`app/c/`。`Dockerfile` 只 `COPY` 了 `app/` 下的代码，README 等文档不进镜像，
因此改写文档不会改变镜像内容与 tar 摘要。

镜像内自检（注意 ENTRYPOINT 是 `python3 /app/harness.py`，跑命令必须覆盖 entrypoint）：

```sh
# 三个任务都能被分发层导入
docker run --rm -w /app --entrypoint python3 zhixun-abc:0.4.16-agt -c \
  "import contest_submission as c; print(c.TASKS)"
# A：开关默认全开，关掉后应与正式版走同一路径
docker run --rm --entrypoint python3 zhixun-abc:0.4.16-agt -c \
  "import sys; sys.path.insert(0,'/app/a'); import contest_submission as a; print(a.TOLUENE_GATE, a.FREEZE_FROM, a.REVIEW)"
# B：加权融合与单快照路径
docker run --rm -w /app/b --entrypoint python3 zhixun-abc:0.4.16-agt -c "import contest_submission"
```

A 的行为验证要跑真实 SDK 协议（宿主真评分），本地记录与复现命令见
[evidence/a/README.md](evidence/a/README.md) 第 3、7 节。

## 七、设计要点

| 决策 | 依据 |
|---|---|
| B 保留父 MLP 并让它参与前向（5% 权重），再叠加 GBDT 头 | 平台按父产物 ID 续训；父权重真实参与而非只随包留存，避免「附带未使用父检查点」的合规问题 |
| B 的 GBDT 用纯 numpy 实现（397 行） | 镜像不允许额外二进制依赖；`numpy==2.5.5` 已在依赖内 |
| A 回到 0.4.2 的采纳规则（`after > before`），不做逐类否决 | 0.4.13–0.4.15 的护栏在真实轨迹上把三次净赚的交易全否掉，0.4.15 更因删熔断导致整段 hold、A 掉到 0.649；先用已被平台验证过的规则保底 |
| A 第 7 轮起冻结主干、只用最新批次重拟甲苯门控 | 6 类 softmax 全参数续训救甲苯必崩乙醛（0.756→0.284），是结构性权衡；冻结权重后旧类不动，门控只负责把甲苯找回来 |
| A 的门控必须跨批赢过常规续训才启用 | 门控是在训练批上拟合、验证批上比较的；跨批是最容易被过拟合放大的场景。本地实测门控 0.576984 vs 常规 0.923892，被正确拒绝，说明这道闸在工作 |
| C 首轮上限 200 epoch（此前 432） | 本地对照选中同一份检查点。v6 到 v7 的首轮平台训练耗时从 240.20 秒降至 124.86 秒，两次隐藏 RMSE 均为 52.6688 |
| BLAS 线程固定为 1 | 2 核下 1 线程与 2 线程的 15-epoch 墙钟都是约 1.42 秒，但 2 线程的 CPU 用时接近翻倍 |
| 在同一轮公开验证集上比较父模型和候选 | 使用平台返回的候选验证摘要选模；C 先在镜像内筛选并重载候选，再核对平台评分 |
| SwanLab 离线记录 | 每轮落一个 offline run 到 `$CONTEST_WORK/swanlab-logs`，赛后 `swanlab sync` 回放 |
| 父检查点完整性 | 加载时按平台清单解析文件并核对摘要。C 支持在可选成员缺失或摘要不符时使用主检查点 |

## 训练记录

逐轮父/候选分数、决策、耗时、B 组 GBDT 的完整评估与口径披露见 **[TRAINING-RECORD.md](TRAINING-RECORD.md)**。

在线记录（SwanLab，均为公开项目，未登录可直接打开）：

- [B 组 GBDT 辅助头（本次版本）](https://swanlab.cn/@jpc25/cpu-b-rul-harness/v1/wkgbyj/overview) —— `b-gbdt-stage-robust-20261129`，2026-11-29 15:45:12 起
- [B 组前期优化（队友 `jpc25` 的项目）](https://swanlab.cn/@jpc25/cpu-b-rul-harness)
- [0.4.2 的 C 首轮训练记录](https://swanlab.cn/@sxb/rsi-abc-harness/runs/s07xeuwh)
- [0.4.2 本地 2 核 / 4 GiB 十轮预检](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk)
- [0.4.1 联合方案本地复测](https://swanlab.cn/@sxb/rsi-abc-harness/runs/kvenydot)
- [B 任务本地三轮记录](https://swanlab.cn/@sxb/rsi-abc-harness/runs/abcbr12q/chart)

## 声明

- 提交表单声明的基础模型为 `Qwen/Qwen3.8-27B`（处于参数量不超过 27B 的限制内）。
- 基础模型参与选择当轮续训方案。独立预测入口加载选中的工业模型产物，对评测样本执行数值推理。
- 三项任务从平台下发的父检查点续训。训练使用当轮官方训练集，验证集用于选模和评分。
- B 组 GBDT 头不使用验证集早停：固定 210 棵树，拟合过程不读验证集标签，因此没有「提前看过答案」的口径问题，代价是 187.54 → 188.80。混合权重 0.05 在验证集上选出，属平台允许的选模，见
  [evidence/gbdt/README.md](evidence/gbdt/README.md) 第 2.2 节。
