# 三任务工业预测 Harness（0.4.7a-gbdt-w005b）

本仓库对应参赛镜像 `zhixun-abc:0.4.7a-gbdt-w005b`：一个 Linux/amd64 镜像同时承接 **A**（六类气体识别）、
**B**（轴承剩余寿命）、**C**（C-MAPSS 涡扇发动机剩余寿命）。三项任务都从平台下发的父检查点续训，
镜像内不携带任何预训练权重。

- 官方 Harness SDK：`1.0.5`
- 运行时依赖：`numpy==2.5.5`、`swanlab==0.10.6`（实验记录，离线落盘）
- 提交镜像 `harness.tar`：85,788,160 字节，SHA-256 `8fee7a1b5c03355d6788ff90526f6c9f65a298cb4f786e0a6e63f7f9d5405d1e`
- 源码清单：[evidence/source-sha256.json](evidence/source-sha256.json)，34 个文件，全部与镜像内文件逐字节一致

> **本版与 0.4.2 的关系**：0.4.2 有完整的平台回执；本版在 0.4.2 之上换掉了 **B 的推理头**、
> 把 **A 升级到 0.4.15**（逐类护栏 + epoch 级筛选 + 作用域隔离），**C 一个字没改**。
> 本版尚未取得平台回执，B 与 A 的变化只有本地证据。
> 下面把「平台回执」与「本地验证」分开列，不混写。
>
> **w005b 修的是什么**：w005 里 `app/b/baselines/single.py` 的 gbdt 分支直接调 `gbdt.predict()`，
> 而加权写在 `rul.py` 的 `Predictor.predict()` 里。两条路径因此分叉——`Predictor.predict` 父模型调用 1 次，
> `single.build` 父模型 **0 次**。平台若走单快照前向，候选包里那份父权重就又变成「附带未使用的检查点」。
> w005b 把 `single.py` 改为走 `model.predict()`：实测 `single.build` 由 200.0（父 0 次）变为 195.0（父 1 次），
> `w=0` 时仍短路为 200.0（父 0 次）。源码清单同步更新（`single.py` 哈希 `cd9ed79a…`）。
>
> **A 的版本溯源**：包内 A 是 **0.4.15**（`contest_submission.py` 749 行、`baselines/train.py`
> 354 行、含 `baselines/guard.py`、三份测试合计 184 条）。相对 0.4.9 的关键差别有三处：
> ① 采纳判定拆成纯函数 `decide_adoption(beats, train_eligible, guard_passed)` 三层与，**无旁路**；
> ② 训练期新增 epoch 级护栏，只在「通过逐类护栏」的 epoch 里选 Macro-F1 最高者，而不是全局最高；
> ③ 连续否决的计数按「同阶段 + 同父模型 + 同数据指纹」隔离，**0.4.9 里那个 2 轮后强制放行的熔断已删除**。

## 仓库结构

```
rsi-abc-harness-gbdt/
├── app/                          三任务实现，34 个文件，与镜像逐字节一致
│   ├── harness.py                入口（平台调用 describe / train / predict）
│   ├── contest_submission.py     任务分发
│   ├── a/                        A：气体识别（0.4.15；含 guard.py 与三份测试，184 条）
│   ├── b/                        B：轴承 RUL（含 baselines/gbdt.py）
│   └── c/                        C：发动机 RUL
├── Dockerfile                    只 COPY app/，文档不进镜像
├── sdk/                          SDK 放置处，contest-harness-sdk-*.tar.gz 不入库
├── evidence/
│   ├── receipts/                 平台回执原件（v5 对照 / v7 交付），可直接复算
│   ├── a/                        A 护栏：判据、epoch 筛选、容器验证、四份测试输出留档
│   ├── gbdt/                     B 的 GBDT：公开验证、九折、两切分回放与复现脚本
│   ├── source-sha256.json        34 个源码文件的摘要（与镜像逐字节一致）
│   └── b-preliminary-runs-2026-11-24_11-27.csv   B 组前期实验的离线导出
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
| A | 升级到 0.4.15：采纳层逐类护栏（健康类单轮跌幅上限 `min(0.10, 0.10 × 父值)`）+ **训练期 epoch 级筛选**（只在合格 epoch 里选最高 Macro-F1）+ 连续否决按「阶段/父模型/数据指纹」隔离 | 历史上有一轮用 Acetaldehyde、Ethanol 的召回换 Ethanol/Other 的小幅提升，杠杆约 12.5 倍，公开验证从 0.9391 掉到 0.8334；0.4.9 只能整轮拒绝，0.4.15 能在同一轮内改选不崩类的检查点 |
| B | 推理路径换成「父 MLP + GBDT 头」加权混合：固定 210 棵树、不用验证集早停，预测为 `max(0, 0.95×GBDT(x) + 0.05×父MLP(x))` | 父 MLP 在轴承跨域上泛化不足（681.16），GBDT 对寿命尺度更稳（188.80）；5% 父权重在长寿命轴承上补 GBDT 的过预测，pooled 降到 185.14，且父检查点在每次前向中真实参与 |
| C | 未改动 | C 的平台指标已优于基线 6.33%，且首轮 200 epoch 上限经 v6/v7 回执验证可复现同一检查点 |

A 的护栏代码在 `app/a/contest_submission.py`，判据抽在 `app/a/baselines/guard.py`
（采纳检查与 epoch 筛选共用同一份代码）；三份测试随镜像分发，合计 **184 条**：
`test_class_guard.py`（71）、`test_guard_epoch.py`（37，需挂载公开数据）、`test_plan_choice.py`（76）。
输出留档在 [evidence/a/](evidence/a/README.md)。B 的 GBDT 实现见
`app/b/baselines/gbdt.py`（397 行，纯 numpy，无 sklearn 依赖），
加权混合在 `app/b/baselines/rul.py` 的 `Predictor.predict`。

逐文件对照 0.4.2（sha256 前 8 位，镜像内比对）：

| 状态 | 文件 | 0.4.2 → 本版 |
|---|---|---|
| 改动 | `app/a/contest_submission.py` | `ab7f4ded` → `31726746` |
| 改动 | `app/a/baselines/train.py` | `61fcee30` → `b9adb760` |
| 改动 | `app/b/contest_submission.py` | `a113f7e2` → `85961513` |
| 改动 | `app/b/baselines/rul.py` | `34f92c0a` → `a46bbfab` |
| 改动 | `app/b/baselines/single.py` | `d6c38ca3` → `cd9ed79a`（w005b：单快照路径改走 `Predictor.predict`，父权重不再被绕过） |
| 新增 | `app/a/baselines/guard.py` | —（护栏判据，采纳与 epoch 筛选共用） |
| 新增 | `app/a/test_class_guard.py` | —（71 条） |
| 新增 | `app/a/test_guard_epoch.py` | —（37 条） |
| 新增 | `app/a/test_plan_choice.py` | —（76 条） |
| 新增 | `app/b/baselines/gbdt.py` | —（397 行） |
| 未变 | `app/harness.py`、`app/contest_submission.py`、`app/c/contest_submission.py`、A 的其余 `baselines/`、B 的其余 `baselines/` | 逐字节相同 |

只有 5 个文件有变化、5 个新增，其余 24 个与 0.4.2 逐字节相同。这张表可以直接用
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

| 项 | 结果 |
|---|---|
| 真实 10 轮反事实回放（平台回执 `fb2c2573` 的逐类召回，采纳层判据） | 10 轮里**只有第 8 轮**从「采纳」翻成「保留」，其余 9 轮决策不变 |
| 被翻转的第 8 轮 | Macro-F1 是升的（0.776507 → 0.814167），但 Acetaldehyde 0.756→0.284（−0.472）、Ethanol 0.934→0.690（−0.244）；单类损失 / 总分收益 = **12.5 倍** |
| 容器诚实场景（默认护栏，2 轮） | 父 0.714030 → 候选 **0.911592 采纳**；第 2 轮 0.911592 vs 0.910348 → **保留父模型** |
| 容器与平台一致性 | 第 1 轮 0.7140297 → 0.9115924，与正式回执**逐位相同**（含逐类召回） |
| epoch 级筛选 | 只在「通过逐类护栏」的 epoch 里选 Macro-F1 最高者。不触发护栏时与「全局最高」是同一个检查点，本场景两轮结果逐位不变 |
| 连续否决 | 按「同阶段 + 同父模型 + 同数据指纹」隔离计数，跨条件的历史记录不计入；连续 4 轮被拒时按 `standard → balanced → balanced_gain → gentle` 换方案，**护栏始终不放行** |
| 测试 | `test_class_guard` 71 条 + `test_guard_epoch` 37 条 + `test_plan_choice` 76 条 = **184 条，全部通过** |

A 的护栏是**止损**，不是增益：正常轮次上它的决策与不加护栏完全一致（10 轮里只翻转 1 轮），
只在候选会拿健康类去换总分时才改变决定。所以 A 的平台分数预期不变，仍以 0.7753 为参照。

**0.4.9 里的熔断已删除。** 那一版在连续 2 轮被否决后，第 3 轮会强制放行（`bypassed=true`），
且 `streak` 只按顺序累计、不区分数据阶段与父模型——跨阶段时可能放行本应被拦的候选。
0.4.15 取消了这条旁路：采纳判定是 `decide_adoption(beats, train_eligible, guard_passed)` 三层与，
没有任何分支能跳过其中一层；连续否决只用于**改变下一轮试哪个方案**，不用于解除护栏。
另外，训练报告缺少训练期护栏结论时，本版按「无证据即不可采纳」保守 hold；若是 `train.py`
因拿不到逐类召回参考而主动降级，则只解除训练期这一层、候选层照常判定，并在回执里标
`class_guard_degraded=true`。完整判据、边界与容器验证见 [evidence/a/README.md](evidence/a/README.md)。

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
docker build --platform linux/amd64 -t zhixun-abc:0.4.7a-gbdt-w005b .
docker run --rm --network none zhixun-abc:0.4.7a-gbdt-w005b describe
docker save -o harness-abc-0.4.7a-gbdt-w005b.tar zhixun-abc:0.4.7a-gbdt-w005b
```

镜像入口为 `/app/harness.py`，分发逻辑在 `app/contest_submission.py`，三个任务的实现分别在
`app/a/`、`app/b/`、`app/c/`。`Dockerfile` 只 `COPY` 了 `app/` 下的代码，README 等文档不进镜像，
因此改写文档不会改变镜像内容与 tar 摘要。

镜像内自检（注意 ENTRYPOINT 是 `python3 /app/harness.py`，跑测试必须覆盖 entrypoint）：

```sh
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_class_guard.py   # 71 条
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_plan_choice.py   # 76 条
docker run --rm -w /app/b --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b -c "import contest_submission"
```

`test_guard_epoch.py`（37 条）需要公开数据，挂载 `packages/A` 并设置 `A_PACKAGES` 后才跑：

```sh
docker run --rm --user root -e A_PACKAGES=/w/packages/A -v "$PWD":/w \
  -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_guard_epoch.py
```

## 七、设计要点

| 决策 | 依据 |
|---|---|
| B 保留父 MLP 并让它参与前向（5% 权重），再叠加 GBDT 头 | 平台按父产物 ID 续训；父权重真实参与而非只随包留存，避免「附带未使用父检查点」的合规问题 |
| B 的 GBDT 用纯 numpy 实现（397 行） | 镜像不允许额外二进制依赖；`numpy==2.5.5` 已在依赖内 |
| A 护栏只拦「健康类」且用相对跌幅 | 崩健康类的代价远大于换来的小幅提升；相对跌幅避免高召回类被绝对阈值误伤 |
| A 在训练期按 epoch 选检查点 | 整轮拒绝会丢掉「同一轮里本有不崩类的 epoch」；只在合格 epoch 里取最高分，等于把护栏前移到选模环节 |
| A 取消熔断、连续否决只换方案 | 强制放行会让「宁可 hold」失效，且跨阶段计数会把别的阶段/父模型的否决算进来；换方案同样能避免锁死 |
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
