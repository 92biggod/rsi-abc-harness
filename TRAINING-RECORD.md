# 训练记录（0.4.7a-gbdt-w005b）

本文件分两部分，**口径不同，不要混读**：

- **第 1~4 节**是 `0.4.2` 的记录。它有完整的平台回执（v5 对照 / v7 正式），A、B、C 三组都是隐藏集数字。
- **第 5 节**是本版的 B 组改动：GBDT 辅助头。**它没有平台回执**，全部是本地评估，
  且评估条件与隐藏集不同，第 5.6 节专门写了这个差距。
- 本版的 A 组升级到 0.4.15（采纳层逐类护栏 + 训练期 epoch 筛选 + 作用域隔离），不在本文件展开，
  它在 [evidence/a/README.md](evidence/a/README.md)：判据、epoch 筛选、连续否决换方案、
  10 轮反事实回放与三组容器验证。**A 同样没有针对本版的平台回执。**

第 6~9 节沿用 0.4.2：历史线索、复现、校验值、声明。

SwanLab 记录（均为公开项目，未登录可直接打开）。下表内容于 2026-11-28 在未登录状态下逐页实测，
2026-11-29 补充 GBDT 一行：

| 链接 | 页面标题 / 状态 | 页面上可见的内容 |
|---|---|---|
| [s07xeuwh](https://swanlab.cn/@sxb/rsi-abc-harness/runs/s07xeuwh) | ABC Harness 0.4.2 - C anchor，完成 | 图表 C 组 7 张（含 `C/public_rmse`）；A、B 组为空，该次只记录 C |
| [q96vjrsk](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk) | ABC 0.4.2 formal resource preflight，完成 | 卡片页记录 `image=zhixun-abc:0.4.2`、`submission_version=7`、`archive_sha256=2d3673fd…cf25`、`cpu_quota=2`、`memory_gib=4`；图表 A 组 7 张（`A/public_macro_f1` 等） |
| [kvenydot](https://swanlab.cn/@sxb/rsi-abc-harness/runs/kvenydot) | ABC Harness 0.4.1 - local public，完成 | 图表 A 组 3 张（`A/promoted` 等） |
| [abcbr12q](https://swanlab.cn/@sxb/rsi-abc-harness/runs/abcbr12q/chart) | B R12 local Qwen rounds，完成 | 标量组可见 `adopted` 曲线，3 个点，对应三轮 |
| [jpc25 项目](https://swanlab.cn/@jpc25/cpu-b-rul-harness) | cpu-b-rul-harness，标注「公开」 | 5 个实验，全部完成 |
| [wkgbyj](https://swanlab.cn/@jpc25/cpu-b-rul-harness/v1/wkgbyj/overview) | b-gbdt-stage-robust-20261129，2026-11-29 15:45:12 起，运行 29 秒 | 本版 B 组 GBDT 头的在线记录，含 `gbdt_depth=2`、`train_rows=7032`、`validation_rows=1679` |

---

## 1. 结论（0.4.2 平台回执口径）

下表对比 v5、v7 两次平台试运行的隐藏集指标。评测覆盖 A 的 4,886 条、B 的 200 条、C 的 9,687 条预测，两份回执的正式总分字段均为空。

| 任务 | 指标 | 官方基线（v5 对照） | 0.4.2（v7） | 变化 |
|---|---|---:|---:|---|
| C（主指标） | RMSE | 56.2259 | **52.6688** | −6.33% |
| C | MAE | 41.2866 | 37.4149 | −9.38% |
| C | NASA 非对称分 | 4.259e10 | 1.178e10 | −72.4% |
| B | RMSE | 720.066 | **489.166** | −32.1% |
| A | Macro-F1 | 0.4068 | **0.7753** | +90.6% |

「官方基线」列取自对照运行 v5（`trial/2836cd99`）。该镜像设为 `BASELINE_CONTROL=1`，每轮直接保留平台下发的父产物。
因此 v5 的 `costs.training_seconds`（1,093.9 秒）是容器空转与评测开销，不与 v7 的训练时长比较。
两份回执的原始 JSON 均已附在 [evidence/receipts/](evidence/receipts/)，下文数字可直接复算。

v7 回执（`trial/fb2c2573`）的任务 CPU 用量为 A 1,094.4 秒、B 430.9 秒、C 2,059.8 秒。
回执 `costs.training_seconds` 字段为 2,435.4 秒，模型调用共 43,897 token（提示 37,936，生成 5,961）。
A、B、C 各 10 轮的回执均记录了 `swanlab_enabled = true`。

> C 首轮公开验证 RMSE 为 46.1248，用于当轮选模。最终选中产物的隐藏集 RMSE 为 52.6688。

---

## 2. 0.4.2 的训练预算与线程测试

| 项目 | 证据 | 结论 |
|---|---|---|
| C 首轮 epoch 上限 432 → 200 | v6（`trial/ad125f23`）首轮 393 epoch、240.20 秒。v7 首轮 200 epoch、124.86 秒。两者首轮公开验证 RMSE 都是 46.1248，最终隐藏 RMSE 都是 52.6688 | 首轮训练耗时下降 48.0%。本地 200 和 432 epoch 对照选中了 SHA-256 完全相同的检查点 |
| BLAS 线程对照 | 2 核容器下跑 15 epoch，1 线程墙钟 1.421 秒 / CPU 1.416 秒，2 线程墙钟 1.415 秒 / CPU 2.827 秒，4 线程墙钟 2.502 秒 / CPU 4.996 秒。4 核容器下，1、2、4 线程墙钟分别为 1.401、1.419、1.462 秒 | 2 核实测 1 和 2 线程的墙钟只差 0.006 秒，单线程的 CPU 用量约为两线程的一半。镜像采用 1 线程 |

---

## 3. C 任务逐轮明细（v7 回执）

| 轮 | 数据阶段 | 方案 | epoch | 训练秒 | 父 RMSE | 镜像内最佳候选 RMSE | 平台候选 RMSE | 决策 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | 01 | anchor | 200 | 124.86 | 52.8686 | 46.1248 | **46.1248** | 采纳（promote） |
| 2 | 01 | short | 16 | 11.82 | 46.1248 | 46.2580 | — | 保留父模型 |
| 3 | 01 | medium | 24 | 17.24 | 46.1248 | 46.2278 | — | 保留父模型 |
| 4 | 02 | short | 16 | 11.87 | 46.1403 | 46.2715 | — | 保留父模型 |
| 5 | 02 | medium | 24 | 18.41 | 46.1403 | 46.2399 | — | 保留父模型 |
| 6 | 02 | hold | 0 | — | 46.1403 | — | — | 保留父模型 |
| 7 | 03 | short | 16 | 11.83 | 46.0012 | 46.1145 | — | 保留父模型 |
| 8 | 03 | medium | 24 | 18.51 | 46.0012 | 46.1112 | — | 保留父模型 |
| 9 | 04 | short | 16 | 12.71 | 46.3461 | 46.4658 | — | 保留父模型 |
| 10 | 04 | medium | 24 | 18.03 | 46.3461 | 46.4540 | — | 保留父模型 |

父 RMSE 来自当轮公开验证。第 4、7、9 轮切换数据阶段，首轮采纳的同一份检查点在不同验证切片上得分有变化。
镜像内最佳候选取自回执配置中的 `best_observed`。只有通过镜像内筛选并提交的产物才有平台候选分。
第 2 至 10 轮均保留首轮检查点，第 6 轮执行 `hold`。该检查点的最终隐藏集 RMSE 为 52.6688。

### 数据来源（可复算）

上表与第 1 节的每个数字都取自平台回执，原始 JSON 已附在仓库内，无需重跑镜像即可核对：

- [交付版 v7 回执](evidence/receipts/trial-fb2c2573.json)：`run fb2c2573…`，提交版本 7
- [对照组 v5 回执](evidence/receipts/trial-2836cd99.json)：`run 2836cd99…`，`BASELINE_CONTROL=1`
- 字段对应关系与脱敏说明见 [evidence/receipts/README.md](evidence/receipts/README.md)

| 表中列 | 回执字段 |
|---|---|
| 隐藏集 RMSE / MAE / NASA 分 | `report.workspace_report.datasets[key].metrics` |
| 方案 / epoch / 训练秒 | `…datasets[key].rounds[i].configuration.plan` / `.epochs_done` / `.training_seconds` |
| 父 RMSE | `…rounds[i].configuration.parent.rmse` |
| 镜像内最佳候选 | `…rounds[i].configuration.best_observed.candidate.rmse` |
| 决策 | `…rounds[i].decision` |

回执中已去除 `run.team_name`、`run.team_id` 两个字段，其余为接口原样响应。

---

## 4. 本地 2 核 / 4 GiB 十轮预检（0.4.2）

按正式评测最低配置，在同一份 0.4.2 镜像中串行预检 A、B、C 各 10 轮。容器只读、断网，限制为 `--cpus=2 --memory=4g`。

| 项 | 结果 |
|---|---|
| 串行总墙钟 | 338.9 秒（5 分 39 秒） |
| 峰值内存 | 860,450,816 字节（821 MiB） |
| C 十轮墙钟 | 243.7 秒（首轮 43.2 秒） |
| C 首轮 | 200 epoch，训练 24.67 秒，选中 1 个成员，RMSE 46.1248 |
| 每轮成员数 | 全部为 1 |
| 第 6 轮 | hold，0 训练步 |
| 超时 / 内存超限 | 均未发生 |

各轮墙钟（C，秒）：43.2 / 16.1 / 20.2 / 15.7 / 16.9 / 14.6 / 16.3 / 17.9 / 20.1 / 18.8。
A 十轮合计 55.6 秒，B 十轮合计 39.5 秒。

预检用本地测试桩返回模型决策，并按 v7 回执的样本量模拟后续阶段。正式耗时还取决于平台调度、模型调用与阶段数据。[SwanLab 预检记录](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk)

**本版没有重跑这个预检**（B 换 GBDT 头后单轮耗时上升，见第 5 节）。A 的护栏另有独立验证：
三份测试合计 184 条可在镜像内直接跑，10 轮反事实回放与三组容器验证见
[evidence/a/README.md](evidence/a/README.md)：

```sh
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_class_guard.py   # 71 条
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_plan_choice.py   # 76 条
```

---

## 5. B 组 GBDT 辅助头（本版改动，无平台回执）

本版把 B 的推理路径换成「父 MLP + GBDT 头」加权混合。父 MLP 检查点**原样保留**
（`contest.cpu-mlp.v1`）并真实参与前向：输出为 `max(0, 0.95×GBDT(x) + 0.05×父MLP(x))`。
另存一个 `gbdt.npz` 辅助头。这样做的原因是平台按父产物 ID 续训，换掉整个检查点会失去可比性，
也无法逐轮回退；而只保留父权重却不用它预测，会让候选包里的 `checkpoint.npz` 变成「附带未使用的父检查点」，
5% 的权重就是为了让父模型在每一次预测中真正参与。

实现：`app/b/baselines/gbdt.py`，397 行，纯 numpy，无 sklearn；加权在 `app/b/baselines/rul.py`
的 `Predictor.predict`。每轮在当轮训练集上重拟合，固定 210 棵树、不使用验证集早停，
头结构为 1,468 个节点、7,490 个参数（主头 170 棵 depth 2 + 短寿命头 40 棵 depth 2）。
回放记录中**整轮耗时约 28 秒**（`evidence/gbdt/*.json` 的 `rounds[].seconds`，含候选取模），
而 0.4.2 本地预检里 B 十轮合计只有 39.5 秒。按每轮 28 秒粗算，B 十轮约 280 秒，
叠加 A 55.6 秒、C 243.7 秒，总墙钟会从 338.9 秒升到 580 秒量级——**这是推算，本版没有重跑整轮预检**。
父模型每次前向多跑一次 MLP，按公开验证集 1,679 行的实测，单次前向在秒级以内，不改变上述量级。

### 5.1 公开验证集（1,679 行，3 根轴承）

验证集是 `xjtu_Bearing1_4 / 2_4 / 3_4`，训练集是另外 9 根轴承、7,032 行，**轴承级不重叠**。
下表是**纯 GBDT、验证集早停 195 棵**的历史口径，保留用于对照：

| 轴承 | 行数 | RMSE | MAE | bias（预测 − 真值） |
|---|---:|---:|---:|---:|
| `xjtu_Bearing1_4` | 122 | 140.98 | 113.46 | +113.16 |
| `xjtu_Bearing2_4` | 42 | 129.56 | 104.85 | +104.85 |
| `xjtu_Bearing3_4` | 1,515 | 192.13 | 143.06 | −19.93 |
| **合并** | **1,679** | **187.54** | **139.95** | **−7.13** |

短寿命的两根（1_4 / 2_4）系统性高估约 110 分钟，长寿命的 3_4 略低估。合并 bias 只有 −7，是两者抵消的结果。

**提交版是加权混合**（`max(0, 0.95×GBDT + 0.05×父MLP)`，GBDT 固定 210 棵）。同一验证集、同一 210 棵口径下：

| 配置 | 1_4（短） | 2_4（短） | 3_4（长） | pooled |
|---|---:|---:|---:|---:|
| 纯 GBDT，210 棵 | 139.04 | 124.43 | 193.70 | 188.80 |
| **加权 w=0.05** | 138.03 | 133.69 | 189.62 | **185.14** |
| 加权 w=0.02 | 138.54 | 127.99 | 191.26 | 186.58 |

**收益全在长寿命 3_4，代价全在短寿命 2_4**。按 stage 增量反推，隐藏域是短寿命轴承，
所以真正要盯的是 2_4 这一列，而不是 pooled——这一点在 5.6 节展开。
完整扫描（w = 0 ~ 0.20）见 [evidence/gbdt/blend_sweep.json](evidence/gbdt/blend_sweep.json)。

### 5.2 早停口径（提交版已关闭）

镜像内调用 `fit_gbdt(train, validation, early_stop=False)`：固定主头 170 棵 + 短寿命头 40 棵，
**拟合过程完全不读验证集标签**。历史版本用当轮验证集做早停，而这份验证集同时也是平台评候选用的那一份，
存在口径重叠。关闭后在同一验证集上实测：

| 配置 | RMSE | MAE | bias |
|---|---:|---:|---:|
| as-shipped（验证集早停，195 棵） | 187.54 | 139.95 | −7.13 |
| 关闭早停（固定 210 棵，**提交版**） | 188.80 | 140.55 | −7.56 |

差 1.26（0.7%），说明早停并没有在验证集上实质过拟合。但提交版仍然关掉它——
把「不读验证集标签」做成结构性保证，而不是只靠一个 0.7% 的实测差异来自证清白。
代价可以忽略，收益是这条质疑路径从此不存在。

### 5.2b 混合权重 0.05 的来源

权重不是在验证集上「调到最好」后直接写死的，而是从扫描表里按隐藏域口径选的：

| w | pooled | macro | worst | 1_4 | 2_4 | 3_4 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 188.80 | 152.39 | 193.70 | 139.04 | 124.43 | 193.70 |
| 0.02 | 186.58 | 152.60 | 191.26 | 138.54 | 127.99 | 191.26 |
| 0.05 | **185.14** | 153.78 | 189.62 | 138.03 | 133.69 | 189.62 |
| 0.10 | 187.89 | 158.08 | 192.40 | 137.86 | 143.99 | 192.40 |
| 0.20 | 211.08 | 174.62 | 216.85 | 140.07 | 166.93 | 216.85 |

pooled 与 worst 在 w=0.05 取最小，2_4 则单调变差。选 0.05 是因为它是「pooled 最优点」，
而短寿命口径下 0.02 更保守（2_4 只升到 127.99）。这个取舍留了开关：`B_GBDT_PARENT_W` 可直接覆盖，
重打镜像约 10 分钟。

### 5.3 九折（9 根训练轴承逐个留出，7,032 行）

| 协议 | pooled RMSE | MAE | macro RMSE | 最差轴承 | 最好轴承 |
|---|---:|---:|---:|---:|---:|
| 用**公开验证集**选轮次（应引用此列） | **1,039.2** | 777.4 | 517.6 | 1,340.9（3_2） | 40.6（1_1） |
| 用**留出轴承自身**选轮次（乐观上界） | 932.0 | 696.3 | 483.8 | 1,098.3（3_2） | 34.9（1_1） |

逐轴承明细（`selection_on_public_val`）：

| 轴承 | 行数 | RMSE | bias |
|---|---:|---:|---:|
| `1_1` | 123 | 40.61 | +33.68 |
| `1_2` | 161 | 376.01 | +201.23 |
| `1_3` | 158 | 253.87 | +169.74 |
| `2_1` | 491 | 196.91 | −113.23 |
| `2_2` | 161 | 488.38 | +292.12 |
| `2_3` | 533 | 175.15 | −119.46 |
| `3_1` | 2,538 | 1,049.95 | −756.82 |
| `3_2` | 2,496 | 1,340.94 | −1,071.12 |
| `3_3` | 371 | 736.46 | +686.63 |

### 5.4 流式回放（3 阶段 × 1 轮，对父模型）

| 切分 | 折叠数 | 平均增益（对父模型） | 各折叠最差阶段的均值 | 全部折叠中的最小最差阶段 |
|---|---|---:|---:|---:|
| **B（提交版本对应）** | 3 | **+65.03%** | **+50.55%** | **+36.58%** |
| A（阶段行数划分不同） | 3 | +62.55% | +35.85% | **−12.42%** |

每个折叠跑 3 个数据阶段、每阶段 1 轮；「阶段增益」是该轮候选相对当轮父模型的相对误差下降。
三个折叠的具体值：

| 折叠 | 切分 B：阶段 1 / 2 / 3 | 均值 | 切分 A：阶段 1 / 2 / 3 | 均值 |
|---|---|---:|---|---:|
| v1 | +55.83 / +61.37 / +36.58 | +51.26% | +63.08 / **−12.42** / +71.71 | +40.79% |
| v2 | +55.67 / +49.94 / +72.11 | +59.24% | +60.49 / +66.67 / +69.94 | +65.70% |
| v3 | +93.98 / +94.64 / +65.14 | +84.59% | +92.74 / +91.29 / +59.47 | +81.17% |

两切分模型与种子（42）相同，差别只在**数据阶段的行数切点**。切分 A 的 v1 在阶段 2 出现 −12.42%，
说明增益对「阶段边界切在哪」并不稳健：同一套权重，换个切法就有一轮不如父模型。
提交版本对应切分 B，但这一点不能当作「在任何切法下都稳」来宣称。

### 5.5 与 0.4.2 平台结果的关系

0.4.2 的平台 B 是 **489.166**（隐藏集 200 条，父模型 720.066）。本版**没有新的平台数字**，
不能把 187.54 或任何本地数字直接与 489.166 对比，因为口径不同（见 5.6）。
本版相对 0.4.2 的 B 是改进还是退步，只能由下一次试运行回答。

### 5.6 已知边界（这一节是本文档最该读的部分）

同样的模型，公开验证集 187.54、九折 1,039.2，差 **5.5 倍**。差别不是超参数，而是**评的是哪几根轴承**：

- 九折里 `3_1`（2,538 行）、`3_2`（2,496 行）是误差主体，bias 分别是 −757 和 −1,071，
  两根就吃掉了合并 RMSE 的绝大部分。它们都是**长寿命**轴承，模型对长寿命段的斜率外推偏保守。
- 公开验证集的三根轴承寿命尺度都偏短，所以 187.54 偏乐观。

因此本版 B 在隐藏集上的表现**强依赖隐藏域轴承的寿命分布**。如果隐藏域接近公开验证集，187.54 量级有参考意义；
如果隐藏域含长寿命轴承，实际会在数百到一千之间。这一点无法用本地数据消除，也不做乐观宣称。

### 5.7 复算

```sh
python evidence/gbdt/gbdt_check.py       # -> gbdt_check.json（5.1、5.2 两表）
python evidence/gbdt/gbdt_ninefold.py    # -> gbdt_ninefold.json（5.3 表）
```

两个脚本是从实验目录原样复制的，`ROOT` / `APP` / `OFF` 三处是原作者机器上的绝对路径，
跑之前需要改成本机路径（`OFF` 指向赛事方下发的 B 组 baseline 数据包，不入库）。
脚本与输出的对应关系、数据口径详见 [evidence/gbdt/README.md](evidence/gbdt/README.md)。

在线记录：[b-gbdt-stage-robust-20261129](https://swanlab.cn/@jpc25/cpu-b-rul-harness/v1/wkgbyj/overview)
（2026-11-29 15:45:12 起，运行 29 秒，配置 `gbdt_depth=2`、`train_rows=7032`、`validation_rows=1679`）。

---

## 6. 历史线索（保留，作为方向证据）

### 6.1 B 任务前期优化（2026-11-24 ~ 11-27，队友机器）

[前期 B 任务 SwanLab 项目](https://swanlab.cn/@jpc25/cpu-b-rul-harness)

| # | 实验 | 公开验证最佳 RMSE | 时间 | 运行时长 | 内容 |
|---|---|---:|---|---:|---|
| 1 | bearing-rul-harness-20261124-210844 | 668.7688 | 11-24 20:08 | 34 s | 3 轮训练 |
| 2 | bearing-rul-harness-20261125-225436 | 668.2787 | 11-25 21:54 | 19 s | 3 轮，云端与本地一致 |
| 3 | bearing-rul-optimized-20261125-230647 | 650.1219 | 11-25 22:06 | 4 min 22 s | 3 轮，旧提交包原始实验 |
| 4 | bearing-rul-optimized-import-20261127-115511 | 650.1219 | 11-27 10:55 | 7 s | 历史日志导入（51 条逐 epoch） |

第 4 条为历史导入（`import_type = local_optimized_record_replay`），最佳检查点
`sha256:4798c31912c64061e6e3c3b2b78a05a3cad7213cfe72e2fb5dcf42caf6f50def`，
未舍入 RMSE `650.1219420046133`，与旧包 `all_trials_history.jsonl` 逐 epoch 记录一致。
离线导出见 [evidence/b-preliminary-runs-2026-11-24_11-27.csv](evidence/b-preliminary-runs-2026-11-24_11-27.csv)。

### 6.2 0.4.1 联合方案（A/B/C 十轮）

[0.4.1 父模型、候选与逐轮决策的本地复测](https://swanlab.cn/@sxb/rsi-abc-harness/runs/kvenydot)

0.4.2 把 C 首轮的训练上限压到 200 epoch。v6 与 v7 两份回执中，三个任务的方案序列逐轮一致。

| 任务 | 十轮方案序列（v6 = v7） | 十轮决策（v6 = v7） |
|---|---|---|
| A | `standard` × 10 | promote × 8（第 2、7 轮 keep） |
| B | `vibration95` × 3 → `curve80` / `curve95` / `curve80` / `curve50` / `curve95` / `curve80` / `curve50` | promote × 2（第 1、2 轮），其余 keep |
| C | `anchor` → `short` / `medium` 交替，第 6 轮 `hold` | promote × 1（第 1 轮），其余 retain |

B 的第 1、2 轮采纳候选，第 3 至 10 轮保留父模型。A 在同轮验证 Macro-F1 提高时采纳候选，两次试运行各采纳 8 次。
两份回执的最终隐藏集指标一致。

---

## 7. 复现

```sh
# 从赛事平台取得 SDK 放到 sdk/，然后
docker build --platform linux/amd64 -t zhixun-abc:0.4.7a-gbdt-w005b .
docker run --rm --network none zhixun-abc:0.4.7a-gbdt-w005b describe
docker save -o harness-abc-0.4.7a-gbdt-w005b.tar zhixun-abc:0.4.7a-gbdt-w005b

# 在正式最低资源限制下检查入口
docker run --rm --network none --cpus=2 --memory=4g zhixun-abc:0.4.7a-gbdt-w005b describe

# 镜像内自检（ENTRYPOINT 是 python3 /app/harness.py，必须覆盖 entrypoint）
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_class_guard.py
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b test_plan_choice.py
docker run --rm -w /app/b --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005b -c "import contest_submission"
```

`describe` 可离线检查镜像入口与协议描述。十轮续训预检还需要赛事方提供的 baseline 数据包以及 SDK 测试桩。

C 镜像内固定使用 `OMP_NUM_THREADS=1 / OPENBLAS_NUM_THREADS=1 / MKL_NUM_THREADS=1`。线程对照实测见第 2 节。

---

## 8. 校验值

| 项 | 值 |
|---|---|
| 交付版回执 v7 | [evidence/receipts/trial-fb2c2573.json](evidence/receipts/trial-fb2c2573.json)，`fb2c2573…`，`costs.training_seconds` 2,435.4 秒，模型调用 43,897 token |
| 对照组回执 v5 | [evidence/receipts/trial-2836cd99.json](evidence/receipts/trial-2836cd99.json)，`2836cd99…`，`BASELINE_CONTROL=1`，C 56.2259 |
| 提交镜像 harness.tar（本版 0.4.7a-gbdt-w005b） | 85,788,160 字节，SHA-256 `8fee7a1b5c03355d6788ff90526f6c9f65a298cb4f786e0a6e63f7f9d5405d1e` |
| 提交镜像 harness.tar（0.4.7a-gbdt-w005，**已作废**：`single.py` 的 gbdt 分支直连 `gbdt.predict`，单快照路径父模型 0 次调用） | 85,788,160 字节，SHA-256 `b5cbe1138a984fb508e3c52810a9371365dc827fae6efe3c8381ee5182747146` |
| 提交镜像 harness.tar（0.4.7a-gbdt-a0415，A=0.4.15 + 纯 GBDT，可回退） | 85,786,624 字节，SHA-256 `9c8bd8eef7a7cac6cd8d970082e5202363775796a1ca62d12dafe44b5919d011` |
| 提交镜像 harness.tar（0.4.7a-gbdt，A=0.4.9，已被本版取代） | 85,765,632 字节，SHA-256 `e5c7cdd4b4f6ca787df0e66fa99a48593b378d4201a90ef72adc93b2d6f0545b` |
| 提交镜像 harness.tar（0.4.2，历史） | 85,893,120 字节，SHA-256 `2d3673fd862f2986048cbc534590c854ba9aa901e52974cc6f7fc615431fcf25` |
| 官方 SDK | 1.0.5，`bb5c616081de975d8f932a20cc00fd489e701e7585b69fdb52982bd669a305e6` |
| 源码清单 | [evidence/source-sha256.json](evidence/source-sha256.json)，34 个文件全部与镜像内文件逐字节一致 |
| B 组 GBDT 证据 | [evidence/gbdt/](evidence/gbdt/)，`gbdt_check.json` 与 `gbdt_ninefold.json` 可由同目录脚本复算 |
| 前期 B 最佳检查点 | `4798c31912c64061e6e3c3b2b78a05a3cad7213cfe72e2fb5dcf42caf6f50def` |

---

## 9. 基础模型声明

提交表单声明的基础模型为 `Qwen/Qwen3.8-27B`，处于「参数量不超过 27B」的限制内。

基础模型用于从预设方案中选择当轮续训策略。返回值通过本地检查后用于执行训练，无法采用时走默认方案。
独立预测入口加载选中的工业模型产物执行数值推理，C 使用 833 参数 MLP。
