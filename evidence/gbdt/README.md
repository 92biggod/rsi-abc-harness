# B 组 GBDT 辅助头的验证记录

本目录支撑 [../../TRAINING-RECORD.md](../../TRAINING-RECORD.md) 第 5 节（B 组 GBDT 头）。
所有数字均由本目录内的脚本产出，脚本与输出一一对应，产物为同一次运行的原始落盘。

镜像对应 `zhixun-abc:0.4.7a-gbdt-w005`；`app/b/baselines/gbdt.py` 即本目录脚本导入的那个模块
（`evidence/source-sha256.json` 中有它的摘要，可与镜像内文件复算比对）。

## 1. 文件

| 文件 | 内容 | 引用位置 |
|---|---|---|
| `gbdt_check.py` / `.json` / `.log` | 公开验证集（1,679 行）上的逐轴承误差；含一次早停敏感性对照 | TRAINING-RECORD 5.1、5.2 |
| `blend_sweep.py` / `.json` | 固定 210 棵口径下的父- GBDT 权重扫描（w = 0 ~ 0.20，逐轴承） | TRAINING-RECORD 5.1、5.2b |
| `gbdt_ninefold.py` / `.json` / `.log` | 训练集 7,032 行按 9 个轴承留一，两种选模协议 | TRAINING-RECORD 5.3 |
| `lab_gbdt047a_splitB_s42.json` / `.log` | 流式回放，切分 B（提交版本对应） | TRAINING-RECORD 5.4 |
| `lab_gbdt_s42.json` / `.log` | 流式回放，切分 A（对照，切分方式不同） | TRAINING-RECORD 5.4 |

日志与 JSON 是同一进程的输出：`.log` 是打印流，`.json` 是结构化结果。两者数字一致，
若只核对结论读 `.json` 即可。

## 2. 口径

### 2.1 公开验证集

`xjtu_Bearing{1_4, 2_4, 3_4}` 三个轴承共 1,679 行，训练集为 7,032 行、覆盖另外 9 个轴承。
训练与验证的轴承**互不重叠**，这是本组唯一一组「跨轴承」的评估。

`pooled` 是把三根轴承的残差合在一起算 RMSE；`bias` 为「预测 − 真值」的均值，
正值表示高估剩余寿命。

### 2.2 早停口径（提交版已关闭）

镜像内调用 `fit_gbdt(train, validation, early_stop=False)`：`_train_gb` 保留全部
170（主头）/ 40（短寿命头）棵树，**拟合过程不读验证集标签**。

历史版本用当轮验证集早停（逐树记录验证 RMSE、保留最优轮），而该验证集同时也是平台评候选的那一份，
口径上有重叠。`gbdt_check.py` 留了那次对照，`blend_sweep.py` 在当前代码上复算：

| 配置 | pooled RMSE | MAE | bias |
|---|---:|---:|---:|
| 验证集早停（195 棵，历史） | **187.54** | 139.95 | −7.13 |
| 固定 210 棵（**提交版**） | 188.80 | 140.55 | −7.56 |

两者相差 1.26（0.7%），说明早停并没有实质过拟合。提交版仍然关掉它，是为了让「不读验证集标签」
成为结构性事实，而不是靠一个 0.7% 的实测差异来自证。

### 2.2b 混合权重

提交版输出 `max(0, 0.95×GBDT(x) + 0.05×父MLP(x))`，父模型因此每次前向都真实参与计算。
权重由 `blend_sweep.py` 在公开验证集上实测（结果在 `blend_sweep.json`）：w=0.05 时 pooled 185.14，
是 pooled 与 worst 的最小点（纯 GBDT 为 188.80）；短寿命口径下 0.02 更保守（2_4 由 133.69 降到 127.99）。
完整表见 TRAINING-RECORD 5.2b。

### 2.3 九折

9 个训练轴承逐个留出，在该留出轴承上评估，其余 8 个训练。两种选模协议：

- `selection_on_heldout`：用留出轴承选轮次（乐观上界，仅作参照）；
- `selection_on_public_val`：用公开验证集选轮次（更接近线上，**这是应引用的那个**）。

`pooled` 为 9 根轴承 7,032 行合并；`macro_rmse` 为逐轴承 RMSE 的算术平均；
`worst_rmse` / `best_rmse` 为逐轴承最差与最好。

### 2.4 流式回放

`lab_gbdt*.json` 是本地宿主替身按 3 个数据阶段、每阶段 1 轮的串行回放，
`rounds[]` 记录每轮 `host_parent_rmse`、`host_candidate_rmse`、`selected`、`seconds`。
`summary.mean_avg` 为三轮相对父模型的平均相对增益，`mean_worst` 为最差一轮，
`min_worst` 为所有切分中最差一轮。两切分的差别只在**数据阶段的行数划分**，模型与种子（42）相同。

## 3. 复现

`gbdt_check.py` 与 `gbdt_ninefold.py` 是从实验目录原样复制过来的，**路径为原作者机器上的绝对路径**，
跑之前需要改三处（`blend_sweep.py` 的 `APP` 默认已指向 `rsi-abc-harness-gbdt/app/b`）：

```python
ROOT = Path(r'C:\Users\Lenovo\Desktop\harness')          # 本仓库所在目录
APP  = ROOT / 'gbdt_app' / 'app' / 'b'                    # 换成 ROOT / 'app' / 'b'
OFF  = Path(r'C:\Users\Lenovo\Downloads\cpu-b-rul-20261110-v1')   # 官方 baseline 数据包
```

`OFF` 指向赛事方下发的 B 组 baseline 数据包（含 `checkpoint.npz` 与 `public/train.jsonl`、
`public/validation.jsonl`），不入库。改好后：

```sh
python evidence/gbdt/gbdt_check.py        # 产出 gbdt_check.json
python evidence/gbdt/gbdt_ninefold.py     # 产出 gbdt_ninefold.json
python evidence/gbdt/blend_sweep.py       # 产出 blend_sweep.json（固定 210 棵 + 权重扫描）
```

`gbdt_check.py` 会把验证集预测另存为 `work_b/gbdt_val_preds.npy`（1,679 个浮点数，不入库）。

`lab_gbdt*.json` 由本地回放脚本产出，该脚本依赖平台 SDK 的宿主替身与阶段切分数据，
不在本仓库内；这两个 JSON 作为结果留存，用于与平台回执对照。

## 4. 已知边界

- **长寿命轴承低估。** 九折中 `xjtu_Bearing3_1`（bias −756）、`xjtu_Bearing3_2`（bias −825）
  是主要误差来源，`pooled` RMSE 932 中绝大部分由这两根贡献。它们在训练集里全长
  2,538 / 2,496 行（远长于其他轴承），模型对长寿命段的斜率外推偏保守。
- **短寿命轴承高估。** `xjtu_Bearing1_1`（34.89）、`1_2`、`1_3` 的 bias 为正，
  与上一条方向相反，说明误差主要来自**寿命尺度**而非特征。
- 因此本组在隐藏集上的表现强依赖隐藏域轴承的寿命分布：若隐藏域接近公开验证集
  （1_4 / 2_4 / 3_4 的量级），187.54 有参考意义；若隐藏域含大量长寿命轴承，
  实际分数会显著高于九折的 932。这一点在 [../../README.md](../../README.md) 的
  「B 组当前的把握」一节写明，不在此处重复。
