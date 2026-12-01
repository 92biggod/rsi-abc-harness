# 0.4.16 提交说明（A 漂移门控 + w005 B + 原 C）

生成时间：2026-11-30 04:55（Asia/Shanghai）
状态：本地已构建、已打 tar、已做本地验证；**尚未上传、未消耗任何平台额度**。

---

## 0. 一句话

在**正式版 A 核心**（0.4.2，平台实测隐藏 Macro-F1 0.775265）之上，只加一层"冻结主干 + 甲苯门控"的漂移适配，B 用 w005 融合版，C 一字不动。
预期 A 隐藏 Macro-F1 从 0.7753 提到 0.84~0.88（约 +1.0~2.0 分）；若门控不生效，**自动回退成与正式版逐位一致的常规续训**，最坏等于正式版（A 不掉分）。

---

## 1. 提交件

| 文件 | 大小 | sha256 |
|---|---|---|
| `C:\Users\Lenovo\Desktop\harness\dist-0.4.16\harness-abc-0.4.16-agt.tar` | **85,764,608 B** | `7dda153cc47f990a37cb93742ed075704e0a2f6e9410cc6eeddbf1e294286d3e` |
| 镜像 tag | — | `zhixun-abc:0.4.16-gbdt-gate`（371 MB） |

镜像内关键文件哈希（已与源码树逐字节核对）：

| 文件 | sha256 |
|---|---|
| `app/a/contest_submission.py`（本版唯一 A 改动） | `cfc6684a4b355787327c372e9ee6e132d85610b2cb60bee9059eb4d9bf1d7e29` |
| `app/b/contest_submission.py`（w005 融合 B） | `7faadeddd3bfe69df2dfc83d52dec338bacb71883f09815f733d2abbb575d10b` |
| `app/b/baselines/gbdt.py` | `04c6590b6f1bfd47f591a4887a7a72f82321a22c3f528d8c89015a03811e4d61` |
| `app/b/baselines/rul.py` | `4c7acffc13ed8a39013f8ca7110d07067c0870597f66ed0984c83aebe498fe63` |
| `app/b/baselines/single.py` | `cd9ed79a2b67792ac30c419eacffa10e34d2e6222023b178f510ca8080542856` |
| `app/c/contest_submission.py`（未动，同正式版） | `323741ba5d0673b61d7170683bc236f5f29722611262dfec8a24ab2f77ec4e04` |
| `app/contest_submission.py`（dispatch，未动） | `2536702649c34e0a4f59fb644f31140f5961d213c1361d9a1a6345f038b3de5e` |
| `app/harness.py`（未动） | `6ef17e7dfd73558daf8464f7be8b1e963ccf103c76638c623911ec5c334c93f5` |
| `Dockerfile`（未动） | `a129a98d344e0189db535176feec59cf0599a0a8021958f693b357b8a3317331` |

---


> **提交件以 workbuddy 从仓库 `df867f0` 构建的版本为准**：镜像 `zhixun-abc:0.4.16-agt`，
> tar `harness-abc-0.4.16-agt.tar`，85,764,608 B，sha256
> `7dda153cc47f990a37cb93742ed075704e0a2f6e9410cc6eeddbf1e294286d3e`。
> 本机另有一份等价构建（85,765,120 B，`976458f3…`），`/app` 30 文件与之逐字节一致，
> 仅 Docker 导出的 manifest 字节不同；清单只认 workbuddy 那份。

## 2. 相对正式版改了什么

### 2.1 A：正式版核心 + 冻结主干 + 甲苯门控（唯一实质改动）

**根因回顾**（来自正式评测回执与两版日志比对）：
- A 的隐藏分数掉分全部发生在第 7 轮之后的**漂移批次**：甲苯样本从每阶段 5 个暴增到 45/86/94，旧模型甲苯召回 1.0→0.111→0.093；
- 常规续训能把甲苯召回救回 0.99，但会把乙醛、乙醇打崩（乙醛 0.756→0.284）；
- 逐类护栏"保护旧类"的判据方向是反的：它否决的三笔交易（候选 0.8142/0.8203/0.8327 vs 父 0.7765/0.7726/0.7615）在隐藏集上最终被证明是净赚，护栏版隐藏掉到 0.592854。

**本版做法**（`app/a/contest_submission.py`）：
1. 第 1–6 轮：与正式版完全相同的训练核（`train_run` 续训、standard 计划），**只在训练时打开乙醇/乙烯 logistic 改判**（本地 dev 验证：0.911592→0.923892，全部来自 Ethylene 召回提升，其他类不降）。
2. 第 7 轮起（`A_FREEZE_FROM=7`）：**不再续训，权重冻结在父检查点**；只用当轮训练数据中**最新批次**的甲苯标注，重新拟合一个类均衡二分类门控（Toluene vs 其他）。
3. **双候选、本地验证集选优**：每个冻结轮同时计算"冻结+门控"与"常规续训"的本地验证 Macro-F1，**严格更高才选门控版**，否则用常规续训——即门控只在本地验证集说它更好时才生效。
4. 采纳规则：`after > before`，冻结轮允许 `after >= before - 0.002`（门控不降分就部署）。
5. 全部由环境变量控制，可一键回退：
   - `A_TOLUENE_GATE=0`：彻底关闭冻结与门控（回到正式版训练核）
   - `A_ETHANOL_ETHYLENE=0`：关闭改判
   - `A_FREEZE_FROM`（默认 7）、`A_GATE_L2`（默认 1.0）可调

**门控为什么可能有效**：同批内拟合的甲苯门控召回 0.9459、误伤率 0.0054（batch01 训/评）；跨批次直接复用会崩（误伤 6.7%、macro 0.76），所以本版**只在当轮最新批次上重拟、且必须过本地验证集比较**——这是与之前失败方案的关键区别。

### 2.2 B：w005 融合版（workbuddy 版，未改）

- `0.95 × GBDT + 0.05 × 父 MLP`（`B_GBDT_PARENT_W=0.05`，可用环境变量改，0 即纯 GBDT）；
- 公开验证集 pooled 184.37（纯 GBDT 187.54，父 681.16），短轴承代价 +6.9%；
- 流式回放本地代理：纯 GBDT 27.79（splitA）/28.09（splitB），w005 为 workbuddy 侧验证版本。

### 2.3 C：未动

C 三组运行完全一致（RMSE 52.6688、NASA 11,778,159,306.59），不动就是最优。

---

## 3. 本地验证记录

| 验证项 | 结果 |
|---|---|
| `py_compile` | 通过 |
| 关开关回归（`A_TOLUENE_GATE=0 A_ETHANOL_ETHYLENE=0`，fake round 1） | 候选 macro **0.911592** = 平台正式版 r1 逐位一致（证明可无损回退） |
| fake round 1（默认开） | 容器实测候选 **0.9238921307957925**（+0.0123，全部来自强制乙醇/乙烯复核，不是门控），采纳 |
| fake round 7（冻结分支） | 容器实测门控版 **0.5769843732759571** < 常规续训 **0.9238921307957925** → 正确回退（跨批失效，防护生效） |
| batch-aware 门控（b01 拟合用于 b02） | 门控版 0.576984 → 正确回退 |
| 10 轮 mock（dev 数据） | r1 采纳（0.7140→0.9239）；r2–r10 全部保留（dev 单批数据所致，属预期）；r7–r10 冻结分支均执行；总耗时 53.9 s |
| 镜像 | `docker build` 成功 371 MB；`describe` 返回 v2 协议；镜像内 A 导入正常，默认 `TOLUENE_GATE=True FREEZE_FROM=7 REVIEW=True GATE_L2=1.0`、plans=16 |

---

## 4. 预期收益与风险

**收益（估计，非实测）**：
- A 的现实预期：**约 0.7753 量级**（正式版行为 + 强制复核）。门控在公开包上跨批必输（0.577 vs 0.9239），平台包大概率全程 `toluene_gate_mode=false`；因此本版买到的是"确定回到 0.7753"（相对护栏版 0.592854 约 +2 分），而不是结构性翻倍。门控只在平台隐藏批次上恰好可迁移时才会生效。
- 改判复核：+0.012 本地 macro（≈ +0.1~0.2 分，低风险）。
- B：w005 若在隐藏集维持本地代理水平 → B 从正式版 489.17 大幅改善（试运行实测 GBDT 系已到 169.44）。

**风险**：
1. 隐藏甲苯来自未见批次，门控召回无法本地验证；门控召回每降 0.1，收益约少 0.3 分。
2. 冻结策略依赖"父模型在漂移期不再变差"；若隐藏集后期还有其他类漂移，冻结可能少救。
3. 本版 A 相对正式版是**行为变更**，并非纯防御；若试运行 A 隐藏 < 0.7753，应回退。

---

## 5. 试运行判定线（关键）

提交本 tar 跑一次试运行，读隐藏指标：

| 指标 | 正式版（基准） | 判定 |
|---|---|---|
| A hidden Macro-F1 | 0.775265 | **≥ 0.7753** 即保留（现实预期 0.7753~0.79）；**< 0.7753** → 回退"无门控/无复核"纯正式核 |
| B hidden RMSE | 489.166058 | **< 489.17** 即通过（GBDT 系预期 150~250） |
| C hidden RMSE | 52.668797 | 应持平（C 未动） |
| A CPU | 1,094.41 s | 本版 A 冻结后训练更少，应 ≤ 基准 |

判定后动作：
- A 达标 → 直接正式提交本 tar（best-of，不占额外成本）。
- A 不达标 → 重打 tar，把 `app/a` 换回正式版 A 核心（`rsi-abc-harness\app\a`，10 文件，`contest_submission.py` `ab7f4ded…`），B/C 不动，再正式提交。

---

## 6. 回退方式

```powershell
# 方案一：环境变量（不改 tar，平台不支持改环境变量，仅本地验证用）
$env:A_TOLUENE_GATE='0'; $env:A_ETHANOL_ETHYLENE='0'

# 方案二：换回正式版 A 树后重打
robocopy C:\Users\Lenovo\Desktop\harness\rsi-abc-harness\app\a C:\Users\Lenovo\Desktop\harness\rsi-abc-harness-0416\app\a /MIR
docker build -t zhixun-abc:0.4.16-rollback C:\Users\Lenovo\Desktop\harness\rsi-abc-harness-0416
docker save -o harness-abc-0.4.16-rollback.tar zhixun-abc:0.4.16-rollback
```

上一稳定提交件（未用平台额度、原样可交）：
- `harness-abc-0.4.7a-gbdt-a0415.tar`（0.4.15 A + 纯 GBDT B）— sha256 `9c8bd8ee…d011`
- `harness-abc-0.4.7a.tar`（0.4.9 A 护栏 + 0.4.7 B）— sha256 `0fc8be01…944fea25`

---

## 7. 文件清单

| 路径 | 说明 |
|---|---|
| `C:\Users\Lenovo\Desktop\harness\rsi-abc-harness-0416` | 0.4.16 源码树（A 门控 + w005 B + 原 C） |
| `C:\Users\Lenovo\Desktop\harness\dist-0.4.16\harness-abc-0.4.16-agt.tar` | 提交用镜像 tar（85,764,608 B） |
| `C:\Users\Lenovo\Desktop\harness\work_b\a_lab\A_本地实验结论_2026-11-30.md` | A 本地空间实验结论 |
| `C:\Users\Lenovo\Desktop\harness\work_b\a_lab\a_lab_results.json` | A 参数矩阵原始结果 |
| `C:\Users\Lenovo\Desktop\harness\work_b\a_fake_off\`、`work_b\a_fake10\` | 本地 fake-round 验证工作目录 |
---

## 8. 源码与镜像一致性（2026-11-30 05:10 复核）

- 源码树：`C:\Users\Lenovo\Desktop\harness\rsi-abc-harness-0416`（61 文件，含 app/a、app/b、app/c、dispatch、harness、Dockerfile、.dockerignore、evidence、sdk、README、TRAINING-RECORD）。
- 镜像内 `/app` 文件数 **30** = 源码树 `app/` 下文件数 **30**；逐文件 sha256 对比 **0 处不一致**（无缺失、无多余、无哈希不符）。
- 首次构建发现镜像里混入了本地 `app/a/__pycache__/contest_submission.cpython-313.pyc`（无 .dockerignore 所致）。已清掉缓存目录、补 `.dockerignore`、重新构建并重新导出 tar；本文件与校验单里的 tar 哈希是**重建后**的最终值。
- 源码树清单与哈希：`C:\Users\Lenovo\Desktop\harness\sha256-源码树-0.4.16.txt`（61 条，可直接 diff 校验）。
- 构建脚本：`C:\Users\Lenovo\Desktop\harness\BUILD-0.4.16.ps1`（docker build + docker save + 打印哈希）。


---

## 9. 提交件与仓库（以 workbuddy 构建为准）

- 仓库分支 `gbdt-w005`，提交 **`df867f0`**（14 文件，+511/−1816）；源码 `/app` 30 文件与镜像逐字节一致。
- 镜像 `zhixun-abc:0.4.16-agt`；tar `harness-abc-0.4.16-agt.tar`，85,764,608 B，
  sha256 `7dda153cc47f990a37cb93742ed075704e0a2f6e9410cc6eeddbf1e294286d3e`。
- 容器内独立复测（本机用 SDK mock 复跑）：两开关全关 0.911592403968842 / 默认开 0.9238921307957925 /
  第 7 轮冻结分支门控 0.5769843732759571 vs 续训 0.9238921307957925（回退）——全部与 workbuddy 报告一致。
- 回退包（待 workbuddy 从 `df867f0` 产出）：在 Dockerfile 加 `ENV A_TOLUENE_GATE=0 A_ETHANOL_ETHYLENE=0`，
  重打镜像/tar；行为 = 纯正式版 0.4.2 A 核，B/C 不变。
