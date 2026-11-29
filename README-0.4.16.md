# 0.4.16 源码树说明（A 冻结+甲苯门控 / w005 B / 原 C）

本树 = 0.4.16 提交版的源码。A 的容器实测与失败边界见
[evidence/a/README.md](evidence/a/README.md)，A→本版的逐行差异见
[A-0.4.16.diff](A-0.4.16.diff)。

## 构建

```sh
docker build --platform linux/amd64 -t zhixun-abc:0.4.16-agt .
docker save -o harness-abc-0.4.16-agt.tar zhixun-abc:0.4.16-agt
```

本仓库复核时打出的产物：85,764,608 B，
sha256 `7dda153cc47f990a37cb93742ed075704e0a2f6e9410cc6eeddbf1e294286d3e`。
源码包作者本机另打出一份 85,765,120 B / `976458f3…22a1`——**两者内容一致、只是 Docker 导出的
manifest 字节不同**，以实际提交的那份为准，不要混填。

## 组成

| 路径 | 内容 |
|---|---|
| `app/a/` | 正式版 0.4.2 A 核心 + 本版补丁（`contest_submission.py`，含冻结主干 / 甲苯门控 / 乙醇乙烯改判） |
| `app/b/` | w005 融合版（`0.95×GBDT + 0.05×父MLP`，`B_GBDT_PARENT_W=0.05`） |
| `app/c/` | 与正式版逐字节相同，未动 |
| `app/contest_submission.py`、`app/harness.py`、`Dockerfile` | 与正式版逐字节相同 |
| `evidence/`、`sdk/`、`README.md`、`TRAINING-RECORD.md`、`WORK.txt` | 开发过程材料（镜像不打包） |

## A 补丁开关（默认全开）

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `A_TOLUENE_GATE` | `1` | 0 = 完全关闭冻结与门控（回到正式版训练核） |
| `A_FREEZE_FROM` | `7` | 从第几轮（1-based）开始冻结主干 |
| `A_ETHANOL_ETHYLENE` | `1` | 0 = 关闭乙醇/乙烯 logistic 改判 |
| `A_GATE_L2` | `1.0` | 门控 L2 正则强度 |

A 逻辑要点：
1. 第 1–6 轮与正式版相同地续训（仅叠加乙醇/乙烯改判）；
2. 第 `A_FREEZE_FROM` 轮起不再续训，权重冻结在父检查点；
3. 每个冻结轮用**当轮最新批次**（id 正则 `gas_b(\d+)` 取最大批）的甲苯标注重拟二分类门控；
4. 同时计算「冻结+门控」与「常规续训」的本地验证 Macro-F1，**严格更高才启用门控**，否则走常规续训；
5. 采纳规则：`after > before`，冻结轮允许 `after >= before - 0.002`。

## 关键文件哈希（与镜像内逐字节一致）

```
app/a/contest_submission.py   cfc6684a4b355787327c372e9ee6e132d85610b2cb60bee9059eb4d9bf1d7e29
app/b/contest_submission.py   7faadeddd3bfe69df2dfc83d52dec338bacb71883f09815f733d2abbb575d10b
app/b/baselines/gbdt.py       04c6590b6f1bfd47f591a4887a7a72f82321a22c3f528d8c89015a03811e4d61
app/b/baselines/rul.py        4c7acffc13ed8a39013f8ca7110d07067c0870597f66ed0984c83aebe498fe63
app/b/baselines/single.py     cd9ed79a2b67792ac30c419eacffa10e34d2e6222023b178f510ca8080542856
app/c/contest_submission.py   323741ba5d0673b61d7170683bc236f5f29722611262dfec8a24ab2f77ec4e04
app/contest_submission.py     2536702649c34e0a4f59fb644f31140f5961d213c1361d9a1a6345f038b3de5e
app/harness.py                6ef17e7dfd73558daf8464f7be8b1e963ccf103c76638c623911ec5c334c93f5
Dockerfile                    a129a98d344e0189db535176feec59cf0599a0a8021958f693b357b8a3317331
```

## 验证状态

- 镜像内 `/app` 30 文件 = 源码树 `app/` 30 文件，逐文件 sha256 全等（0 处不一致）；
- **关开关回归要两个都关**（`A_TOLUENE_GATE=0` + `A_ETHANOL_ETHYLENE=0`）：候选 macro `0.911592403968842`，
  与平台正式版 r1 `0.9115924` 逐位一致；只关甲苯门控仍是 0.923892，因为强制复核还开着；
- 默认开第 1 轮 `0.923892`（+0.0123 来自强制乙醇/乙烯复核）；第 2 轮 0.921009 < 父 0.923892 → 保留父模型；
- 第 7 轮冻结分支：在公开包上门控 0.576984 < 常规续训 0.923892 → 正确回退。
  （源码包作者用合成漂移批次测到的是 0.7729 vs 0.9210，量级不同、结论相同：门控没赢。）
  公开包门控必输的原因是训练批 b01 / 验证批 b02 天然跨批，详见 evidence/a/README.md 第 4 节；
- `describe` 返回 `contest.harness.workspace.v2`，镜像内 A 默认 `TOLUENE_GATE=True FREEZE_FROM=7 REVIEW=True`。
