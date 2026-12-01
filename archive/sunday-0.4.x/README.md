# 归档区：周日（2026-11-29）非 GBDT 训练版本

> 这里存放**最终提交版之前**、2026-11-29（周日）训练的 **0.4.x 非 GBDT** 版本源码与训练记录。
> 它们全部**未被提交**，仅供追溯迭代过程。最终提交版见仓库根目录的
> `0.4.2-gbdt-opt`（tag `final-0.4.2-gbdt-opt`）。

## 目录结构

```
archive/sunday-0.4.x/
├── README.md                 本索引
├── versions/<版本>/          每个版本的 /app 源码（从对应镜像逐字节导出）
│   └── a|b|c, contest_submission.py, harness.py, baselines/
├── b-analysis/               B 组诊断、参数优化、版本对比、补丁说明（周日的训练分析）
└── trial-records/            试运行清单、交接说明、答辩技术总结
```

## 版本谱系（A = 气体识别，B = 轴承 RUL，C = 发动机 RUL）

全部镜像创建于 2026-11-29 UTC（北京时间当天上午至下午）。C 在所有版本里逐字节相同
（`323741ba…`），差异只在 A、B。A 的「护栏」指逐类召回护栏 `class_guard`（正式版 0.4.2 无护栏）。

| 版本 | A 哈希 | A 护栏数 | B 哈希 | 相对上一版的关键变化 |
|---|---|---:|---|---|
| **0.4.7** | `ab7f4ded…` | 0 | `8c3d4332…` | 无护栏正式核（= 0.4.2 的 A），B 为交付默认 continue-net |
| **0.4.9e** | `e359ec5e…` | 7 | `f06cf872…` | A 引入逐类护栏；B 试验分支 |
| **0.4.9** | `e359ec5e…` | 7 | `21a0e328…` | A 同 0.4.9e；B 换成 ensemble 方向 |
| **0.4.7a** | `e359ec5e…` | 7 | `8c3d4332…` | A 护栏（0.4.9 的），B 回到 0.4.7 默认——作为 A-only 对照 |
| **0.4.10** | `e359ec5e…` | 7 | `665d0e31…` | B 换 ensemble5 重初始化 + 分段偏移 + bootstrap 新域检测 |
| **0.4.11** | `c62e75b7…` | 10 | `665d0e31…` | A 护栏配置调整；B 同 0.4.10 |
| **0.4.12** | `1f870731…` | 11 | `665d0e31…` | A 继续调护栏；B 同 |
| **0.4.13** | `8cbb8a91…` | 14 | `665d0e31…` | A 继续调护栏；B 同 |
| **0.4.14** | `4268efee…` | 14 | `665d0e31…` | A 护栏版（试运行 22:35）；B 同 |
| **0.4.15** | `31726746…` | 18 | `665d0e31…` | A 护栏最严版；B 同 |

**为什么这些版本没被采用**：护栏版（0.4.7a–0.4.15）在真实漂移轨迹上，候选模型虽逐轮变好，
但每轮都被逐类护栏否决（Ethanol/Acetaldehyde 召回越界），最终保留了漂移前的旧模型，
隐藏 Macro-F1 掉到 0.5929（正式版无护栏为 0.7753）。详见根目录 README「附 2」与
`b-analysis/B组_从头训练_诊断与方案_2026-11-29.md`。B 的 0.4.7a vs 0.4.10 对比见
`b-analysis/B组_0.4.7a_vs_0.4.10_本地对比_2026-11-29.md`（两版平台口径差 <0.1 分）。

## 训练记录（SwanLab，公开可访问）

| 记录 | 内容 |
|---|---|
| [s07xeuwh](https://swanlab.cn/@sxb/rsi-abc-harness/runs/s07xeuwh) | 0.4.2 的 C 首轮训练（C 组 7 张图表） |
| [q96vjrsk](https://swanlab.cn/@sxb/rsi-abc-harness/runs/q96vjrsk) | 0.4.2 本地 2 核/4 GiB 十轮预检 |
| [kvenydot](https://swanlab.cn/@sxb/rsi-abc-harness/runs/kvenydot) | 0.4.1 联合方案 A/B/C 公开数据逐轮复测 |
| [abcbr12q](https://swanlab.cn/@sxb/rsi-abc-harness/runs/abcbr12q/chart) | B 任务本地三轮记录 |
| [jpc25 项目](https://swanlab.cn/@jpc25/cpu-b-rul-harness) | 队友的 B 组前期优化（4 个实验） |
| [wkgbyj](https://swanlab.cn/@jpc25/cpu-b-rul-harness/v1/wkgbyj/overview) | GBDT 头在线记录（2026-11-29 15:45），属正式版 B 的前身 |
