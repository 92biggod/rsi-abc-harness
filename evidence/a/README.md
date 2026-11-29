# A 组：逐类护栏 + epoch 级筛选（0.4.15）

本目录支撑 [../../README.md](../../README.md) 第四节与 [../../TRAINING-RECORD.md](../../TRAINING-RECORD.md) 第 4 节。

## 1. 版本定位（先看这条）

提交镜像 `zhixun-abc:0.4.7a-gbdt-w005` 里的 A 是 **0.4.15**：

| 文件 | 行数 | SHA-256 前 16 位 |
|---|---:|---|
| `app/a/contest_submission.py` | 749 | `317267467206845a` |
| `app/a/baselines/train.py` | 354 | `b9adb7606b51bf32` |
| `app/a/baselines/guard.py` | 81 | `5395cf956faee91e` |
| `app/a/test_class_guard.py` | 264 | `55003a07580a0a1e` |
| `app/a/test_guard_epoch.py` | 241 | `798b90189ff147c0` |
| `app/a/test_plan_choice.py` | 273 | `73794a6390bde3dd` |

相对先在平台上跑过的 0.4.9（389 / 235 行，无 `guard.py`，33 条自检），本版有三处实质差别：

1. **采纳判定抽成纯函数** `decide_adoption(beats, train_eligible, guard_passed)`，三层同时成立才采纳；
2. **训练期新增 epoch 级护栏**：不再只在「候选 vs 父模型」这一层拒绝，而是在同一轮内改选检查点；
3. **连续否决按作用域隔离**，并且**删掉了 0.4.9 的熔断**（见第 3 节）。

`evidence/source-sha256.json` 里这六个文件的摘要可与镜像逐字复算。

## 2. 三层判定

### 2.1 采纳层：逐类护栏

父模型在当轮公开验证集上的**逐类召回** vs 候选的逐类召回：

```
受保护的类：父值 >= CLASS_GUARD_FLOOR（默认 0.50）
允许跌幅：  min(CLASS_GUARD_ABS, CLASS_GUARD_REL × 父值)      默认 0.10 / 0.10
下限：      floor = max(父值 − ABS, 父值 × (1 − REL))
判定：      候选该值 < floor  →  该轮护栏不通过
```

- 父值低于 0.5 的类**不受保护**：它本来就差，救别的类时牺牲它是合理的。
- 任一类越界即整轮否决，不按类累计。
- 数据缺失的处理是**放行**而不是否决：父侧没有召回、候选缺该类、召回为 `None`/NaN/越界(>1)，
  都跳过该类（宁可漏拦，不制造假阳性）。

### 2.2 训练期：只在合格 epoch 里选最高分

`train.py` 每轮留下逐 epoch 的验证轨迹（`report.epoch_trace`），并按同一份 `guard.py` 判据逐 epoch 检查，
最后在**通过护栏的 epoch 集合**里取 Macro-F1 最高者作为检查点：

```json
"guard_selection": {
  "enabled": true, "evaluated": 5, "eligible_epochs": [1, 2, 3, 4, 5],
  "selected_epoch_offset": 0, "best_rejected": false,
  "checkpoint_is_highest_scoring": true, "eligible": true
}
```

- 不触发护栏时，`selected_epoch_offset` 指向全局最高分那个 epoch，**与旧逻辑选到同一个检查点**；
- 触发时才出现「最高分被拒、改选次优」的情况，此时 `checkpoint_is_highest_scoring=false`，
  `best_rejected=true`，理由写进回执。

### 2.3 采纳决策表

| `beats`（候选分 > 父分） | `train_eligible`（存在合格 epoch） | `guard_passed`（逐类未越界） | 结果 |
|---|---|---|---|
| ✓ | ✓ | ✓ | 采纳 |
| ✓ | ✗ | 任意 | 保留，`blocked_by=epoch` |
| ✓ | ✓ | ✗ | 保留，`blocked_by=candidate` |
| ✗ | 任意 | 任意 | 保留，`blocked_by=score` |

三层缺一不可，**没有旁路**。

训练期结论的四种形态另外分开处理（`resolve_train_eligible`）：

| 训练报告形态 | 判定 | 语义 |
|---|---|---|
| `enabled=true, eligible=true` | 放行 | 有合格 epoch |
| `enabled=true, eligible=false` | 否决 | 全部 epoch 越界 |
| `enabled=false`（`train.py` 主动降级） | 放行 + `degraded=true` | 拿不到逐类召回参考，训练期这一层无从比较 |
| `enabled=true` 但缺 `eligible` | 否决 | 报告畸形，保守 hold |

主动降级只解除训练期这一层，候选层护栏和分数比较照旧；回执里会标
`class_guard_degraded=true` 并在理由中写明。

## 3. 连续否决与换方案（熔断已删除）

0.4.9 有一处熔断：连续 2 轮被否决后第 3 轮强制放行，报告写 `bypassed=true`。
它的计数不区分阶段与父模型，跨阶段时可能放行本应被拦的候选。**本版删除该旁路。**

现在的行为：

- 连续否决按 `_same_scope` 隔离——**阶段、父模型、数据指纹三项全同**才计入同一次「卡住」，
  遇到第一条异作用域记录即停止累计；缺指纹的记录一律不计。
- 连续否决只用于**换方案**（`escalated`），不解除任何一层护栏。
- 方案偏好序是显式的 `PLAN_ORDER`，模型回复不可解析时按它回退；成本闸挡掉超过
  `2 × standard.epochs`（默认 10）的方案，`long`（20 epoch）不进候选。

新镜像上实测四轮（`A_CLASS_GUARD_REL=0.03`，每轮都被拒）：

| 轮 | 方案 | 方案来源 | `streak` | `blocked_by` | 熔断 |
|---:|---|---|---:|---|---|
| 1 | `standard` | 模型 | 0 | `epoch` | disabled |
| 2 | `balanced` | 回退序 | 1 | `epoch` | disabled |
| 3 | `balanced_gain` | 回退序 | 2 | `epoch` | disabled |
| 4 | `gentle` | 回退序 | 3 | `epoch` | disabled |

累积到 3 也没有解除护栏——这正是与 0.4.9 的差别。

## 4. 真实 10 轮反事实回放（采纳层）

用平台回执 `trial-fb2c2573` 里 A 的 10 轮逐类召回重放（不是本地重训模型，
是把回执里已有的父/候选召回代进护栏判据，看决策是否改变）：

| 轮 | 护栏 | 原决策 | 加护栏后 | 是否改变 |
|---:|---|---|---|---|
| 1 | 通过 | 采纳 | 采纳 | — |
| 2 | 通过 | 保留 | 保留 | — |
| 3~6 | 通过 | 采纳 | 采纳 | — |
| 7 | **不通过** | 保留 | 保留 | 否（本来就拒） |
| **8** | **不通过** | **采纳** | **保留** | **是，唯一一处** |
| 9~10 | 通过 | 采纳 | 采纳 | — |

第 8 轮的具体判读（数据取自回执，`test_class_guard.py` 里的 `ROUNDS[7]`）：

| 类 | 父 | 候选 | 变化 | 下限 floor | 结论 |
|---|---:|---:|---:|---:|---|
| Acetaldehyde | 0.756 | 0.284 | **−0.472** | 0.6804 | **越界**（最重） |
| Ethanol | 0.934 | 0.690 | **−0.244** | 0.8406 | **越界** |
| Toluene | 0.093 | 0.988 | +0.895 | — | 父值 < 0.5，不受保护（本来就烂） |
| Acetone / Ammonia / Ethylene | 0.984 / 1.0 / 0.940 | 0.994 / 1.0 / 0.958 | 小幅上升 | — | 未越界 |

floor 按第 2.1 节公式算：`max(父值 − 0.10, 父值 × 0.90)`，两处都是后者更大。

这一轮 Macro-F1 是**上升**的（0.776507 → 0.814167，+0.0377，所以原逻辑采纳），
代价却是把两个健康类打下去：单类损失 0.472 除以总分收益 0.0377，杠杆 **12.5 倍**。

反过来第 1 轮 +0.1976 的大改善**没有被误伤**（Ethanol −0.054 在容忍内），
说明护栏不是「一有类下降就否决」。

## 5. 测试：184 条

| 文件 | 条数 | 依赖 | 覆盖 |
|---|---:|---|---|
| `test_class_guard.py` | 71 | 无 | 10 轮回放、边界、连续否决作用域、采纳决策表、降级判定、环境变量 |
| `test_guard_epoch.py` | 37 | 公开数据（`A_PACKAGES`） | 严格/宽松阈值下的 epoch 选择、全越界分支、缺类与异常输入 |
| `test_plan_choice.py` | 76 | 无 | 回答解析四级降级、偏好序与成本闸、同阶段同父去重、整轮决策 |

三份实测输出在本目录：`test_class_guard.out`（89 行）、`test_guard_epoch.out`（54 行）、
`test_plan_choice.out`（89 行）。`test_guard_epoch.py` 未挂载公开数据时会打印
`SKIP: 找不到 packages/A` 并跳过，不是失败。

## 6. 容器验证（本版镜像实跑）

宿主用赛事 SDK 自带的测试桩，但把「返回空 summary」改成**解开上传的候选、在验证集上真实评分**
（不改这一处，`macro_f1()` 恒为 `None`，采纳分支只会打印「缺少有效测量」，等于没验）。

| 组 | 条件 | 结果 |
|---|---|---|
| 1 · honest | 默认护栏，2 轮 | 父 0.714030 → 候选 **0.911592 采纳**；第 2 轮 0.911592 vs 0.910348 → **保留父模型**（`blocked_by=score`） |
| 2 · 跨条件 | `REL=0.03` + 预置 2 条跨阶段/跨父模型否决 | `streak=0`、`blocked_by=epoch`、`train_eligible=false` → **保留父模型**；旧版会在这里误采纳 |
| 3 · 四轮 | `REL=0.03`，4 轮 | `standard → balanced → balanced_gain → gentle`，`streak 0/1/2/3`，四轮全 hold，熔断始终 `disabled` |

组 1 与平台正式回执逐位相同（第 1 轮 0.7140297 → 0.9115924，含逐类召回），
说明容器链路（训练 → 候选 → 平台评分 → 采纳）与平台是同一条路径。

组 2 的回执理由原文（说明 epoch 级护栏确实在工作）：

```
保留父模型（逐类护栏否决：训练期无合格 epoch）。
训练期护栏：评估了 5 个 epoch，全部越界（rel=0.03，abs=0.1）。
最高分在第 1 个 epoch（0.911592），Ethanol 召回从 0.963 降至 0.909。
```

## 7. 复现

护栏本身用镜像自带的三份测试即可复现（第 5 节）：

```sh
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005 test_class_guard.py
docker run --rm -w /app/a --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005 test_plan_choice.py
docker run --rm --user root -e A_PACKAGES=/w/packages/A -v "$PWD":/w -w /app/a \
  --entrypoint python3 zhixun-abc:0.4.7a-gbdt-w005 test_guard_epoch.py
```

三组容器验证需要宿主编排脚本 `verify_a_guard_container.py`，它依赖赛事 SDK 里的
`sdk/tests/support.py`（不入库），所以脚本未随仓库分发。复现命令（把 `$PWD` 挂到 `/w`）：

```sh
# 组 1
docker run --rm --user root --entrypoint python --cpus=2 --memory=4g --network=none \
  -v "$PWD":/w -w /w zhixun-abc:0.4.7a-gbdt-w005 \
  scripts/verify_a_guard_container.py --mode honest --rounds 2

# 组 2
... -e A_CLASS_GUARD_REL=0.03 scripts/verify_a_guard_container.py --rounds 1 --seed-rejects 2

# 组 3
... -e A_CLASS_GUARD_REL=0.03 scripts/verify_a_guard_container.py --rounds 4
```

## 8. 边界

- **A 没有本地阶段切片。** 第 4 节是「回执反事实」，不是本地重训；公开验证集只有 445 条、
  且缺阶段划分，做不了逐轮回放。所以护栏的收益是**推演**，不是实测。
- 护栏的价值是**止损**，不是加分。正常轮次它的决策与原逻辑完全一致（第 4 节 10 轮里只翻转 1 轮），
  所以 A 的平台分数预期不变，仍以 0.7753 为参照。
- **epoch 筛选依赖训练报告。** 报告缺 `guard_selection` 时保守 hold；`train.py` 主动降级时只解除
  训练期这一层。两条路径都在 `test_class_guard.py` 第五节、第七节各有锚定用例。
- **hold 没有运行时守卫。** 如果父模型本身已跌破官方基线（A 的 0.603），「宁可 hold」会变成负收益。
  目前唯一的开关是 `A_CLASS_GUARD=0` 整层关闭，这一版未做自动判断。
- `choose_plan` 在同阶段方案全部试过之后会重新放开全部方案，理论上可能重跑同一父模型同一数据的
  逐字节相同检查点；只在单阶段被拒 8 轮以上时才会碰到，本版未修。
