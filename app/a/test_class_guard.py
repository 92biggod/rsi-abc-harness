"""A 包逐类护栏（class_guard）回归测试。

数据全部来自两份真实回执：
  runs/reports/trial-fb2c2573.json  (第 7 次试运行 / 0.4.2) 的 10 轮逐类召回
  runs/reports/trial-2836cd99.json  (第 5 次 / 官方基线) 的逐阶段 Macro-F1

运行：cd app/a && python test_class_guard.py
"""
import sys

import contest_submission as cs

FAILS = []
CHECKS = [0]


def check(name, condition, detail=None):
    CHECKS[0] += 1
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}   {detail}")
        FAILS.append(name)


# 第 7 次试运行里 A 的 10 轮真实逐类召回（父 -> 候选），以及平台报的 Macro-F1
ROUNDS = [
    dict(round=1, parent={"Acetaldehyde": 0.0, "Acetone": 0.992, "Ammonia": 1.0,
                          "Ethanol": 0.963, "Ethylene": 0.904, "Toluene": 1.0},
         cand={"Acetaldehyde": 0.927, "Acetone": 0.994, "Ammonia": 1.0,
               "Ethanol": 0.909, "Ethylene": 0.937, "Toluene": 1.0},
         before=0.7140297220788708, after=0.9115924039688418),
    dict(round=2, parent={"Acetaldehyde": 0.927, "Acetone": 0.994, "Ammonia": 1.0,
                          "Ethanol": 0.909, "Ethylene": 0.937, "Toluene": 1.0},
         cand={"Acetaldehyde": 0.927, "Acetone": 0.994, "Ammonia": 1.0,
               "Ethanol": 0.927, "Ethylene": 0.925, "Toluene": 1.0},
         before=0.9115924039688418, after=0.9103482534698794),
    dict(round=3, parent={"Acetaldehyde": 0.918, "Acetone": 0.991, "Ammonia": 1.0,
                          "Ethanol": 0.864, "Ethylene": 0.944, "Toluene": 1.0},
         cand={"Acetaldehyde": 0.992, "Acetone": 0.991, "Ammonia": 1.0,
               "Ethanol": 0.909, "Ethylene": 0.968, "Toluene": 1.0},
         before=0.8812488030682105, after=0.9070789158249556),
    dict(round=4, parent={"Acetaldehyde": 0.992, "Acetone": 0.991, "Ammonia": 1.0,
                          "Ethanol": 0.909, "Ethylene": 0.968, "Toluene": 1.0},
         cand={"Acetaldehyde": 0.992, "Acetone": 0.993, "Ammonia": 1.0,
               "Ethanol": 0.924, "Ethylene": 0.946, "Toluene": 1.0},
         before=0.9070789158249556, after=0.9167349124782262),
    dict(round=5, parent={"Acetaldehyde": 0.992, "Acetone": 0.993, "Ammonia": 1.0,
                          "Ethanol": 0.907, "Ethylene": 0.947, "Toluene": 1.0},
         cand={"Acetaldehyde": 0.984, "Acetone": 0.993, "Ammonia": 1.0,
               "Ethanol": 0.912, "Ethylene": 0.968, "Toluene": 1.0},
         before=0.9144640881808258, after=0.9205415103682252),
    dict(round=6, parent={"Acetaldehyde": 0.984, "Acetone": 0.988, "Ammonia": 1.0,
                          "Ethanol": 0.913, "Ethylene": 0.968, "Toluene": 1.0},
         cand={"Acetaldehyde": 0.992, "Acetone": 0.998, "Ammonia": 1.0,
               "Ethanol": 0.927, "Ethylene": 0.958, "Toluene": 1.0},
         before=0.9184703805424221, after=0.9390611429254475),
    dict(round=7, parent={"Acetaldehyde": 0.992, "Acetone": 0.989, "Ammonia": 1.0,
                          "Ethanol": 0.933, "Ethylene": 0.943, "Toluene": 0.111},
         cand={"Acetaldehyde": 0.992, "Acetone": 0.99, "Ammonia": 1.0,
               "Ethanol": 0.263, "Ethylene": 0.94, "Toluene": 1.0},
         before=0.8153948333089639, after=0.8108222634190053),
    dict(round=8, parent={"Acetaldehyde": 0.756, "Acetone": 0.984, "Ammonia": 1.0,
                          "Ethanol": 0.934, "Ethylene": 0.94, "Toluene": 0.093},
         cand={"Acetaldehyde": 0.284, "Acetone": 0.994, "Ammonia": 1.0,
               "Ethanol": 0.69, "Ethylene": 0.958, "Toluene": 0.988},
         before=0.776506744166948, after=0.8141669280851004),
    dict(round=9, parent={"Acetaldehyde": 0.284, "Acetone": 0.982, "Ammonia": 1.0,
                          "Ethanol": 0.681, "Ethylene": 0.957, "Toluene": 0.988},
         cand={"Acetaldehyde": 0.284, "Acetone": 0.994, "Ammonia": 1.0,
               "Ethanol": 0.71, "Ethylene": 0.969, "Toluene": 1.0},
         before=0.8046133952326898, after=0.8208830859101157),
    dict(round=10, parent={"Acetaldehyde": 0.315, "Acetone": 0.994, "Ammonia": 1.0,
                           "Ethanol": 0.701, "Ethylene": 0.969, "Toluene": 0.915},
         cand={"Acetaldehyde": 0.31, "Acetone": 0.996, "Ammonia": 1.0,
               "Ethanol": 0.756, "Ethylene": 0.971, "Toluene": 0.989},
         before=0.8166759475144693, after=0.8333640556911268),
]


def payload(recall):
    return {"labels": list(recall), "confusion_true_by_pred": [], "recall": recall}


print("一、真实 10 轮：护栏只在第 8 轮改变决策")
changed = []
for r in ROUNDS:
    g = cs.class_guard(payload(r["parent"]), payload(r["cand"]))
    beats = r["after"] > r["before"]
    old = beats
    new = beats and g["passed"]
    if old != new:
        changed.append(r["round"])
    check(f"第 {r['round']} 轮 护栏通过={g['passed']} 现行采纳={old} 新采纳={new}",
          True)
check("只有第 8 轮从采纳翻成拒绝", changed == [8], changed)

print("\n二、两笔关键交易的具体判读")
g1 = cs.class_guard(payload(ROUNDS[0]["parent"]), payload(ROUNDS[0]["cand"]))
check("第 1 轮 +0.1976 的大改善不被误伤（Ethanol -0.054 在容忍内）", g1["passed"] is True, g1)
g8 = cs.class_guard(payload(ROUNDS[7]["parent"]), payload(ROUNDS[7]["cand"]))
check("第 8 轮被拦下", g8["passed"] is False, g8)
check("第 8 轮违规两类：Acetaldehyde 与 Ethanol", len(g8["violations"]) == 2,
      [v["label"] for v in g8["violations"]])
worst = g8["violations"][0]
check("最重违规是 Acetaldehyde（-0.472）",
      worst["label"] == "Acetaldehyde" and abs(worst["drop"] + 0.472) < 0.005, worst)
check("杠杆 12.5x：单类损失远大于总分收益",
      abs(worst["drop"]) / (ROUNDS[7]["after"] - ROUNDS[7]["before"]) > 10)
g7 = cs.class_guard(payload(ROUNDS[6]["parent"]), payload(ROUNDS[6]["cand"]))
check("第 7 轮本来就被拒绝，护栏结论一致（不改变行为）", g7["passed"] is False)

print("\n三、边界与鲁棒性")
# 父值低于 floor 的类不受保护：Toluene 0.093 -> 0.05 属于"本来就烂"
low = cs.class_guard(
    payload({"Ammonia": 1.0, "Toluene": 0.09, "Ethanol": 0.95}),
    payload({"Ammonia": 1.0, "Toluene": 0.05, "Ethanol": 0.94}))
check("父值 < floor 的类崩塌不算违规", low["passed"] is True, low)

# 缺数据时放行，不误杀
missing = cs.class_guard({}, payload({"Ammonia": 1.0}))
check("父侧缺召回 -> 不激活且放行", missing["passed"] is True and missing["active"] is False)
part = cs.class_guard(payload({"Ammonia": 1.0, "Ethanol": None}),
                      payload({"Ammonia": 1.0, "Ethanol": 0.2}))
check("单类召回为 None 时跳过该类", part["passed"] is True and part["checked"] == 1, part)
nonfinite = cs.class_guard(payload({"Ammonia": float("nan"), "Ethanol": 0.9}),
                           payload({"Ammonia": 0.1, "Ethanol": 0.89}))
check("NaN 召回被丢弃，不制造假违规", nonfinite["passed"] is True, nonfinite)
bad_range = cs.class_guard(payload({"Ammonia": 1.7}), payload({"Ammonia": 0.1}))
check("越界值（>1）被丢弃", bad_range["passed"] is True, bad_range)

# 候选侧缺类
gone = cs.class_guard(payload({"Ammonia": 1.0, "Ethanol": 0.9}),
                      payload({"Ammonia": 1.0}))
check("候选缺某类时该不算违规（无法比较）", gone["passed"] is True and gone["checked"] == 1, gone)

print("\n四、连续否决：只统计同一实验条件（阶段 + 父模型 + 数据指纹）")
SCOPE = ("A-stage-06", "art-p", {"train": "t1", "validation": "v1"})
REJECT = "保留父模型（逐类护栏否决）"


def rec(selection, stage="A-stage-06", parent="art-p", data=("t1", "v1")):
    return {"configuration": {"selection": selection, "stage": stage, "parent_id": parent,
                              "data_hashes": {"train": data[0], "validation": data[1]}}}


hist = [rec(REJECT) for _ in range(3)]
check("同条件连续 3 次否决 -> streak=3", cs._guard_streak(hist, *SCOPE) == 3,
      cs._guard_streak(hist, *SCOPE))
reset = [rec(REJECT), rec("采用候选")]
check("最近一次是采纳 -> streak=0", cs._guard_streak(reset, *SCOPE) == 0,
      cs._guard_streak(reset, *SCOPE))
# 0.4.12 的真实缺陷：别的阶段、别的父模型的否决会累加到当前轮上，把熔断点着。
foreign = [rec(REJECT, stage="A-stage-04", parent="art-old"),
           rec(REJECT, stage="A-stage-05", parent="art-old")]
check("其他阶段、其他父模型的否决不累积 -> streak=0",
      cs._guard_streak(foreign, *SCOPE) == 0, cs._guard_streak(foreign, *SCOPE))
check("同阶段但父模型不同 -> streak=0",
      cs._guard_streak([rec(REJECT, parent="art-old")], *SCOPE) == 0,
      cs._guard_streak([rec(REJECT, parent="art-old")], *SCOPE))
check("同阶段同父但数据指纹不同 -> streak=0",
      cs._guard_streak([rec(REJECT, data=("t0", "v0"))], *SCOPE) == 0,
      cs._guard_streak([rec(REJECT, data=("t0", "v0"))], *SCOPE))
legacy = [{"configuration": {"selection": REJECT, "stage": "A-stage-06", "parent_id": "art-p"}}]
check("缺数据指纹的老记录不计入 -> streak=0", cs._guard_streak(legacy, *SCOPE) == 0,
      cs._guard_streak(legacy, *SCOPE))
check("无法确认决定的记录会中断连续计数",
      cs._guard_streak([rec(REJECT), rec("")], *SCOPE) == 0)
check("缺作用域的记录会中断连续计数",
      cs._guard_streak([rec(REJECT), {"configuration": {}}], *SCOPE) == 0)
check("当前缺验证数据指纹时不匹配", cs._guard_streak(hist, *SCOPE[:2], {"train": "t1"}) == 0)
structured = rec("保留父模型")
structured["configuration"]["blocked_by"] = "epoch"
check("优先按结构化原因识别训练期否决", cs._guard_streak([structured], *SCOPE) == 1)
structured["configuration"].update(blocked_by="score", selection=REJECT)
check("分数拒绝优先于历史文案", cs._guard_streak([structured], *SCOPE) == 0)
check("patience 默认 2", cs.CLASS_GUARD_PATIENCE == 2, cs.CLASS_GUARD_PATIENCE)

print("\n五、采纳决策表：训练期护栏不可被任何熔断解除")
for beats in (True, False):
    for eligible in (True, False):
        for passed in (True, False):
            got = cs.decide_adoption(beats, eligible, passed)
            want = beats and eligible and passed
            check(f"beats={beats} epoch_ok={eligible} guard_ok={passed} -> adopt={want}",
                  got["adopt"] is want, got)
            if not want:
                expect_block = "score" if not beats else ("epoch" if not eligible else "candidate")
                check(f"  阻断层 = {expect_block}", got["blocked_by"] == expect_block, got)
            else:
                check("  通过时 blocked_by 为空", got["blocked_by"] is None, got)
# 关键回归：0.4.12 在这里返回 adopt=True（熔断把两层都放开了）
check("训练期无合格 epoch 时，即使熔断点了也必须保留父模型",
      cs.decide_adoption(True, False, False)["adopt"] is False,
      cs.decide_adoption(True, False, False))

print("\n六、崩塌类检测（用于 prompt 引导 balanced）")
check("第 8 轮父状态检出 Toluene 崩塌", cs._collapsed_classes(
    {"validation": payload(ROUNDS[7]["parent"])}) == ["Toluene"],
    cs._collapsed_classes({"validation": payload(ROUNDS[7]["parent"])}))
check("健康状态检出为空", cs._collapsed_classes(
    {"validation": payload(ROUNDS[5]["cand"])}) == [],
    cs._collapsed_classes({"validation": payload(ROUNDS[5]["cand"])}))
check("第 1 轮父状态检出 Acetaldehyde（起点 0）",
      cs._collapsed_classes({"validation": payload(ROUNDS[0]["parent"])}) == ["Acetaldehyde"])

print("\n七、训练期护栏“主动降级”不是否决（0.4.15）")
# train.py 在父模型拿不到逐类召回参考时会把 guard_select 置 False，
# 报告里只留 {"enabled": False}。0.4.14 把这种形态判成 train_eligible=False，
# 于是该轮无论候选多好都 hold，且父模型/条件都不变，永远自愈不了。
def old_rule(on, gs):
    """0.4.14 的判定，用来证明这条回归确实抓得到旧行为。"""
    gs = gs or {}
    evaluated = gs.get("enabled") is True and isinstance(gs.get("eligible"), bool)
    return (not on) or (evaluated and gs["eligible"])

degraded_report = {"enabled": False}
check("降级报告：放行且标记 degraded",
      cs.resolve_train_eligible(True, degraded_report) == (True, True, "guard_disabled_in_training"),
      cs.resolve_train_eligible(True, degraded_report))
check("降级报告在 0.4.14 的旧规则下被判成 hold（回归点存在）",
      old_rule(True, degraded_report) is False, old_rule(True, degraded_report))
check("降级报告的 note 可落进回执", 
      cs.resolve_train_eligible(True, degraded_report)[2] == "guard_disabled_in_training")
check("护栏整体关闭：放行且不标 degraded",
      cs.resolve_train_eligible(False, {}) == (True, False, None))
check("启用且有结论 True：放行",
      cs.resolve_train_eligible(True, {"enabled": True, "eligible": True}) == (True, False, None))
check("启用且有结论 False：否决",
      cs.resolve_train_eligible(True, {"enabled": True, "eligible": False}) == (False, False, None))
check("启用却缺 eligible：保守 hold",
      cs.resolve_train_eligible(True, {"enabled": True}) == (False, False, "guard_missing_verdict"))
check("报告为空 dict：按降级处理",
      cs.resolve_train_eligible(True, {}) == (True, True, "guard_disabled_in_training"))
check("报告为 None：按降级处理",
      cs.resolve_train_eligible(True, None) == (True, True, "guard_disabled_in_training"))
check("报告是非 dict：按降级处理",
      cs.resolve_train_eligible(True, "broken") == (True, True, "guard_disabled_in_training"))
check("eligible 是 1 而不是 True：不当作结论",
      cs.resolve_train_eligible(True, {"enabled": True, "eligible": 1})[0] is False,
      cs.resolve_train_eligible(True, {"enabled": True, "eligible": 1}))
check("降级放行后仍要过分数与候选护栏",
      cs.decide_adoption(True, True, False)["blocked_by"] == "candidate")
check("降级 + 未超过父：仍然保留父模型",
      cs.decide_adoption(False, True, True)["blocked_by"] == "score")

print("\n八、参数可被环境变量覆盖")
import importlib
import os
for key, val, attr, expect in (("A_CLASS_GUARD", "0", "CLASS_GUARD_ON", False),
                               ("A_CLASS_GUARD_REL", "0.2", "CLASS_GUARD_REL", 0.2),
                               ("A_CLASS_GUARD_PATIENCE", "5", "CLASS_GUARD_PATIENCE", 5)):
    os.environ[key] = val
    importlib.reload(cs)
    check(f"{key}={val} -> {attr}={expect}", getattr(cs, attr) == expect, getattr(cs, attr))
    os.environ.pop(key, None)
importlib.reload(cs)

total = CHECKS[0]
print("\n" + "=" * 60)
if FAILS:
    print(f"失败 {len(FAILS)} / {total}：{FAILS}")
    sys.exit(1)
print(f"全部通过：{total} 条检查")
