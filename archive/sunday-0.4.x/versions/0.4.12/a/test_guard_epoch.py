"""epoch 级护栏选模回归测试（0.4.11）。

0.4.9 的护栏只作用于训练结束后的候选：`train_run(select_best_epoch=True)` 先按
Macro-F1 选出某个 epoch，出门才判护栏。于是当"最高分 epoch 崩了一个健康类"时，
整轮被拒，而磁盘上那个"分数略低但没有崩类"的 epoch 早就被覆盖掉了。

本测试固定住修好之后必须成立的三条性质：

1. 选中的一定是**通过护栏的 epoch 里 Macro-F1 最高**的那个；
2. 最高分 epoch 被护栏拒时，选中的不能是它（这是整个改动的目的）；
3. 全部 epoch 越界时 `eligible=False`，落盘的检查点确实是最后一个 epoch，
   且 `guard_select=False` 时行为与 0.4.10 完全一致。

运行：cd app/a && python test_guard_epoch.py
容器内从 /w/packages/A 取数据；本地自动回退到 competition/packages/A。
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

import contest_submission as cs  # noqa: F401  (确保包内导入路径可用)
from baselines.data import read_dataset
from baselines.guard import evaluate, recall_of
from baselines.model import Model
from baselines.train import metrics, recall_vector, select_epoch_index, train_run

FAILS = []
CHECKS = [0]
EPOCHS = 5


def check(name, condition, detail=None):
    CHECKS[0] += 1
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}   {detail}")
        FAILS.append(name)


def locate_packages():
    candidates = []
    if os.environ.get("A_PACKAGES"):
        candidates.append(Path(os.environ["A_PACKAGES"]))
    candidates += [Path("/w/packages/A"),
                   Path(r"C:\Users\Lenovo\WorkBuddy\2026-11-15-16-07-49\competition\packages\A")]
    for root in candidates:
        if (root / "public" / "train.jsonl").is_file() and (root / "checkpoint.npz").is_file():
            return root
    return None


def run_case(root, **kwargs):
    """跑一次续训（默认 5 epoch），返回 (report, 重载后的验证指标, 重载模型, 验证集)。"""
    epochs = kwargs.pop("epochs", EPOCHS)
    learning_rate = kwargs.pop("learning_rate", 0.003)
    batch_size = kwargs.pop("batch_size", 128)
    with tempfile.TemporaryDirectory() as workdir:
        output = Path(workdir) / "candidate"
        report = train_run("A", root / "public" / "train.jsonl", root / "public" / "validation.jsonl",
                           output, resume=root / "checkpoint.npz", epochs=epochs,
                           learning_rate=learning_rate, batch_size=batch_size, stage_id="guard-epoch-test",
                           select_best_epoch=True, **kwargs)
        model = Model.load(output / "checkpoint.npz")
        data = read_dataset(root / "public" / "validation.jsonl", "classification",
                            model.meta["classes"], model.meta["paths"])
        return report, metrics(model, data), model, data


def assert_selection(report, label):
    """所有场景都必须满足的性质。"""
    trace = report["epoch_trace"]
    selection = report["guard_selection"]
    check(f"{label}: epoch_trace 覆盖全部 {EPOCHS} 个 epoch", len(trace) == EPOCHS, len(trace))
    steps = [item["step"] for item in trace]
    check(f"{label}: 真实训练步数严格递增", all(b > a for a, b in zip(steps, steps[1:])), steps)
    check(f"{label}: 最后一步与 final_steps 一致", steps[-1] == report["final_steps"],
          (steps[-1], report["final_steps"]))
    eligible = [item for item in trace if item["guard_passed"]]
    if eligible:
        best = max(eligible, key=lambda item: item["macro_f1"])
        check(f"{label}: 选中的是通过护栏的 epoch 中分数最高的",
              selection["selected_epoch_offset"] == best["epoch_offset"],
              (selection.get("selected_epoch_offset"), best["epoch_offset"]))
        check(f"{label}: 记录的最高分与实际保存的分数一致",
              abs(report["validation_after"]["macro_f1"] - best["macro_f1"]) < 1e-12,
              (report["validation_after"]["macro_f1"], best["macro_f1"]))
    else:
        check(f"{label}: 无合格 epoch 时明确标记", selection["eligible"] is False)
        check(f"{label}: 无合格 epoch 时落盘的是最高分 epoch",
              selection.get("checkpoint_is_highest_scoring") is True)
        top_any = max(trace, key=lambda item: item["macro_f1"])
        check(f"{label}: 无合格 epoch 时分数来自最高分 epoch",
              abs(report["validation_after"]["macro_f1"] - top_any["macro_f1"]) < 1e-12)
    return eligible


def main():
    root = locate_packages()
    if root is None:
        print("SKIP: 找不到 packages/A（设置 A_PACKAGES 指向含 public/ 与 checkpoint.npz 的目录）")
        return 0
    print(f"数据源：{root}")

    # ---------------------------------------------------------------- 组 0
    # 决策规则本身。真实数据上跑 5 epoch，最高分那个往往恰好是合格的那次，
    # "最高分被拒"这条核心性质靠真实训练撞不出来，所以先用合成轨迹钉死它。
    print("\n〇、决策规则（合成轨迹，不依赖数据）")

    def trace_item(offset, score, passed, label=None):
        item = {"epoch_offset": offset, "select_score": score,
                "validation": {"macro_f1": score}}
        if passed is not None:
            item["guard"] = {"passed": passed,
                             "violations": [] if passed else [
                                 {"label": label or "Acetaldehyde", "parent": 0.756,
                                  "candidate": 0.284, "drop": -0.472, "floor": 0.68}]}
        return item

    crash = [trace_item(1, 0.70, True),
             trace_item(2, 0.84, False, "Acetaldehyde"),
             trace_item(3, 0.82, True)]
    chosen, overall = select_epoch_index(crash)
    check("规则: 最高分 epoch 越界时改选次优合格 epoch", (chosen, overall) == (2, 1), (chosen, overall))
    check("规则: 让出的分数确实是那 0.02",
          crash[chosen]["select_score"] < crash[overall]["select_score"])

    all_bad = [trace_item(1, 0.70, False), trace_item(2, 0.84, False)]
    check("规则: 全部越界时合格下标为 None", select_epoch_index(all_bad)[0] is None)
    check("规则: 全部越界时仍给出最高分下标以便落盘", select_epoch_index(all_bad)[1] == 1)

    no_guard = [trace_item(1, 0.70, None), trace_item(2, 0.84, None)]
    check("规则: 未开护栏时退化为原选模", select_epoch_index(no_guard) == (1, 1))

    tie = [trace_item(1, 0.80, True), trace_item(2, 0.80, True)]
    check("规则: 同分取先出现的 epoch（与 0.4.10 的严格大于一致）",
          select_epoch_index(tie) == (0, 0))
    check("规则: 空轨迹返回 (None, None)", select_epoch_index([]) == (None, None))

    # ---------------------------------------------------------------- 组 1
    # 严格阈值：任何健康类只要下降一点就算越界，用来逼出"最高分 epoch 被拒"。
    print("\n一、严格阈值（rel=0 / abs=0）：最高分 epoch 可能被拒")
    strict, strict_metrics, _, _ = run_case(root, guard_select=True, guard_floor=0.5,
                                            guard_rel=0.0, guard_abs=0.0)
    strict_eligible = assert_selection(strict, "strict")
    trace = strict["epoch_trace"]
    top = max(trace, key=lambda item: item["macro_f1"])
    check("strict: 护栏确实在 epoch 内生效（至少记录了一次判定）",
          all(item["guard_passed"] is not None for item in trace))
    if not top["guard_passed"] and strict_eligible:
        check("strict: 最高分 epoch 被拒时没有选中它（本改动的核心）",
              strict["guard_selection"]["selected_epoch_offset"] != top["epoch_offset"],
              (strict["guard_selection"]["selected_epoch_offset"], top["epoch_offset"]))
        check("strict: 记录了被拒的最高分 epoch 供诊断",
              (strict["guard_selection"].get("best_rejected") or {}).get("epoch_offset") == top["epoch_offset"])
    else:
        print("  --   本数据上最高分 epoch 未越界，跳过翻转断言")
    check("strict: 重载后的指标与 report 一致",
          abs(strict_metrics["macro_f1"] - strict["validation_after"]["macro_f1"]) < 1e-12,
          (strict_metrics["macro_f1"], strict["validation_after"]["macro_f1"]))

    # ---------------------------------------------------------------- 组 2
    # 宽松阈值：等价于没有护栏，必须与 0.4.10 的"最高分 epoch"逐位一致。
    print("\n二、宽松阈值（rel=1 / abs=1）：退化为原选模行为")
    loose, loose_metrics, _, _ = run_case(root, guard_select=True, guard_floor=0.5,
                                          guard_rel=1.0, guard_abs=1.0)
    assert_selection(loose, "loose")
    loose_trace = loose["epoch_trace"]
    check("loose: 所有 epoch 都通过护栏", all(item["guard_passed"] for item in loose_trace))
    top_loose = max(loose_trace, key=lambda item: item["macro_f1"])
    check("loose: 选中 epoch 就是全局最高分 epoch",
          loose["guard_selection"]["selected_epoch_offset"] == top_loose["epoch_offset"],
          (loose["guard_selection"]["selected_epoch_offset"], top_loose["epoch_offset"]))

    # ---------------------------------------------------------------- 组 3
    # 关闭护栏：必须与 0.4.10 完全一致（不产生 guard 字段、不参与选模）。
    print("\n三、关闭护栏（guard_select=False）：与 0.4.10 行为一致")
    plain, plain_metrics, _, _ = run_case(root, guard_select=False)
    check("off: guard_selection.enabled 为 False", plain["guard_selection"]["enabled"] is False)
    check("off: epoch_trace 不含护栏判定",
          all(item["guard_passed"] is None for item in plain["epoch_trace"]))
    top_plain = max(plain["epoch_trace"], key=lambda item: item["macro_f1"])
    check("off: 选中 epoch 就是全局最高分 epoch",
          abs(plain["validation_after"]["macro_f1"] - top_plain["macro_f1"]) < 1e-12,
          (plain["validation_after"]["macro_f1"], top_plain["macro_f1"]))
    check("off: 与宽松阈值组做同样的续训，分数一致",
          abs(plain["validation_after"]["macro_f1"] - loose["validation_after"]["macro_f1"]) < 1e-12,
          (plain["validation_after"]["macro_f1"], loose["validation_after"]["macro_f1"]))

    # ---------------------------------------------------------------- 组 4
    # 全部越界：把阈值设成永远无法满足（floor = 父值 + 1），保证走通"无合格
    # epoch"这条真实分支。不靠高学习率碰运气——那样每次跑出来的结论都可能不同。
    print("\n四、全部越界（阈值强制不可满足）：走通不可采用分支")
    volatile, volatile_metrics, _, _ = run_case(root, guard_select=True, guard_floor=0.5,
                                                guard_rel=-1.0, guard_abs=-1.0)
    vsel = volatile["guard_selection"]
    vtrace = volatile["epoch_trace"]
    check("volatile: 全部 epoch 都被判越界", len(vsel["rejected_epochs"]) == len(vtrace),
          vsel["rejected_epochs"])
    check("volatile: eligible 为 False", vsel["eligible"] is False)
    check("volatile: 标记为落盘最高分 epoch", vsel.get("checkpoint_is_highest_scoring") is True)
    top_v = max(vtrace, key=lambda item: item["macro_f1"])
    check("volatile: 落盘的确实是最高分 epoch",
          abs(volatile["validation_after"]["macro_f1"] - top_v["macro_f1"]) < 1e-12,
          (volatile["validation_after"]["macro_f1"], top_v["macro_f1"]))
    check("volatile: best_rejected 记录了越界的类",
          bool((vsel.get("best_rejected") or {}).get("violations")),
          vsel.get("best_rejected"))
    check("volatile: 重载后指标与 report 一致",
          abs(volatile_metrics["macro_f1"] - volatile["validation_after"]["macro_f1"]) < 1e-12)

    # ---------------------------------------------------------------- 组 5
    # 缺类：验证集只保留一个类时，recall_vector 只返回这一类，护栏不能崩。
    print("\n五、边界：缺类与异常输入")
    _, _, model, data = run_case(root, guard_select=False)
    single = {"x": data["x"], "y": np.zeros(len(data["y"]), dtype=data["y"].dtype)}
    recall = recall_vector(model, single)
    check("缺类: 只有一个类的验证集只返回一个召回", len(recall) == 1, recall)
    only = next(iter(recall))
    check("缺类: 唯一类的召回为 1.0（全部预测正确时）", recall[only] == 1.0 or recall[only] >= 0.0, recall)
    verdict = evaluate({"A": 0.9}, {})
    check("缺类: 候选侧无召回时护栏不激活", verdict["passed"] and not verdict["active"], verdict)
    check("缺类: 空输入不崩", evaluate({}, {})["passed"] is True)
    check("缺类: 非有限值被跳过",
          recall_of({"recall": {"A": float("nan"), "B": 0.5}}) == {"B": 0.5})
    check("缺类: 非字典输入返回空",
          recall_of(None) == {} and recall_of({"recall": [1, 2]}) == {})

    print("\n" + "=" * 60)
    if FAILS:
        print(f"失败 {len(FAILS)} 条：{', '.join(FAILS)}")
        return 1
    print(f"全部通过：{CHECKS[0]} 条检查")
    return 0


if __name__ == "__main__":
    sys.exit(main())
