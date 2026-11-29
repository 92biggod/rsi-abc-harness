"""Gas recognition on the official A checkpoint, using the workspace v2 SDK."""
import json
import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path

from baselines.model import Model
from baselines.data import read_dataset
from baselines.ethanol_ethylene import LOGISTIC_GATE, LOGISTIC_L2
from baselines import guard as class_guard_module
from baselines.predict import predict as baseline_predict
from baselines.train import train_run
import numpy as np

TASKS = ["classification"]
DEFAULT_SHAPE_BOUNDARY = -0.25

# ---------------------------------------------------------------------------
# 逐类护栏（class_guard）
#
# 采纳条件原来是 `candidate_macro_f1 > parent_macro_f1`，只看六类等权的**总和**。
# 于是"用一两个大类崩塌换一堆小类微涨"的交易会被批准：
#   2026-11-29 复盘第 7 次试运行的 10 轮，第 8 轮（A-stage-06）总分 +0.0377，
#   代价 Acetaldehyde 0.756 -> 0.284、Ethanol 0.934 -> 0.690，杠杆 12.5x。
#   该笔采纳后 Acetaldehyde 再没收复（0.284 -> 0.315 -> 0.310），
#   A 的公开验证从 0.9391 一路压到 0.8334。
#
# 判据刻意用**相对**跌幅而不是绝对阈值，因为六类的基础水平差异很大
# （Ammonia 恒 1.0、Acetaldehyde 起点 0.0），绝对 δ 必然要么误伤要么漏挡：
#   父值 >= CLASS_GUARD_FLOOR 的类（健康的类）允许跌 min(ABS, REL * 父值)；
#   父值低于 floor 的类不受保护——它本来就差，救别的类时牺牲它是合理的。
# 用真实 10 轮复核：9 轮决策不变，只把第 8 轮那笔翻成拒绝，
# 第 1 轮那笔 +0.1976 的大改善（Ethanol -0.055）不被误伤。
#
# 安全性：拒绝等于 hold。A 在 stage-05 之后 hold 在 0.815，
# 而官方基线是 0.603，所以"少采纳"永远不会掉到基线以下。
# ---------------------------------------------------------------------------
CLASS_GUARD_ON = os.environ.get("A_CLASS_GUARD", "1") not in ("0", "false", "False", "")
CLASS_GUARD_FLOOR = float(os.environ.get("A_CLASS_GUARD_FLOOR", "0.5") or 0.5)
CLASS_GUARD_REL = float(os.environ.get("A_CLASS_GUARD_REL", "0.10") or 0.10)
CLASS_GUARD_ABS = float(os.environ.get("A_CLASS_GUARD_ABS", "0.10") or 0.10)
# 连续否决计数：同一实验条件下被护栏否到第 N 次时，换方案而不是继续硬试同一方案。
# 它**不再**用于放行候选——0.4.12 的熔断会连训练期护栏一起解除，
# 于是"5 个 epoch 全部越界"的轮次照样采用候选，回执里同时写着"采用候选"和"不可采用"。
CLASS_GUARD_PATIENCE = int(float(os.environ.get("A_CLASS_GUARD_PATIENCE", "2") or 2))
# Each candidate starts from the checkpoint selected by the host for this round.
PLANS = {
    "standard": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5},
    "ethanol_ethylene_review": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5,
                               "ethanol_ethylene_gate": 0.2, "ethanol_ethylene_method": "centroid"},
    "ethanol_ethylene_logistic": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5,
                                 "ethanol_ethylene_gate": 0.2, "ethanol_ethylene_method": "logistic"},
    "shape_direct": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "shape_boundary": 0.0},
    "shape_cautious": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "shape_margin": 0.1},
    "shape_strict": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "shape_margin": 0.25},
    "gentle": {"learning_rate": 0.001, "batch_size": 128, "epochs": 5},
    "feature_noise": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "feature_noise_std": 0.1},
    "short": {"learning_rate": 0.003, "batch_size": 128, "epochs": 2},
    "step_decay": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "decay_after": 3, "end_lr": 0.001},
    "balanced": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "balance_power": 1.0},
    "gain_jitter": {"learning_rate": 0.003, "batch_size": 128, "epochs": 5, "log_gain_std": 0.6},
    "balanced_gain": {"learning_rate": 0.003, "batch_size": 128, "epochs": 10, "balance_power": 0.7, "log_gain_std": 0.6},
    "long": {"learning_rate": 0.001, "batch_size": 128, "epochs": 20},
    "small_batch": {"learning_rate": 0.003, "batch_size": 32, "epochs": 5},
    "small_batch_gentle": {"learning_rate": 0.001, "batch_size": 32, "epochs": 1},
}
PLANS = {name: {"shape_boundary": DEFAULT_SHAPE_BOUNDARY, "shape_margin": 0.0, **options}
         for name, options in PLANS.items()}

# ---------------------------------------------------------------------------
# 方案选择：偏好顺序与成本闸
#
# 真实回执（第 7 次试运行，trial-fb2c2573）的 10 轮全部 `plan=standard`、
# `used_fallback=true`，也就是说 16 个方案的表格从没起过作用：
#   `fallback = next(iter(available))` 取的是字典第一个 key，standard 恒排第一。
# 同时 report.costs 反推 A 的 completion 每轮都顶在 min(384, max_output_tokens) 上
# （B 也是每轮恰好 96），说明模型在说话、只是被截断，严格 json.loads 必然失败。
#
# 因此这里定三件事：
#   1. 回退不再依赖字典顺序，用显式的 PLAN_ORDER：standard 之后按"离 standard 多远"排
#      （同 lr 只改衰减 → 更短 → 更小 lr → 小批 → 结构类 → 平衡类）。
#   2. 成本闸：epoch 超过 standard 两倍的方案不进候选，避免模型一开口就点 20 epoch。
#   3. 同阶段、同父模型上跑过的方案不再重跑——那是同一个检查点，重跑等于白烧一轮。
# ---------------------------------------------------------------------------
_PREFERRED_PLANS = (
    "standard", "step_decay", "short", "gentle", "small_batch_gentle",
    "feature_noise", "small_batch",
    "shape_direct", "shape_cautious", "shape_strict",
    "ethanol_ethylene_review", "ethanol_ethylene_logistic",
    "balanced", "balanced_gain", "gain_jitter", "long",
)
# 自愈式拼接：PLANS 里新增/删除方案不会让这里抛错，只是排到末尾。
PLAN_ORDER = tuple(n for n in _PREFERRED_PLANS if n in PLANS) + tuple(n for n in PLANS if n not in _PREFERRED_PLANS)
PLAN_EPOCH_BUDGET = int(float(os.environ.get("A_PLAN_EPOCH_BUDGET", str(2 * PLANS["standard"]["epochs"])) or 10))
A_PLAN_ALLOW_EXPENSIVE = os.environ.get("A_PLAN_ALLOW_EXPENSIVE", "0") not in ("0", "false", "False", "")
# 一键退回"只信回退序"（等价于 0.4.11 的行为但顺序可控）：A_PLAN_MODEL_CHOICE=0
A_PLAN_MODEL_CHOICE = os.environ.get("A_PLAN_MODEL_CHOICE", "1") not in ("0", "false", "False", "")


def diagnostics(model, data):
    labels = model.meta["classes"]
    size = len(labels)
    predictions = model.predict(data["x"]).argmax(axis=1)
    matrix = np.bincount(size * data["y"] + predictions, minlength=size**2).reshape(size, size)
    counts = matrix.sum(axis=1)
    recall = {label: float(matrix[i, i] / counts[i]) if counts[i] else None
              for i, label in enumerate(labels)}
    return {"labels": labels, "confusion_true_by_pred": matrix.tolist(), "recall": recall}


def _mentions(key, text):
    """text 里是否作为独立词出现了方案名（balanced 不能匹配到 balanced_gain）。"""
    return re.search(r"(?<![a-z0-9_])" + re.escape(key) + r"(?![a-z0-9_])", text) is not None


def _plan_token(name, available):
    """把模型给的一段文本归一成 available 里的方案名；认不出返回 None。"""
    if not isinstance(name, str):
        return None
    token = name.strip().strip("`\"'*。.，,：:;；()（）[]【】 \t").lower()
    if not token:
        return None
    if token in available:
        return token
    for key in sorted(available, key=len, reverse=True):
        if _mentions(key, token):
            return key
    return None


def _json_blobs(text):
    """按优先级吐出可能的 JSON 片段：原文、代码块、括号配对出的对象、被截断的残片。"""
    raw = text.strip()
    yield raw
    for item in re.findall(r"```(?:json)?\s*(.*?)```", raw, re.S):
        yield item.strip()
    start = raw.find("{")
    seen = 0
    while start >= 0 and seen < 4:
        seen += 1
        depth, in_string, escape, closed = 0, False, False, False
        for index in range(start, len(raw)):
            char = raw[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    yield raw[start:index + 1]
                    closed = True
                    break
        if not closed:
            yield raw[start:]          # 被 384 token 截断的残片
        start = raw.find("{", start + 1)


def parse_plan_answer(text, available):
    """从模型回答里取方案名，返回 {status, plan, hypothesis, note}。

    为什么不要求严格 JSON：平台给的 completion 上限是 384，而回执 report.costs
    反推 A 每轮都顶在这个上限上（≈384×10），严格的 json.loads 必然在截断处失败——
    这正是 10/10 全走 fallback 的直接原因。所以改成"第一行只写方案名"，
    并把 JSON 降级为四种可选形态之一：

        json        完整 JSON（原文/代码块/前后夹散文都能配对出来）
        plan_field  被截断的 JSON 里，plan 字段已经写出来了
        first_line  首行就是方案名（新的默认契约）
        declared    全文只提到一个方案名

    出现多个方案名（散文里比较两个方案）时不猜，交给调用方回退。
    """
    raw = (text or "").strip()
    if not raw:
        return {"status": "empty", "plan": None, "hypothesis": "", "note": "模型返回空文本"}
    for blob in _json_blobs(raw):
        try:
            answer = json.loads(blob)
        except ValueError:
            continue
        if not isinstance(answer, dict):
            continue
        name = _plan_token(answer.get("plan") or answer.get("name") or answer.get("方案"), available)
        if name:
            why = answer.get("hypothesis") or answer.get("why") or answer.get("reason") or ""
            return {"status": "json", "plan": name,
                    "hypothesis": str(why).strip()[:500], "note": "完整 JSON"}
    match = re.search(r'"?plan"?\s*[:=]\s*"([A-Za-z_]+)"', raw)
    if match:
        name = _plan_token(match.group(1), available)
        if name:
            return {"status": "plan_field", "plan": name,
                    "hypothesis": raw[:300], "note": "从截断 JSON 的 plan 字段取到"}
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if lines:
        # 首行必须是**方案名本身**，不能是"含方案名的一句话"——
        # 否则"standard 更稳但 balanced 能救类"会被按首个匹配取成 standard。
        token = lines[0].strip("`\"'*。.，,：:;；()（）[]【】 \t").lower()
        if token in available:
            rest = "\n".join(lines[1:]).strip()
            return {"status": "first_line", "plan": token,
                    "hypothesis": (rest or lines[0])[:500], "note": "首行方案名"}
    hits = [key for key in available if _mentions(key, raw.lower())]
    if len(hits) == 1:
        return {"status": "declared", "plan": hits[0], "hypothesis": raw[:300],
                "note": "全文只提到一个方案名"}
    if hits:
        return {"status": "unparsed", "plan": None, "hypothesis": "",
                "note": "提到多个方案名：" + "、".join(hits[:4])}
    return {"status": "unparsed", "plan": None, "hypothesis": "", "note": "未找到方案名"}


def order_plans(available, prefer=()):
    """按 PLAN_ORDER 给本轮候选排序；prefer 里的方案按 prefer 的顺序提到最前。

    回退不能再用 `next(iter(available))`——那取的是字典第一个 key，
    只要 standard 没被标记为 tried 就永远回 standard，16 个方案形同虚设。
    """
    head = [name for name in prefer if name in available]
    tail = [name for name in PLAN_ORDER if name in available and name not in head]
    tail += [name for name in available if name not in PLAN_ORDER and name not in head]
    return head + tail


def _offer_plans():
    """本轮可以进 prompt 的方案，以及被成本闸挡掉的方案。"""
    allowed, excluded = {}, []
    for name, options in PLANS.items():
        if not A_PLAN_ALLOW_EXPENSIVE and options["epochs"] > PLAN_EPOCH_BUDGET:
            excluded.append(name)
        else:
            allowed[name] = options
    if not allowed:
        return dict(PLANS), []
    return allowed, excluded


def stage_attempts(history, rnd, data_hashes):
    """同阶段、同父模型、同数据上已有决定的方案。"""
    found = []
    for record in history or []:
        config = record.get("configuration") or {}
        if not _same_scope(config, rnd.stage_id, rnd.parent.artifact_id, data_hashes):
            continue
        if config.get("plan") not in PLANS or not config.get("selection"):
            continue
        found.append({"id": record.get("id"), "plan": config.get("plan"),
                      "selection": str(config.get("selection") or ""),
                      "violations": (config.get("class_guard") or {}).get("violations") or []})
    return found


def _answer_text(receipt):
    """取模型回答正文。

    `ModelReceipt.text` 在 content 不是字符串时返回 ""（SDK 只认 str），
    有的宿主会把 content 拆成分片列表，此时 text 恒为空、json.loads("") 必失败。
    这里把 response 里的分片也拼起来，顺便让"空文本"变成一个能被记录的事实。
    """
    text = getattr(receipt, "text", "") or ""
    if text.strip():
        return text
    response = getattr(receipt, "response", None)
    if not isinstance(response, dict):
        return ""
    try:
        content = response["choices"][0]["message"].get("content")
    except (KeyError, IndexError, TypeError):
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                value = item.get("text") or item.get("content")
                if isinstance(value, str):
                    parts.append(value)
        return "".join(parts)
    return ""


def _plan_prompt(rnd, available, recent, evidence, prev, order, collapsed):
    lines = [
        '针对 A 的 Macro-F1 选择下一次受控续训实验。先看父模型的类别召回和以往结果。'
        '只从本轮 plans 中选择，不要发明新方案。默认形状边界 −0.25，用 standard 建立对照。',
        '已有对照时，若乙醇与乙烯有双向误判，优先检验 ethanol_ethylene_review（复核门槛 0.2）；'
        '若窄门槛仍有较多乙烯误判为乙醇，可测试 ethanol_ethylene_logistic。'
        '小批量续训若出现分数波动或乙醛误报反弹，可试 small_batch_gentle。'
        '若需要测量边界偏移的作用，可用 shape_direct；若误报多，可对照 shape_cautious 或 shape_strict。',
        '输出格式：第一行只写方案名（必须是 plans 的 key，小写英文，不加引号、不加代码块、不写成 JSON）；'
        '第二行起写不超过 40 字的理由与可验证预期。除这两部分外不要输出任何内容。',
    ]
    if collapsed:
        lines.append(f"父模型上 {'、'.join(collapsed)} 的召回已低于 {CLASS_GUARD_FLOOR:.2f}，"
                     "属于类别不均衡造成的单类崩塌；balanced 按类别频数反比抽样，是针对这一类的方案。")
    if prev is not None:
        lines.append(f"同一条件最近一轮 {prev['id']} 用 {prev['plan']} 续训后"
                     f"保留了父模型（{prev['selection']}）。同一父模型和数据上重跑同一方案会得到同一个检查点，"
                     f"本轮必须换方案；按偏好顺序建议 {order[0]}。")
    payload = {"round": rnd.round_index, "plans": available, "recent": recent,
               "parent_id": rnd.parent.artifact_id, "stage": rnd.stage_id,
               "parent_diagnostics": evidence}
    return "\n".join(lines) + "\n" + json.dumps(payload, ensure_ascii=False)


def choose_plan(rnd, history, evidence, data_hashes):
    """返回 (plan, hypothesis, call_id, used_fallback, info)。"""
    recent = []
    for record in history[-10:]:
        config = record.get("configuration") or {}
        recent.append({"id": record["id"], "plan": config.get("plan"),
                       "parent_id": config.get("parent_id"), "stage": config.get("stage"),
                       "selection": config.get("selection"), "reason": str(record.get("reason", ""))[:300]})
    tried = set()
    for record in history:
        config = record.get("configuration") or {}
        plan = config.get("plan")
        if (plan in PLANS and config.get("parent_id") == rnd.parent.artifact_id
                and config.get("select_best_epoch") is True
                and config.get("data_hashes") == data_hashes
                and all(config.get(k) == v for k, v in PLANS[plan].items())):
            tried.add(plan)
    offered, excluded = _offer_plans()
    available = {k: v for k, v in offered.items() if k not in tried} or offered
    if not history:
        available = {name: options for name, options in available.items()
                     if options["shape_boundary"] == DEFAULT_SHAPE_BOUNDARY and options["shape_margin"] == 0.0
                     and "ethanol_ethylene_gate" not in options} or available
    attempts = stage_attempts(history, rnd, data_hashes)
    prev = attempts[-1] if attempts else None
    streak = _guard_streak(history, rnd.stage_id, rnd.parent.artifact_id, data_hashes)
    # 只有同一条件的历史决定才能影响针对护栏的方案偏好。
    escalated = bool(prev or streak >= CLASS_GUARD_PATIENCE)
    prefer = ()
    if streak and prev and prev["violations"]:
        prefer = ("balanced", "balanced_gain", "gentle", "step_decay")
    elif escalated:
        prefer = ("step_decay", "short", "gentle", "small_batch_gentle")
    order = order_plans(available, prefer)
    prompt = _plan_prompt(rnd, available, recent, evidence, prev, order, _collapsed_classes(evidence))
    receipt = rnd.model([{"role": "user", "content": prompt}],
                        max_tokens=min(384, rnd.max_output_tokens), temperature=0)
    text = _answer_text(receipt)
    parsed = parse_plan_answer(text, available)
    info = {"status": parsed["status"], "note": parsed["note"],
            "raw_head": text[:200], "offered": order, "excluded": excluded,
            "attempt": len(attempts) + 1, "escalated": escalated, "streak": streak,
            "previous_plan": prev.get("plan") if prev else None,
            "chosen": parsed["plan"], "declined": [name for name in tried if name in offered]}
    if parsed["plan"] and A_PLAN_MODEL_CHOICE:
        hypothesis = parsed["hypothesis"].strip() or f"模型选定 {parsed['plan']}（{parsed['note']}）"
        return parsed["plan"], hypothesis[:500], receipt.call_id, False, info
    if parsed["plan"]:
        info["status"] = "model_choice_disabled"
        info["note"] = f"模型选了 {parsed['plan']}，但 A_PLAN_MODEL_CHOICE=0"
        info["chosen"] = None
    fallback = order[0]
    reason = (f"未采用模型选择（{info['status']}：{info['note']}），"
              f"按偏好顺序检验 {fallback}。")
    return fallback, reason, receipt.call_id, True, info


def _recall_of(diagnostics_payload):
    """从 diagnostics() 的返回里取逐类召回；缺失或非有限值一律跳过。"""
    return class_guard_module.recall_of(diagnostics_payload)


def class_guard(parent_diagnostics, candidate_diagnostics):
    """逐类护栏：禁止用健康类的崩塌去换总分。

    判据本身在 `baselines/guard.py`——训练期的 epoch 筛选和这里的采纳检查
    必须用同一份代码，否则两边会对同一个检查点给出不同结论。
    本函数只负责把环境变量的阈值传进去，保持 0.4.9 的对外签名不变。
    """
    return class_guard_module.evaluate(
        _recall_of(parent_diagnostics), _recall_of(candidate_diagnostics),
        floor=CLASS_GUARD_FLOOR, rel=CLASS_GUARD_REL, abs_drop=CLASS_GUARD_ABS)


GUARD_REJECT_TOKEN = "护栏否决"


def _same_scope(config, stage, parent_id, data_hashes):
    """这条历史记录是否属于当前这组实验条件（阶段 + 父模型 + 数据指纹）。

    三项任一不同就不是同一场对照：换阶段意味着数据分布变了，换父模型意味着
    候选已经生效，数据指纹变了意味着重跑同一方案会得到不同检查点。
    缺指纹的老记录一律视为不同条件——宁可少算一次否决，也不能跨条件误判。
    """
    if not stage or not parent_id or not isinstance(data_hashes, dict):
        return False
    if not all(isinstance(data_hashes.get(key), str) and data_hashes[key]
               for key in ("train", "validation")):
        return False
    if config.get("stage") != stage:
        return False
    if config.get("parent_id") != parent_id:
        return False
    return config.get("data_hashes") == data_hashes


def _guard_streak(history, stage, parent_id, data_hashes):
    """同一实验条件下，连续多少轮因逐类护栏否决而保留父模型。

    0.4.12 及以前不区分条件：第 7、8 轮的否决会一路累加到后面的阶段上，
    于是熔断在毫不相干的阶段、对着另一个父模型被触发。
    """
    streak = 0
    for record in reversed(list(history or [])):
        config = record.get("configuration") or {}
        if not _same_scope(config, stage, parent_id, data_hashes):
            break
        if "blocked_by" in config:
            rejected = config["blocked_by"] in ("epoch", "candidate")
        else:
            rejected = GUARD_REJECT_TOKEN in str(config.get("selection") or "")
        if not rejected:
            break
        streak += 1
    return streak


def decide_adoption(beats, train_eligible, guard_passed):
    """三层判据压成最终决定，独立成函数是为了能穷举验证。

    训练期护栏**不可**被任何熔断解除：它说的是"这一轮训练出来的每个 epoch
    都弄崩了某个健康类"，此时采纳最优的那个就是主动挑一个已知崩类的检查点。
    """
    if not beats:
        return {"adopt": False, "blocked_by": "score", "selection": "保留父模型"}
    if not train_eligible:
        return {"adopt": False, "blocked_by": "epoch",
                "selection": "保留父模型（逐类护栏否决：训练期无合格 epoch）"}
    if not guard_passed:
        return {"adopt": False, "blocked_by": "candidate",
                "selection": "保留父模型（逐类护栏否决）"}
    return {"adopt": True, "blocked_by": None, "selection": "采用候选"}


def resolve_train_eligible(class_guard_on, guard_selection):
    """把训练期报告的护栏状态翻译成"这个检查点能不能被采纳"。

    0.4.14 只认 `enabled is True and isinstance(eligible, bool)`，于是把
    `train.py` 的**主动降级**误判成"护栏不通过"：父模型拿不到逐类召回参考时
    （验证集某类 support 全为 0，或标签空间对不上），`guard_select` 会被置 False，
    报告里只留 `{"enabled": False}`。0.4.14 在这种情况下判 `train_eligible=False`，
    该轮无论候选多好都 hold，且下一轮父模型不变、条件不变，永远自愈不了。

    四种形态分开处理，返回 `(eligible, degraded, note)`：
      - 护栏整体关闭          -> 放行，不设限
      - 启用且有布尔结论      -> 结论本身
      - 启用但训练期主动降级  -> 放行 + degraded（没有护栏可依赖，按最高分 epoch 走）
      - 启用却缺结论          -> 保守 hold（报告畸形，不能当"通过"）
    """
    if not class_guard_on:
        return True, False, None
    gs = guard_selection if isinstance(guard_selection, dict) else {}
    enabled = gs.get("enabled") is True
    verdict = gs.get("eligible")
    if enabled and isinstance(verdict, bool):
        return bool(verdict), False, None
    if not enabled:
        return True, True, "guard_disabled_in_training"
    return False, False, "guard_missing_verdict"


def _collapsed_classes(evidence):
    """父模型上已经崩掉的类（公开验证有该类样本，但召回低于 floor）。"""
    recall = _recall_of((evidence or {}).get("validation"))
    return sorted(label for label, value in recall.items() if value < CLASS_GUARD_FLOOR)


def macro_f1(summary):
    if isinstance(summary, dict):
        metrics = summary.get("metrics", summary)
        if isinstance(metrics, dict):
            value = metrics.get("macro_f1")
            if type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1:
                return float(value)
    return None


def _sw_init(name, config):
    """《实验记录规范》：每轮训练落一个 SwanLab offline run。
    0.3.0 镜像漏装 swanlab，异常又被吞掉，导致全程零记录；现在失败也会在 config 里留痕。"""
    try:
        import swanlab
        log_dir = str(Path(os.environ.get("CONTEST_WORK", "/workspace")) / "swanlab-logs")
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        swanlab.init(mode="offline", project="zhixun-a", name=name, log_dir=log_dir, config=config)
        return True
    except Exception:
        return False


def _sw_log(payload, step=None):
    """SwanLab 打点。step 给定时按 step 绘图；SwanLab 要求 step 单调递增，
    调用方按 epoch_offset 递增、最后用 len(trace)+1 收尾。"""
    try:
        import swanlab
        if step is None:
            swanlab.log(payload)
        else:
            swanlab.log(payload, step=int(step))
    except Exception:
        pass


def _sw_finish():
    try:
        import swanlab
        swanlab.finish()
    except Exception:
        pass


def train(rnd):
    if rnd.dataset_key != "A" or rnd.task["task"] != "classification":
        raise ValueError("Expected the A gas classification contract")
    paths = rnd.parent.descriptor["checkpoint_paths"]
    if len(paths) != 1:
        raise ValueError("A requires one NumPy checkpoint")
    parent_path = rnd.parent.path(paths[0])
    parent = Model.load(parent_path)
    if parent.meta.get("profile") != "A":
        raise ValueError("Expected an A parent checkpoint")
    history = rnd.history()
    splits = {"train": rnd.data.train_path, "validation": rnd.data.validation_path}
    def read_split(split):
        return read_dataset(splits[split], "classification", parent.meta["classes"], parent.meta["paths"])

    validation = read_split("validation")
    training = read_split("train")
    data_hashes = {"train": training["sha256"], "validation": validation["sha256"]}
    evidence = {"train": diagnostics(parent, training),
                "validation": diagnostics(parent, validation)}
    plan, hypothesis, call_id, fallback, plan_info = choose_plan(rnd, history, evidence, data_hashes)
    options = PLANS[plan]
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    with tempfile.TemporaryDirectory(dir=work, prefix="gas-") as run_dir:
        candidate = Path(run_dir) / "candidate"
        report = train_run("A", splits["train"], splits["validation"], candidate, resume=parent_path,
                           stage_id=f"A-round-{rnd.round_index}", select_best_epoch=True,
                           guard_select=CLASS_GUARD_ON,
                           guard_floor=CLASS_GUARD_FLOOR, guard_rel=CLASS_GUARD_REL,
                           guard_abs=CLASS_GUARD_ABS, **options)
        gs = report.get("guard_selection") or {}
        epoch_guard_evaluated = gs.get("enabled") is True and isinstance(gs.get("eligible"), bool)
        # 训练期护栏"主动降级"（父模型缺逐类召回参考）不等于"没有合格 epoch"。
        train_eligible, guard_degraded, guard_note = resolve_train_eligible(CLASS_GUARD_ON, gs)
        model = Model.load(candidate / "checkpoint.npz")
        config = {"plan": plan, "data_hashes": data_hashes, "parent_id": rnd.parent.artifact_id, "stage": rnd.stage_id, **options, "used_fallback": fallback, "model_call_id": call_id,
                  # 方案选择的内情：为什么选它、模型到底回了什么、有没有被重复拦截。
                  # 10/10 全 fallback 那次回执里没有任何线索，只能靠这一组字段自证。
                  "plan_source": "fallback" if fallback else "model",
                  "plan_parse": {"status": plan_info["status"], "note": plan_info["note"],
                                 "raw_head": plan_info["raw_head"]},
                  "plan_attempt": plan_info["attempt"],
                  "plan_escalated": plan_info["escalated"],
                  "plan_previous": plan_info["previous_plan"],
                  "plan_declined": plan_info["declined"],
                  "plan_excluded": plan_info["excluded"],
                  "plan_offered": plan_info["offered"][:6],
                  "parent_diagnostics": evidence,
                  "candidate_validation": diagnostics(model, validation),
                  "select_best_epoch": True, "selected_epoch_offset": report["final_epochs"] - report["initial_epochs"],
                  "shape_margin_requested": report["shape_margin_requested"], "shape_boundary_requested": report["shape_boundary_requested"],
                  "shape_review_active": report["shape_review_active"],
                  "ethanol_ethylene_gate_requested": report["ethanol_ethylene_gate_requested"],
                  "ethanol_ethylene_method_requested": report["ethanol_ethylene_method_requested"],
                  "ethanol_ethylene_review_active": report["ethanol_ethylene_review_active"],
                  "local_before": report["validation_before"], "local_after": report["validation_after"],
                  "parent_checkpoint_sha256": report["parent_checkpoint_sha256"],
                  # Which epoch the trainer actually kept and why the better ones
                  # were dropped -- the formal report needs this to tell "the guard
                  # rejected the candidate" apart from "training found nothing".
                  "guard_selection": report.get("guard_selection")}
        change = (f"从父检查点续训 {options['epochs']} 个 epoch，学习率 {options['learning_rate']}，"
                  f"批大小 {options['batch_size']}。")
        if CLASS_GUARD_ON and train_eligible:
            change += f" 取通过护栏的 epoch 中验证 Macro-F1 最高的第 {config['selected_epoch_offset']} 个。"
        else:
            change += f" 保存验证 Macro-F1 最高的第 {config['selected_epoch_offset']} 个 epoch。"
        if report["shape_review_active"]:
            change += (f" 用当轮训练集拟合两类形状中心，乙醛判定边界为 {report['shape_boundary_requested']}，"
                       f"改判所需余量为 {report['shape_margin_requested']}。")
        elif report["shape_margin_requested"] is not None:
            change += " 当轮训练集无法区分两个形状中心，沿用六分类输出。"
        if report["ethanol_ethylene_review_active"]:
            method = report["ethanol_ethylene_method_requested"]
            gate = report["ethanol_ethylene_gate_requested"]
            if method == "logistic":
                config.update(ethanol_ethylene_logistic_gate=LOGISTIC_GATE, ethanol_ethylene_logistic_l2=LOGISTIC_L2)
                change += (f" 用当轮训练集的响应形状和相对幅度拟合乙醇与乙烯逻辑回归，L2 强度为 {LOGISTIC_L2}。"
                           f" 前两名为这两类且相对分差小于 {LOGISTIC_GATE} 时优先采用逻辑回归，"
                           f"其余情况按原有门槛 {gate} 执行类中心复核。")
            else:
                change += (" 用当轮训练集拟合乙醇与乙烯的响应形状和相对幅度，"
                           f"仅复核前两名为这两类且相对分差小于 {gate} 的样本。")
        elif report["ethanol_ethylene_gate_requested"]:
            change += " 当轮训练集缺少乙醇或乙烯，跳过这组复核。"
        if "feature_noise_std" in options:
            change += f" 训练批次加入标准差为 {options['feature_noise_std']} 的标准化特征高斯噪声。"
        if "decay_after" in options:
            change += f" 第 {options['decay_after']} 个 epoch 后将学习率降至 {options['end_lr']}。"
        if "balance_power" in options:
            change += f" 按训练类别频数的负 {options['balance_power']} 次方抽样，保持每轮样本数。"
        if "log_gain_std" in options:
            change += f" 训练样本施加对数标准差为 {options['log_gain_std']} 的随机增益。"
        declaration = dict(hypothesis=hypothesis, change_summary=change, seed=report["seed"])
        submitted = rnd.submit_candidate(candidate, checkpoint_paths=["checkpoint.npz"], code_paths=[],
                                         predict_argv=["python3", "/app/harness.py", "predict"],
                                         configuration=config, **declaration)
        before = macro_f1(rnd.frame.get("current_validation"))
        parent_source = "平台"
        if before is None:
            before = report["validation_before"]["macro_f1"]
            parent_source = "当前公开验证集复测"
        after = macro_f1(submitted.get("summary"))
        beats = after is not None and after > before
        # 连续否决只在同一实验条件内累积，且只用来决定"下一轮换方案"，
        # 不再用来放行候选（0.4.12 的熔断会连训练期护栏一起解除）。
        streak = _guard_streak(history, rnd.stage_id, rnd.parent.artifact_id, data_hashes)
        guard = class_guard(evidence["validation"], config["candidate_validation"])
        if not CLASS_GUARD_ON:
            guard = {"passed": True, "active": False, "checked": 0, "violations": [],
                     "reason": "护栏已由 A_CLASS_GUARD=0 关闭"}
        decision = decide_adoption(beats, train_eligible, guard["passed"])
        adopt = decision["adopt"]
        selection = decision["selection"]
        selected = submitted["artifact_id"] if adopt else rnd.parent.artifact_id
        measured = "缺少有效测量" if after is None else f"{after:.6f}"
        reason = f"{parent_source}父模型 Macro-F1={before:.6f}，平台候选={measured}，{selection}。"
        if guard_degraded:
            reason += (" 训练期护栏在父模型缺少逐类召回参考时自动降级（没有可比的类），"
                       "本轮按验证 Macro-F1 最高的 epoch 评估。")
        if decision["blocked_by"] == "epoch":
            if epoch_guard_evaluated:
                reason += (f" 训练期护栏：评估了 {gs.get('evaluated')} 个 epoch，全部越界"
                           f"（rel={gs.get('rel')}，abs={gs.get('abs_drop')}）。")
                best = gs.get("best_rejected") or {}
                score = best.get("macro_f1")
                if isinstance(score, (int, float)) and best.get("violations"):
                    violation = best["violations"][0]
                    reason += (f" 最高分在第 {best.get('epoch_offset')} 个 epoch（{score:.6f}），"
                               f"{violation['label']} 召回从 {violation['parent']:.3f} "
                               f"降至 {violation['candidate']:.3f}。")
            else:
                reason += " 训练期护栏报告里没有可用的 epoch 结论，本轮保守保留父模型。"
        elif decision["blocked_by"] == "candidate":
            reason += f" 护栏：{guard['reason']}（floor={CLASS_GUARD_FLOOR}，rel={CLASS_GUARD_REL}，abs={CLASS_GUARD_ABS}）。"
            if streak:
                reason += f" 同一阶段、同一父模型、同一批数据上已连续否决 {streak} 轮。"
        elif guard["active"] and guard["violations"]:
            reason += f" 护栏：{guard['reason']}（floor={CLASS_GUARD_FLOOR}，rel={CLASS_GUARD_REL}，abs={CLASS_GUARD_ABS}）。"
        config.update(selection=selection, parent_score=before, parent_score_source=parent_source,
                      measured_candidate_score=after,
                      class_guard=guard, class_guard_enabled=bool(CLASS_GUARD_ON),
                      class_guard_floor=CLASS_GUARD_FLOOR, class_guard_rel=CLASS_GUARD_REL,
                      class_guard_abs=CLASS_GUARD_ABS,
                      # 连续否决只用于换方案；这里同时记下它统计的作用域，
                      # 让"为什么这一轮没被熔断"在回执里自证。
                      class_guard_streak=streak,
                      class_guard_scope={"stage": rnd.stage_id,
                                         "parent_id": rnd.parent.artifact_id,
                                         "data_hashes": data_hashes},
                      class_guard_fuse="disabled",
                      class_guard_switch_hint=bool(streak >= CLASS_GUARD_PATIENCE),
                      # 训练期护栏是否在"父模型缺召回参考"时降级：降级不代表通过，
                      # 但也不能当成否决，否则会永久 hold 且无法自愈。
                      class_guard_degraded=bool(guard_degraded),
                      class_guard_epoch_note=guard_note,
                      blocked_by=decision["blocked_by"],
                      train_eligible=bool(train_eligible),
                      epoch_scores=[{"offset": item.get("epoch_offset"),
                                     "macro_f1": item.get("macro_f1"),
                                     "guard": item.get("guard_passed")}
                                    for item in report.get("epoch_trace", [])],
                      macro_beat_parent=bool(beats))
        # 实验记录：config 完整落盘 + 逐 epoch 曲线。
        # 0.4.11 起 train_run 会把每个 epoch 的 macro_f1 / 护栏判定写进 epoch_trace，
        # 所以这里可以按 epoch 打点，不再是"只有首尾两个端点"。
        config["swanlab_enabled"] = _sw_init(f"A-round-{rnd.round_index}", config)
        if config["swanlab_enabled"]:
            trace = report.get("epoch_trace", [])
            for item in trace:
                payload = {"train/loss": item.get("loss"),
                           "train/learning_rate": item.get("learning_rate"),
                           "validation/macro_f1": item.get("macro_f1"),
                           "validation/accuracy": item.get("accuracy")}
                if item.get("guard_passed") is not None:
                    payload["guard/passed"] = 1.0 if item["guard_passed"] else 0.0
                    payload["guard/violations"] = float(item.get("violations") or 0)
                _sw_log({key: value for key, value in payload.items() if value is not None},
                        step=item.get("epoch_offset"))
            _sw_log({"parent/macro_f1": before,
                     "candidate/macro_f1": after if after is not None else float("nan"),
                     "adopted": 1.0 if adopt else 0.0,
                     "guard/passed": 1.0 if guard["passed"] else 0.0,
                     "guard/violations": float(len(guard["violations"])),
                     "selection/train_eligible": 1.0 if train_eligible else 0.0,
                     # 连续否决按"阶段+父模型+数据指纹"隔离；熔断已取消，
                     # 这里只记录它有没有触发换方案，便于事后核对轮次归因。
                     "guard/streak": float(streak),
                     "guard/switch_hint": 1.0 if streak >= CLASS_GUARD_PATIENCE else 0.0,
                     "selection/blocked_epoch": 1.0 if decision["blocked_by"] == "epoch" else 0.0,
                     # 方案选择：回退率是"prompt 有没有真的起作用"的唯一指标
                     "plan/used_fallback": 1.0 if fallback else 0.0,
                     "plan/attempt": float(plan_info["attempt"]),
                     "plan/escalated": 1.0 if plan_info["escalated"] else 0.0},
                    step=len(trace) + 1)
        _sw_finish()
        rnd.finish(selected_artifact_id=selected, configuration=config, reason=reason, **declaration)


@lru_cache(maxsize=1)
def load_selected(path):
    model = Model.load(path)
    if model.meta.get("profile") != "A":
        raise ValueError("Expected an A prediction checkpoint")
    return model


def predict(sample, model_dir):
    if sample.task != "classification" or sample.dataset_key not in (None, "A"):
        raise ValueError("Expected an A classification sample")
    path = os.environ.get("CONTEST_ARTIFACT_PATH") or Path(model_dir) / "checkpoint.npz"
    scores = baseline_predict(load_selected(path), sample.inputs)["outputs"]
    # Match NumPy argmax on exact ties while satisfying the SDK's unique-top contract.
    top = max(item["score"] for item in scores)
    winners = [item for item in scores if item["score"] == top]
    for item in winners[1:]:
        item["score"] = math.nextafter(top, 0.0)
    return scores
