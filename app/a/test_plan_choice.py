"""方案选择回归测试（0.4.12）。

第 7 次试运行的真实回执里，A 的 10 轮全部 `plan=standard` + `used_fallback=true`。
根因有两条，这个测试分别固定住修复后的性质：

1. **截断**：`report.costs` 反推 A 每轮 completion 都顶在 `min(384, max_output_tokens)`
   上（B 也是每轮恰好 96）。严格 `json.loads(receipt.text)` 必然在截断处失败，
   于是永远走 fallback。修法是把回答契约改成"第一行只写方案名"，并让解析依次降级：
   完整 JSON → 截断 JSON 的 plan 字段 → 首行 → 全文唯一方案名。
2. **回退是字典顺序**：`next(iter(available))` 恒取 standard，16 个方案形同虚设。
   修法是显式 PLAN_ORDER + 成本闸 + 同阶段同父不重跑。

另外固定住一条容易被改回去的性质：`ModelReceipt.text` 在 content 不是 str 时返回 ""，
此时必须能从 `response` 里把分片拼出来——否则"模型明明回了话"会被记成"空文本"。

运行：cd app/a && python test_plan_choice.py
"""
import contest_submission as cs  # noqa: F401  (确保包内导入路径可用)

FAILS = []
CHECKS = [0]


def check(name, condition, detail=None):
    CHECKS[0] += 1
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name}   {detail}")
        FAILS.append(name)


# --------------------------------------------------------------------- 替身
class FakeParent:
    artifact_id = "art-parent-1"


class FakeReceipt:
    """模拟 SDK 的 ModelReceipt：text 只在 content 是 str 时非空。"""

    def __init__(self, content=None, call_id="call-1"):
        self.call_id = call_id
        self.response = {"choices": [{"message": {"role": "assistant", "content": content}}]}
        self._content = content

    @property
    def text(self):
        content = self._content
        return content if isinstance(content, str) else ""


class FakeRound:
    def __init__(self, content=None, stage="A-stage-01", index=1, parent_id="art-parent-1",
                 max_output_tokens=8192):
        self.round_index = index
        self.stage_id = stage
        self.max_output_tokens = max_output_tokens
        self.parent = FakeParent()
        self.parent.artifact_id = parent_id
        self._content = content
        self.prompts = []
        self.options = []

    def model(self, messages, **options):
        self.prompts.append(messages[0]["content"])
        self.options.append(options)
        return FakeReceipt(self._content)


def history_entry(rid, stage, parent_id, plan, data_hashes, selection, violations=None):
    config = {"plan": plan, "stage": stage, "parent_id": parent_id, "data_hashes": data_hashes,
              "select_best_epoch": True, **cs.PLANS[plan]}
    config["selection"] = selection
    if violations is not None:
        config["class_guard"] = {"violations": violations}
    return {"id": rid, "configuration": config, "reason": "替身"}


# ------------------------------------------------------------------ 一、解析
def test_parse():
    print("\n一、回答解析：四种形态都要认，认不准就不猜")
    available = dict(cs.PLANS)
    cases = [
        ("完整 JSON", '{"plan": "gentle", "hypothesis": "低 lr 更稳"}', "json", "gentle"),
        ("代码块 JSON", '```json\n{"plan": "step_decay", "hypothesis": "后段降 lr"}\n```', "json", "step_decay"),
        ("前后夹散文", '我选择如下。\n{"plan": "short", "hypothesis": "只跑 2 epoch"}\n以上。', "json", "short"),
        ("截断 JSON", '{"plan": "balanced", "hypothesis": "按类别频数反比抽样，避免救一类',
         "plan_field", "balanced"),
        ("首行方案名", "gentle\n理由是父模型已经较高，降 lr 更稳妥。", "first_line", "gentle"),
        ("只有方案名", "standard", "first_line", "standard"),
        ("大写与空格", "  Standard  \n建立对照。", "first_line", "standard"),
        ("全文唯一方案名", "我考虑过几个方向\n这里应该用 step_decay，因为父模型已经收敛。", "declared", "step_decay"),
        ("空文本", "", "empty", None),
        ("纯噪声", "抱歉，我无法完成这个请求。", "unparsed", None),
        ("提到多个方案不猜", "standard 更稳，但 balanced 也能救类。", "unparsed", None),
        ("JSON 里是不存在的方案", '{"plan": "foobar", "hypothesis": "x"}', "unparsed", None),
    ]
    for label, text, status, plan in cases:
        got = cs.parse_plan_answer(text, available)
        check(f"{label}: status={status}", got["status"] == status, got["status"])
        check(f"{label}: plan={plan}", got["plan"] == plan, got["plan"])

    got = cs.parse_plan_answer('{"plan": "balanced_gain", "hypothesis": "x"}', available)
    check("balanced_gain 不会被截成 balanced", got["plan"] == "balanced_gain", got["plan"])
    got = cs.parse_plan_answer("plan=small_batch_gentle", available)
    check("plan=xxx 形式也能认", got["plan"] == "small_batch_gentle", got)

    # removed plan 不能因为同名子串通过
    subset = {k: v for k, v in available.items() if k != "long"}
    got = cs.parse_plan_answer("long\n做 20 个 epoch。", subset)
    check("available 之外的方案不会被接受", got["plan"] is None, got)

    print("\n二、取正文：content 不是字符串时也要拼得出来")
    receipt = FakeReceipt([{"type": "text", "text": '{"plan":"gentle"}'}])
    check("分片列表被拼成 JSON", cs._answer_text(receipt) == '{"plan":"gentle"}', cs._answer_text(receipt))
    check("text 属性对非 str 返回空", receipt.text == "", receipt.text)
    check("content=None 时返回空串", cs._answer_text(FakeReceipt(None)) == "")
    check("正常 str 走 text 属性", cs._answer_text(FakeReceipt("hello")) == "hello")


# -------------------------------------------------------------- 三、偏好顺序
def test_order():
    print("\n三、偏好顺序与成本闸")
    order = cs.order_plans(dict(cs.PLANS))
    check("默认首选 standard", order[0] == "standard", order[:3])
    check("顺序覆盖全部方案", set(order) == set(cs.PLANS))
    order = cs.order_plans({k: v for k, v in cs.PLANS.items() if k != "standard"})
    check("standard 被排除后首选 step_decay", order[0] == "step_decay", order[:3])
    order = cs.order_plans(dict(cs.PLANS), prefer=("balanced", "balanced_gain"))
    check("prefer 生效", order[:2] == ["balanced", "balanced_gain"], order[:3])
    order = cs.order_plans(dict(cs.PLANS), prefer=("nope", "short"))
    check("prefer 里的无效项被忽略", order[0] == "short", order[:3])

    allowed, excluded = cs._offer_plans()
    check("成本闸挡住 long（20 epoch）", "long" in excluded and "long" not in allowed, excluded)
    check("balanced_gain（10 epoch）仍在候选", "balanced_gain" in allowed)
    cs.A_PLAN_ALLOW_EXPENSIVE = True
    try:
        allowed2, excluded2 = cs._offer_plans()
        check("A_PLAN_ALLOW_EXPENSIVE=1 时 long 可入选", "long" in allowed2 and not excluded2)
    finally:
        cs.A_PLAN_ALLOW_EXPENSIVE = False


# ------------------------------------------------------------ 四、同阶段重跑
def test_attempts():
    print("\n四、同阶段同父同数据的已完成轮次")
    rnd = FakeRound(stage="A-stage-02", parent_id="art-parent-1")
    data = {"train": "h1", "validation": "h2"}
    history = [
        history_entry("r1", "A-stage-01", "art-parent-1", "standard", data, "采用候选"),
        history_entry("r2", "A-stage-02", "art-parent-1", "standard", data, "保留父模型（逐类护栏否决）"),
        history_entry("r3", "A-stage-02", "art-parent-9", "gentle", data, "采用候选"),
        history_entry("r4", "A-stage-02", "art-parent-1", "gentle",
                      {**data, "validation": "old"}, "保留父模型"),
        history_entry("r5", "A-stage-02", "art-parent-1", "gentle", data, ""),
    ]
    found = cs.stage_attempts(history, rnd, data)
    check("只取同条件且有决定的那一轮", len(found) == 1 and found[0]["id"] == "r2", found)
    check("阶段不同不计入", all(item["id"] != "r1" for item in found))
    check("父不同不计入", all(item["id"] != "r3" for item in found))
    check("数据不同不计入", all(item["id"] != "r4" for item in found))
    check("缺采纳决定不计入", all(item["id"] != "r5" for item in found))
    check("无关历史返回空", cs.stage_attempts([], rnd, data) == [])


# ------------------------------------------------------------ 五、整轮决策
def test_choose():
    print("\n五、choose_plan 整轮决策")
    data = {"train": "h1", "validation": "h2"}

    # 1) 首轮 + 垃圾回答：必须回 standard，且把原因记下来
    rnd = FakeRound("抱歉，我无法完成这个请求。")
    plan, why, call_id, fallback, info = cs.choose_plan(rnd, [], {}, data)
    check("垃圾回答回退到 standard", plan == "standard" and fallback is True, (plan, fallback))
    check("回退原因带 parse status", "unparsed" in why, why)
    check("info 记录了原文", info["raw_head"].startswith("抱歉"), info["raw_head"])
    check("首轮不提供 long", "long" not in info["offered"], info["offered"])
    check("首轮 attempt=1", info["attempt"] == 1, info["attempt"])
    check("首轮未升级", info["escalated"] is False)

    # 2) 按新契约回答：首行方案名被采纳
    rnd = FakeRound("gentle\n父模型 0.91，降 lr 减少回退。")
    plan, why, _, fallback, info = cs.choose_plan(rnd, [], {}, data)
    check("首行方案名被采纳", plan == "gentle" and fallback is False, (plan, fallback))
    check("理由来自第二行", why.startswith("父模型"), why)
    check("info.status=first_line", info["status"] == "first_line", info["status"])

    # 3) 模型点了被成本闸挡掉的 long：不能生效
    rnd = FakeRound("long\n跑满 20 个 epoch。")
    plan, _, _, fallback, info = cs.choose_plan(rnd, [], {}, data)
    check("点 long 不生效（成本闸）", plan == "standard" and fallback is True, (plan, fallback))
    check("long 出现在 excluded 里", "long" in info["excluded"], info["excluded"])

    # 4) 提示词契约：不能再要求"只输出 JSON"
    check("prompt 要求首行方案名", "第一行只写方案名" in rnd.prompts[0])
    check("prompt 不再要求只输出 JSON", "只输出 JSON 对象" not in rnd.prompts[0])

    # 5) 同阶段同父同数据 + 上一轮因为崩类被否：升级到 balanced
    violation = [{"label": "Acetaldehyde", "parent": 0.756, "candidate": 0.284, "drop": -0.472}]
    history = [history_entry("r8", "A-stage-06", "art-parent-1", "standard", data,
                             "保留父模型（逐类护栏否决）", violations=violation)]
    rnd = FakeRound("抱歉，我无法完成这个请求。", stage="A-stage-06")
    plan, why, _, fallback, info = cs.choose_plan(rnd, history, {}, data)
    check("崩类后升级到 balanced", plan == "balanced", plan)
    check("escalated=True", info["escalated"] is True)
    check("attempt=2", info["attempt"] == 2, info["attempt"])
    check("standard 被判为已试过", "standard" in info["declined"], info["declined"])
    check("prompt 里点名同一条件的方案", "最近一轮 r8" in rnd.prompts[0] and "standard" in rnd.prompts[0])

    # 6) 同阶段同父但没有崩类：换到下一个方案，不是 balanced
    history = [history_entry("r2", "A-stage-06", "art-parent-1", "standard", data, "保留父模型")]
    rnd = FakeRound("抱歉，我无法完成这个请求。", stage="A-stage-06")
    plan, _, _, _, info = cs.choose_plan(rnd, history, {}, data)
    check("无崩类时换 step_decay", plan == "step_decay", plan)
    check("无崩类时不升级为 balanced", plan != "balanced")

    # 7) 数据变了（新标注）→ 同一方案是新实验，不算重复
    history = [history_entry("r2", "A-stage-06", "art-parent-1", "standard",
                             {"train": "old", "validation": "old"},
                             "保留父模型（逐类护栏否决）", violations=violation)]
    rnd = FakeRound("standard\n数据变了，重跑对照。", stage="A-stage-06")
    plan, _, _, fallback, info = cs.choose_plan(rnd, history, {}, data)
    check("数据变了时 standard 仍可用", plan == "standard" and fallback is False, (plan, fallback))
    check("数据变了不触发升级", info["escalated"] is False, info["escalated"])
    check("数据变了从第 1 次尝试计数", info["attempt"] == 1 and info["previous_plan"] is None, info)
    check("不同数据的拒绝不生成换方案指令", "本轮必须换方案" not in rnd.prompts[0])

    # 8) 阶段不同、但同一父模型上 standard 已跑过：不会再重跑（父模型没变就还是同一批实验）
    history = [history_entry("r7", "A-stage-05", "art-parent-1", "standard", data,
                             "保留父模型（逐类护栏否决）", violations=violation)]
    rnd = FakeRound("抱歉，我无法完成这个请求。", stage="A-stage-06")
    plan, _, _, _, info = cs.choose_plan(rnd, history, {}, data)
    check("跨阶段不触发升级", info["escalated"] is False, info["escalated"])
    check("跨阶段时 prompt 不点名上一轮", "上一轮" not in rnd.prompts[0])
    check("standard 已在同父上跑过 → 换下一个", plan == "step_decay", plan)

    # 9) max_tokens 仍受平台上限约束
    rnd = FakeRound("standard\nx", max_output_tokens=48)
    cs.choose_plan(rnd, [], {}, data)
    check("max_tokens 不超过平台上限", rnd.options[0]["max_tokens"] == 48, rnd.options[0])
    rnd = FakeRound("standard\nx", max_output_tokens=8192)
    cs.choose_plan(rnd, [], {}, data)
    check("大预算下仍限 384", rnd.options[0]["max_tokens"] == 384, rnd.options[0])

    # 10) 一键关闭模型选择：非 standard 的方案不生效
    cs.A_PLAN_MODEL_CHOICE = False
    try:
        rnd = FakeRound("gentle\n降 lr。")
        plan, _, _, fallback, info = cs.choose_plan(rnd, [], {}, data)
        check("A_PLAN_MODEL_CHOICE=0 时不采纳模型选择", plan == "standard" and fallback is True,
              (plan, fallback))
        check("关闭时记录 model_choice_disabled", info["status"] == "model_choice_disabled", info["status"])
    finally:
        cs.A_PLAN_MODEL_CHOICE = True


def main():
    test_parse()
    test_order()
    test_attempts()
    test_choose()
    print("\n" + "=" * 60)
    if FAILS:
        print(f"失败 {len(FAILS)} 条 / 共 {CHECKS[0]} 条：")
        for name in FAILS:
            print("  -", name)
        raise SystemExit(1)
    print(f"全部通过：{CHECKS[0]} 条检查")


if __name__ == "__main__":
    main()
