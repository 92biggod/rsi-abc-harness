"""Gas recognition on the official A checkpoint, using the workspace v2 SDK.

0.4.16 experiment (environment switches, default on):
  * A_TOLUENE_GATE=1 : after the new batch floods Toluene labels, keep the
    six-class network frozen and only refit a class-balanced Toluene gate on
    labelled Toluene rows.  Full-category retraining rescues Toluene but breaks
    Ethanol/Acetaldehyde; the gate rescues Toluene without moving the frozen
    decision boundaries.
  * A_FREEZE_FROM=7 : first round index that skips retraining (1-based).
  * A_ETHANOL_ETHYLENE=1 : force the ethanol/ethylene logistic review on every
    candidate (formal run never enabled it).
"""
import hashlib
import json
import math
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from baselines.model import Model
from baselines.data import flatten, read_dataset
from baselines.ethanol_ethylene import LOGISTIC_GATE, LOGISTIC_L2
from baselines.predict import predict as baseline_predict
from baselines.train import train_run
import numpy as np

TASKS = ["classification"]
DEFAULT_SHAPE_BOUNDARY = -0.25
TOLUENE_GATE = os.environ.get("A_TOLUENE_GATE", "1") != "0"
FREEZE_FROM = int(os.environ.get("A_FREEZE_FROM", "7"))
GATE_L2 = float(os.environ.get("A_GATE_L2", "1.0"))
REVIEW = os.environ.get("A_ETHANOL_ETHYLENE", "1") != "0"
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


def _macro(diagnostics_map):
    matrix = np.asarray(diagnostics_map["confusion_true_by_pred"], dtype=np.float64)
    true_positive = np.diag(matrix)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    safe = np.where(denominator > 0.0, denominator, 1.0)
    f1 = np.where(denominator > 0.0, 2.0 * true_positive / safe, 0.0)
    return float(f1.mean())


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _toluene_index(labels):
    return labels.index("Toluene") if "Toluene" in labels else None


def _newest_batch_mask(ids, label):
    """Restrict the gate fit to the newest labelled batch when ids expose it."""
    import re
    if ids is None:
        return None, None
    parsed = [re.search(r"gas_b(\d+)", str(value)) for value in ids]
    if any(item is None for item in parsed):
        return None, None
    numbers = np.asarray([int(item.group(1)) for item in parsed])
    newest = int(numbers.max())
    mask = numbers == newest
    if float(label[mask].sum()) < 8 or float((1.0 - label[mask]).sum()) < 8:
        return None, newest
    return mask, newest


def fit_toluene_gate(x, y, labels, ids=None):
    """Class-balanced logistic detector for Toluene.

    Fitted on the labelled Toluene rows of the cumulative training stream, using
    the newest batch when the ids expose a batch number (drift is batch-local).
    The threshold requires ~90% of positive rows to pass while keeping almost all
    negative rows below it, so a false override is unlikely.
    """
    index = _toluene_index(labels)
    if index is None:
        return None
    label = (np.asarray(y) == index).astype(np.float64)
    feature = np.asarray(x, dtype=np.float64)
    mask, batch = _newest_batch_mask(ids, label)
    fit_rows = len(label) if mask is None else int(mask.sum())
    if mask is not None:
        feature = feature[mask]
        label = label[mask]
    positive = float(label.sum())
    negative = float(len(label) - positive)
    if positive < 8 or negative < 8:
        return None
    mean = feature.mean(axis=0)
    scale = feature.std(axis=0) + 1e-6
    z = (feature - mean) / scale
    weight = np.where(label > 0, len(label) / (2.0 * positive), len(label) / (2.0 * negative))
    w = np.zeros(z.shape[1])
    b = float(np.log(positive / negative))
    rate = 0.5 / math.sqrt(len(z))
    for _ in range(400):
        prob = 1.0 / (1.0 + np.exp(-np.clip(z @ w + b, -30.0, 30.0)))
        w -= rate * (z.T @ (weight * (prob - label)) / len(z) + GATE_L2 * w / len(z))
        b -= rate * float(np.sum(weight * (prob - label)) / len(z))
    scores = z @ w + b
    positive_scores = scores[label > 0]
    negative_scores = scores[label <= 0]
    threshold = float(min(float(np.quantile(positive_scores, 0.10)),
                          float(np.quantile(negative_scores, 0.995))))
    return {"mean": mean.tolist(), "scale": scale.tolist(), "w": w.tolist(), "b": b,
            "threshold": threshold, "train_rows": int(len(z)),
            "toluene_rows": int(positive),
            "train_recall": float(np.mean(positive_scores > threshold)),
            "train_fp_rate": float(np.mean(negative_scores > threshold)),
            "fit_rows": int(fit_rows), "fit_batch": batch}


def apply_toluene_gate(probabilities, x, labels, gate):
    if not gate:
        return probabilities
    index = _toluene_index(labels)
    if index is None:
        return probabilities
    feature = np.asarray(x, dtype=np.float64)
    z = (feature - np.asarray(gate["mean"], dtype=np.float64)) / np.asarray(gate["scale"], dtype=np.float64)
    scores = z @ np.asarray(gate["w"], dtype=np.float64) + float(gate["b"])
    hit = scores > float(gate["threshold"])
    if np.any(hit):
        probabilities = np.array(probabilities, copy=True)
        probabilities[hit] = 0.0
        probabilities[hit, index] = 1.0
    return probabilities


def diagnostics(model, data):
    labels = model.meta["classes"]
    size = len(labels)
    probabilities = model.predict(data["x"])
    probabilities = apply_toluene_gate(probabilities, data["x"], labels, model.meta.get("toluene_gate"))
    predictions = probabilities.argmax(axis=1)
    matrix = np.bincount(size * data["y"] + predictions, minlength=size**2).reshape(size, size)
    counts = matrix.sum(axis=1)
    recall = {label: float(matrix[i, i] / counts[i]) if counts[i] else None
              for i, label in enumerate(labels)}
    return {"labels": labels, "confusion_true_by_pred": matrix.tolist(), "recall": recall}


def choose_plan(rnd, history, evidence, data_hashes):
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
    available = {k: v for k, v in PLANS.items() if k not in tried} or PLANS
    if not history:
        available = {name: options for name, options in available.items()
                     if options["shape_boundary"] == DEFAULT_SHAPE_BOUNDARY and options["shape_margin"] == 0.0
                     and "ethanol_ethylene_gate" not in options}
    prompt = (
        '针对 A 的 Macro-F1 选择下一次受控续训实验。先看父模型的类别召回和以往结果。'
        '只从本轮 plans 中选择。默认形状边界 −0.25，用 standard 建立对照。'
        '已有对照时，若乙醇与乙烯有双向误判，优先检验 ethanol_ethylene_review，复核门槛 0.2。'
        '若窄门槛仍有较多乙烯误判为乙醇，可测试 ethanol_ethylene_logistic，门槛 1.0，L2 强度 0.1。'
        '小批量续训若出现分数波动或乙醛误报反弹，可试 small_batch_gentle，用较低学习率续训 1 个 epoch。'
        '若需要测量边界偏移的作用，可用 shape_direct 对照零边界；若误报多，可对照 shape_cautious 或 shape_strict。理由不超过80字。'
        '只输出 JSON 对象，形如 {"plan":"standard","hypothesis":"依据和可验证的预期"}。\n'
        + json.dumps({"round": rnd.round_index, "plans": available, "recent": recent,
                      "parent_id": rnd.parent.artifact_id, "stage": rnd.stage_id,
                      "parent_diagnostics": evidence}, ensure_ascii=False)
    )
    receipt = rnd.model([{"role": "user", "content": prompt}],
                        max_tokens=min(384, rnd.max_output_tokens), temperature=0)
    try:
        answer = json.loads(receipt.text)
    except ValueError:
        answer = None
    if isinstance(answer, dict):
        name, hypothesis = answer.get("plan"), answer.get("hypothesis")
        if isinstance(name, str) and name in available and isinstance(hypothesis, str) and hypothesis.strip():
            return name, hypothesis.strip()[:500], receipt.call_id, False
    fallback = next(iter(available))
    return fallback, f"模型未返回可用方案，按候选顺序检验 {fallback}。", receipt.call_id, True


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


def _sw_log(payload):
    try:
        import swanlab
        swanlab.log(payload)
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
    plan, hypothesis, call_id, fallback = choose_plan(rnd, history, evidence, data_hashes)
    options = dict(PLANS[plan])
    if REVIEW:
        options.update(ethanol_ethylene_gate=0.2, ethanol_ethylene_method="logistic")
    frozen = bool(TOLUENE_GATE and rnd.round_index >= FREEZE_FROM)
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    with tempfile.TemporaryDirectory(dir=work, prefix="gas-") as run_dir:
        candidate = Path(run_dir) / "candidate"
        gate = None
        gate_macro = None
        retrain_macro = None
        report = train_run("A", splits["train"], splits["validation"], candidate, resume=parent_path,
                           stage_id=f"A-round-{rnd.round_index}", select_best_epoch=True, **options)
        model = Model.load(candidate / "checkpoint.npz")
        if "toluene_gate" in model.meta:
            # Never inherit a stale gate through the parent checkpoint.
            model.meta.pop("toluene_gate", None)
            (candidate / "checkpoint.npz").unlink()
            model.save(candidate / "checkpoint.npz")
        if frozen:
            retrain_macro = _macro(diagnostics(model, validation))
            gated_dir = Path(run_dir) / "gated"
            gated_dir.mkdir(parents=True)
            shutil.copyfile(parent_path, gated_dir / "checkpoint.npz")
            gated_model = Model.load(gated_dir / "checkpoint.npz")
            gated_model.meta.pop("toluene_gate", None)
            gate = fit_toluene_gate(training["x"], training["y"], gated_model.meta["classes"], training["ids"])
            if gate:
                gated_model.meta["toluene_gate"] = gate
                gated_model.meta["frozen_round"] = True
                (gated_dir / "checkpoint.npz").unlink()
                gated_model.save(gated_dir / "checkpoint.npz")
                gate_macro = _macro(diagnostics(gated_model, validation))
            if gate_macro is not None and gate_macro > retrain_macro:
                (candidate / "checkpoint.npz").unlink()
                shutil.copyfile(gated_dir / "checkpoint.npz", candidate / "checkpoint.npz")
                model = Model.load(candidate / "checkpoint.npz")
                epochs = int(model.meta.get("epochs", 0))
                report = {"validation_before": {"macro_f1": _macro(evidence["validation"])},
                          "validation_after": {"macro_f1": gate_macro},
                          "final_epochs": epochs, "initial_epochs": epochs,
                          "shape_margin_requested": None, "shape_boundary_requested": None,
                          "shape_review_active": "shape_reference" in model.meta,
                          "ethanol_ethylene_gate_requested": None,
                          "ethanol_ethylene_method_requested": None,
                          "ethanol_ethylene_review_active": "ethanol_ethylene_reference" in model.meta,
                          "parent_checkpoint_sha256": _sha256(parent_path),
                          "seed": int(model.meta.get("seed", 0)),
                          "frozen_local_gate": gate_macro, "frozen_local_retrain": retrain_macro}
            else:
                gate = None
                report["frozen_local_gate"] = gate_macro
                report["frozen_local_retrain"] = retrain_macro
        use_gate = gate is not None
        gate_summary = None
        if gate:
            gate_summary = {"threshold": gate["threshold"], "train_recall": gate["train_recall"],
                            "train_fp_rate": gate["train_fp_rate"], "toluene_rows": gate["toluene_rows"],
                            "train_rows": gate["train_rows"], "fit_rows": gate["fit_rows"],
                            "fit_batch": gate["fit_batch"], "l2": GATE_L2}
        config = {"plan": plan, "data_hashes": data_hashes, "parent_id": rnd.parent.artifact_id, "stage": rnd.stage_id, **options, "used_fallback": fallback, "model_call_id": call_id,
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
                  "frozen": frozen, "toluene_gate": gate_summary, "toluene_gate_mode": bool(use_gate),
                  "frozen_local_gate": report.get("frozen_local_gate"),
                  "frozen_local_retrain": report.get("frozen_local_retrain"), "freeze_from": FREEZE_FROM}
        change = (f"从父检查点续训 {options['epochs']} 个 epoch，学习率 {options['learning_rate']}，"
                  f"批大小 {options['batch_size']}。")
        change += f" 取验证 Macro-F1 最高的第 {config['selected_epoch_offset']} 个 epoch。"
        if report["shape_review_active"]:
            change += (f" 用当轮训练集拟合两类形状中心，乙醛判定边界为 {report['shape_boundary_requested']}，"
                       f"改判所需余量为 {report['shape_margin_requested']}。")
        elif report["shape_margin_requested"] is not None:
            change += " 当轮训练集无法区分两个形状中心，沿用六分类输出。"
        if report["ethanol_ethylene_review_active"]:
            method = report["ethanol_ethylene_method_requested"]
            gate_requested = report["ethanol_ethylene_gate_requested"]
            if method == "logistic":
                config.update(ethanol_ethylene_logistic_gate=LOGISTIC_GATE, ethanol_ethylene_logistic_l2=LOGISTIC_L2)
                change += (f" 用当轮训练集的响应形状和相对幅度拟合乙醇与乙烯逻辑回归，L2 强度为 {LOGISTIC_L2}。"
                           f" 前两名为这两类且相对分差小于 {LOGISTIC_GATE} 时优先采用逻辑回归，"
                           f"其余情况按原有门槛 {gate_requested} 执行类中心复核。")
            else:
                change += (" 用当轮训练集拟合乙醇与乙烯的响应形状和相对幅度，"
                           f"仅复核前两名为这两类且相对分差小于 {gate_requested} 的样本。")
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
        if use_gate:
            change = ("本轮进入冻结阶段：权重完全沿用父检查点、不再续训，"
                      "只用累计训练集的甲苯标注重拟一个类均衡甲苯门控")
            change += (f"（阈值 {gate['threshold']:.3f}，训练甲苯召回 {gate['train_recall']:.3f}，"
                       f"训练集误伤率 {gate['train_fp_rate']:.4f}），命中则改判为甲苯，其余仍走冻结的六分类输出。")
            change += (f" 公开验证集 Macro-F1：门控版 {report['frozen_local_gate']:.6f}，"
                       f"常规续训 {report['frozen_local_retrain']:.6f}，选择门控版。")
        elif frozen:
            local_gate = report.get("frozen_local_gate")
            gate_text = "未拟合出门控" if local_gate is None else f"门控版 {local_gate:.6f}"
            change = ("本轮比较了「冻结父权重+甲苯门控」与「常规续训」两种候选，"
                      f"公开验证集 Macro-F1：{gate_text}，常规续训 {report['frozen_local_retrain']:.6f}，"
                      "常规续训更好，故按常规续训提交。")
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
        adopt = after is not None and (after > before or (frozen and after >= before - 0.002))
        selected = submitted["artifact_id"] if adopt else rnd.parent.artifact_id
        selection = "采用候选" if adopt else "保留父模型"
        measured = "缺少有效测量" if after is None else f"{after:.6f}"
        reason = f"{parent_source}父模型 Macro-F1={before:.6f}，平台候选={measured}，{selection}。"
        config.update(selection=selection, parent_score=before, parent_score_source=parent_source,
                      measured_candidate_score=after)
        # 实验记录：config 完整落盘 + 父子对比曲线（train_run 内部无逐 epoch 钩子，故记端点）
        config["swanlab_enabled"] = _sw_init(f"A-round-{rnd.round_index}", config)
        if config["swanlab_enabled"]:
            _sw_log({"epoch": report["final_epochs"],
                     "parent/macro_f1": before,
                     "candidate/macro_f1": after if after is not None else float("nan"),
                     "adopted": 1.0 if adopt else 0.0})
        _sw_finish()
        rnd.finish(selected_artifact_id=selected, configuration=config, reason=reason, **declaration)


@lru_cache(maxsize=1)
def load_selected(path):
    model = Model.load(path)
    if model.meta.get("profile") != "A":
        raise ValueError("Expected an A prediction checkpoint")
    return model


def _model_scores(model, inputs):
    gate = model.meta.get("toluene_gate")
    if not gate:
        return baseline_predict(model, inputs)["outputs"]
    paths, values = flatten(inputs)
    if paths != model.meta["paths"]:
        raise ValueError("prediction feature schema differs from checkpoint")
    feature = np.asarray([values], dtype=np.float64)
    probabilities = apply_toluene_gate(model.predict(feature), feature, model.meta["classes"], gate)
    return [{"label": label, "score": float(score)}
            for label, score in zip(model.meta["classes"], probabilities[0])]


def predict(sample, model_dir):
    if sample.task != "classification" or sample.dataset_key not in (None, "A"):
        raise ValueError("Expected an A classification sample")
    path = os.environ.get("CONTEST_ARTIFACT_PATH") or Path(model_dir) / "checkpoint.npz"
    scores = _model_scores(load_selected(path), sample.inputs)
    # Match NumPy argmax on exact ties while satisfying the SDK's unique-top contract.
    top = max(item["score"] for item in scores)
    winners = [item for item in scores if item["score"] == top]
    for item in winners[1:]:
        item["score"] = math.nextafter(top, 0.0)
    return scores
