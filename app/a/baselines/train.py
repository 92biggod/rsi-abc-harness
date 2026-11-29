"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from . import ethanol_ethylene
    from . import guard as class_guard_module
    from .model import Model, checkpoint_digest, _THREADS
    from .response_shape import fit_reference
    from .data import read_dataset, sha256
except ImportError:
    import ethanol_ethylene
    import guard as class_guard_module
    from model import Model, checkpoint_digest, _THREADS
    from response_shape import fit_reference
    from data import read_dataset, sha256
import numpy as np

ROOT = Path(__file__).resolve().parent


def metrics(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def recall_vector(model, data):
    """Per-class recall, identical to `contest_submission.diagnostics`.

    The epoch filter has to measure exactly what the adoption guard measures,
    otherwise the two can disagree on the same checkpoint. `diagnostics` divides
    the diagonal of the confusion matrix by the true-class count and reports
    None for an absent class; this does the same and simply omits that class,
    which is what `guard.recall_of` does with a None.
    """
    if model.meta["task"] != "classification":
        return {}
    predictions = model.predict(data["x"]).argmax(axis=1)
    expected = data["y"]
    out = {}
    for index, label in enumerate(model.meta["classes"]):
        support = int(np.sum(expected == index))
        if support == 0:
            continue
        out[str(label)] = float(np.sum((expected == index) & (predictions == index)) / support)
    return out


def select_epoch_index(records):
    """在通过护栏的 epoch 里选分数最高的一个。

    返回 `(eligible_index, overall_index)`。`eligible_index` 为 None 表示所有
    epoch 都被护栏拒绝——调用方仍要写出一个检查点（文件必须存在），此时写
    `overall_index` 那个并把它标记成不可采用。

    抽成纯函数不是为了复用，而是为了可测：要验证"最高分 epoch 越界时不会选它"，
    就必须能直接喂一组构造出来的轨迹，而不是等真实训练碰巧产生这种场景
    （用公开数据跑 5 epoch，最高分那个恰好是合格的那次，测试会静默跳过）。
    """
    eligible_index, eligible_score = None, -float("inf")
    overall_index, overall_score = None, -float("inf")
    for index, record in enumerate(records):
        score = record["select_score"]
        if score > overall_score:
            overall_index, overall_score = index, score
        if record.get("guard", {}).get("passed", True) and score > eligible_score:
            eligible_index, eligible_score = index, score
    return eligible_index, overall_index


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None, feature_noise_std=0.0,
              decay_after=None, end_lr=None, balance_power=0.0, log_gain_std=0.0, select_best_epoch=False,
              shape_margin=None, shape_boundary=None, ethanol_ethylene_gate=None, ethanol_ethylene_method=None,
              guard_select=False, guard_floor=None, guard_rel=None, guard_abs=None):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    if config["profile"] == "B":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    # --- epoch-level guard selection (0.4.11) --------------------------------
    # 0.4.9 ran the per-class guard only on the finished candidate, so when the
    # highest-Macro-F1 epoch had collapsed a healthy class the whole round was
    # rejected even though a lower-scoring epoch on disk would have passed. The
    # guard has to participate in the epoch choice, using the parent's recall as
    # the reference. Measured before the first gradient step, because the loop
    # mutates `model` in place.
    if guard_select and config["task"] != "classification":
        raise ValueError("guard_select requires a classification profile")
    guard_select = bool(guard_select and config["task"] == "classification")
    guard_floor = class_guard_module.DEFAULT_FLOOR if guard_floor is None else float(guard_floor)
    guard_rel = class_guard_module.DEFAULT_REL if guard_rel is None else float(guard_rel)
    guard_abs = class_guard_module.DEFAULT_ABS if guard_abs is None else float(guard_abs)
    parent_recall = recall_vector(model, validation) if guard_select else {}
    if guard_select and not parent_recall:
        # No reference recall means the guard cannot judge anything. Fall back to
        # plain epoch selection instead of silently rejecting every epoch.
        guard_select = False
    started = time.monotonic()
    records = []
    initial_lr = model.meta["learning_rate"]
    if (decay_after is None) != (end_lr is None):
        raise ValueError("decay_after and end_lr must be set together")
    if decay_after is not None and not (0 < decay_after < count and 0 < end_lr <= 1):
        raise ValueError("invalid step decay")
    x, y = train["x"], train["y"]
    previous_reference = model.meta.pop("shape_reference", None)
    if shape_margin is None and previous_reference is not None:
        shape_margin = previous_reference["margin"]
    if shape_boundary is None and previous_reference is not None:
        shape_boundary = previous_reference.get("boundary")
    if shape_margin is not None or shape_boundary is not None:
        if config["profile"] != "A":
            raise ValueError("shape review requires the A gas profile")
        if shape_margin is None:
            shape_margin = 0.0
        reference = fit_reference(x, y, classes, shape_margin, boundary=shape_boundary)
        if reference is not None:
            model.meta["shape_reference"] = reference
    previous_pair = model.meta.pop("ethanol_ethylene_reference", None)
    if ethanol_ethylene_gate is None and previous_pair is not None:
        ethanol_ethylene_gate = previous_pair["gate"]
    if ethanol_ethylene_gate is not None:
        if config["profile"] != "A":
            raise ValueError("ethanol/ethylene review requires the A gas profile")
        if ethanol_ethylene_method is None:
            ethanol_ethylene_method = "logistic" if previous_pair and "logistic" in previous_pair else "centroid"
        reference = ethanol_ethylene.fit_reference(x, y, classes, ethanol_ethylene_gate,
                                                   method=ethanol_ethylene_method)
        if reference is not None:
            model.meta["ethanol_ethylene_reference"] = reference
    probabilities = None
    if balance_power:
        if not 0 < balance_power <= 1 or config["task"] != "classification":
            raise ValueError("balanced sampling requires classification and power in (0, 1]")
        probabilities = np.bincount(y)[y].astype(float) ** -balance_power
        probabilities /= probabilities.sum()
    if not 0 <= log_gain_std <= 1:
        raise ValueError("log_gain_std must be in [0, 1]")
    snapshots = []
    for epoch_offset in range(count):
        rng = np.random.default_rng([model.meta["seed"], model.meta["epochs"], 17])
        epoch_x, epoch_y = x, y
        if probabilities is not None:
            indices = rng.choice(len(y), size=len(y), replace=True, p=probabilities)
            epoch_x, epoch_y = x[indices], y[indices]
        if log_gain_std:
            # Same gain across all channels of a training observation.
            epoch_x = epoch_x * np.exp(rng.normal(0, log_gain_std, size=(len(y), 1)))
        if epoch_offset == decay_after:
            model.meta["learning_rate"] = end_lr
        loss = model.fit(epoch_x, epoch_y, 1, feature_noise_std=feature_noise_std)[0]
        record = {"epoch": model.meta["epochs"], "epoch_offset": epoch_offset + 1,
                  "step": model.meta["steps"], "loss": loss,
                  "learning_rate": model.meta["learning_rate"],
                  "validation": metrics(model, validation)}
        if guard_select:
            current_recall = recall_vector(model, validation)
            verdict = class_guard_module.evaluate(parent_recall, current_recall,
                                                  floor=guard_floor, rel=guard_rel,
                                                  abs_drop=guard_abs)
            record["recall"] = current_recall
            record["guard"] = {"passed": bool(verdict["passed"]),
                               "checked": verdict["checked"],
                               "violations": verdict["violations"],
                               "reason": verdict["reason"]}
        if select_best_epoch:
            # The ranking key is fixed here so `select_epoch_index` stays a pure
            # function of the records and can be tested against synthetic traces.
            values = record["validation"]
            record["select_score"] = (values["macro_f1"] if model.meta["task"] == "classification"
                                      else -values["rmse"])
        records.append(record)
        if select_best_epoch:
            # Snapshot every epoch: the guard can make an *earlier* epoch the right
            # one, so "keep only the running best" would lose it. Epoch counts are
            # single digits in every plan, so the copies are cheap.
            snapshots.append(copy.deepcopy(model))
    selected_index = overall_index = len(records) - 1
    if select_best_epoch:
        chosen, overall_index = select_epoch_index(records)
        # chosen is None only when every epoch failed the guard; the file still has
        # to exist, so the highest-scoring epoch is written and marked unusable.
        selected_index = overall_index if chosen is None else chosen
        model = snapshots[selected_index]
    selected_record = records[selected_index]
    guard_selection = {"enabled": bool(guard_select and select_best_epoch)}
    if guard_select and select_best_epoch:
        eligible_epochs = [r["epoch_offset"] for r in records if r.get("guard", {}).get("passed")]
        eligible = bool(eligible_epochs)
        guard_selection.update(
            eligible=eligible,
            evaluated=len(records),
            eligible_epochs=eligible_epochs,
            rejected_epochs=[r["epoch_offset"] for r in records
                             if r.get("guard") and not r["guard"]["passed"]],
            selected_epoch_offset=selected_record.get("epoch_offset") if eligible else None,
            reference_recall=parent_recall,
            floor=guard_floor, rel=guard_rel, abs_drop=guard_abs,
            reason=None if eligible else "no_eligible_epoch")
        top = records[overall_index]
        if not top.get("guard", {}).get("passed", True):
            guard_selection["best_rejected"] = {
                "epoch_offset": top.get("epoch_offset"),
                "macro_f1": top["validation"].get("macro_f1"),
                "violations": top["guard"]["violations"]}
        if not eligible:
            # Nothing passed, so the file on disk is the highest-scoring epoch
            # rather than a chosen one -- the caller must not adopt it.
            guard_selection["checkpoint_is_highest_scoring"] = True
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": selected_record["validation"],
                  "shape_margin_requested": shape_margin, "shape_boundary_requested": shape_boundary,
                  "shape_review_active": "shape_reference" in model.meta,
                  "ethanol_ethylene_gate_requested": ethanol_ethylene_gate,
                  "ethanol_ethylene_method_requested": ethanol_ethylene_method,
                  "ethanol_ethylene_review_active": "ethanol_ethylene_reference" in model.meta,
                  "last_evaluated_epoch": records[-1]["epoch"], "select_best_epoch": select_best_epoch,
                  "guard_selection": guard_selection,
                  # Per-epoch trace: this is what the SwanLab run plots and what the
                  # formal report needs to show which epoch was eligible and why.
                  "epoch_trace": [{"epoch_offset": r.get("epoch_offset"),
                                   "epoch": r["epoch"], "step": r["step"], "loss": r["loss"],
                                   "learning_rate": r["learning_rate"],
                                   "macro_f1": r["validation"].get("macro_f1"),
                                   "accuracy": r["validation"].get("accuracy"),
                                   "recall": r.get("recall"),
                                   "guard_passed": r.get("guard", {}).get("passed"),
                                   "violations": len(r.get("guard", {}).get("violations", []))}
                                  for r in records],
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0], "normalization": "initial_training_mean_std",
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "initial_learning_rate": initial_lr, "decay_after": decay_after, "end_lr": end_lr,
                      "balance_power": balance_power, "log_gain_std": log_gain_std, "requested_epochs": count, "feature_noise_std": feature_noise_std, "classes": model.meta["classes"]},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in
                                    ("model.py", "data.py", "train.py", "predict.py", "response_shape.py", "ethanol_ethylene.py", "guard.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
