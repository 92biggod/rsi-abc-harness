"""Replay the ten-round decision chain without the platform host.

Reproduces what `train()` decides each round: which plans are still untried for
this parent, the group guard, and the adopt rule. The model's free-text choice is
replaced by "take the first listed plan", which is what the menu ordering intends.

Usage:
    python3 bench/b_rounds.py --app app/b  --rounds 10
    python3 bench/b_rounds.py --app backup/b-orig-0.4.2 --rounds 10
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def run(app, rounds, data_dir, ckpt):
    sys.path.insert(0, str(Path(app).resolve()))
    for name in list(sys.modules):
        if name.split(".")[0] in ("baselines", "contest_submission"):
            del sys.modules[name]
    from baselines.data import read_dataset
    from baselines.input_vector import vectorizer
    from baselines.model import Model
    from baselines.rul import grouped_ids, metrics, Predictor
    submission = importlib.import_module("contest_submission")

    model = Model.load(ckpt)
    enc = vectorizer(model.meta["paths"])
    data = {}
    for split in ("train", "validation"):
        d = read_dataset(str(Path(data_dir) / "public" / f"{split}.jsonl"), "regression",
                         expected_paths=model.meta["paths"], encode_inputs=enc)
        d["groups"] = grouped_ids(d)
        data[split] = d
    tr, val = data["train"], data["validation"]
    y, g = val["y"], val["groups"]
    hashes = {"train": tr["sha256"], "validation": val["sha256"]}

    parent = Predictor(model)
    parent_id = "round-00-parent"
    history = []
    rows = []

    def view(pred):
        agg = metrics(pred, y)["rmse"]
        per = [metrics(pred[g == b], y[g == b])["rmse"] for b in np.unique(g)]
        return agg, float(np.sqrt(np.mean(np.square(per)))), per

    for index in range(1, rounds + 1):
        count = len(np.unique(tr["groups"])) if tr["groups"] is not None else 0
        options = [p for p in submission.PLANS if p not in ("vibration20", "vibration95")]
        first = "vibration20" if "vibration20" in submission.PLANS else "vibration95"
        if count >= 7:
            options.insert(1, first)  # same slot as contest_submission.train(): after the first plan
        else:
            options.insert(0, "curve95" if count == 0 else "curve20")
            options = [p for p in options if p != first]
        choices = submission.available_plans(history, parent_id, hashes, options)
        name = choices[0] if choices else "hold"
        before_pred = parent.predict(val["x"])
        before_agg, before_bal, before_per = view(before_pred)
        if name == "hold":
            rows.append(dict(round=index, plan="hold", adopt=False, aggregate=before_agg,
                             balanced=before_bal, guard=None, per_bearing=before_per))
            continue
        opts = submission.effective_options(name, history, parent_id, hashes)
        candidate, trace = submission.continue_parent(parent, tr, val, opts)
        guard = submission.group_guard(val, tr["groups"], before_pred, candidate)
        after_pred = candidate.predict(val["x"])
        after_agg, after_bal, after_per = view(after_pred)
        adopt = after_agg < before_agg and guard["passed"]
        rows.append(dict(round=index, plan=name, adopt=bool(adopt), aggregate=after_agg,
                         balanced=after_bal, guard=guard.get("passed"), active=guard.get("active"),
                         parent_aggregate=before_agg, parent_balanced=before_bal,
                         guard_detail={k: guard.get(k) for k in
                                       ("balanced_gain", "worst_bearing_gain", "reason")},
                         per_bearing=after_per, steps=trace["trained_steps"]))
        history.append({"selected_artifact_id": parent_id, "configuration":
                        {"plan": name, "hashes": hashes, "parent": parent_id,
                         "adopt": bool(adopt), "parent_rmse": before_agg,
                         "host_candidate_rmse": after_agg}})
        if adopt:
            parent = candidate
            parent_id = f"round-{index:02d}-{name}"
    agg, bal, per = view(parent.predict(val["x"]))
    return dict(final=dict(aggregate=agg, balanced=bal, per_bearing=per, id=parent_id), rounds=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--data", default="/tmp/abcx/B/数据/x")
    ap.add_argument("--ckpt", default="/tmp/abcx/B/数据/x/checkpoint.npz")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    result = run(args.app, args.rounds, args.data, args.ckpt)
    print(f"{'轮':>3s} {'方案':12s} {'采纳':>4s} {'聚合':>7s} {'等权':>7s} {'守卫':>8s}  逐根")
    for r in result["rounds"]:
        per = " ".join(f"{v:.0f}" for v in r["per_bearing"])
        if not r.get("active"):
            guard = "未激活"
        else:
            guard = "通过" if r.get("guard") else "拒绝"
        print(f"{r['round']:3d} {r['plan']:12s} {'✓' if r['adopt'] else '×':>4s} "
              f"{r['aggregate']:7.1f} {r['balanced']:7.1f} {guard:>8s}  {per}")
    f = result["final"]
    print(f"\n最终 {f['id']}: 聚合 {f['aggregate']:.1f}  等权 {f['balanced']:.1f}  "
          f"逐根 {' '.join(f'{v:.0f}' for v in f['per_bearing'])}")
    if args.json:
        Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
