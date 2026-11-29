"""Local bench for the B bearing-RUL submission.

Runs the real B baseline data (7,032 train / 1,679 validation snapshots,
9 + 3 bearings) through whichever `app/b` code is on sys.path and reports
the two viewpoints that disagree in the contest:

  aggregate  -- what the host reports (snapshot weighted)
  balanced   -- one vote per bearing (what a different hidden slice looks like)

Usage:
    python3 bench/b_eval.py --app app --plans vibration95,plain --seed 0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_module(app_dir):
    sys.path.insert(0, str(Path(app_dir).resolve()))
    from baselines.data import read_dataset
    from baselines.input_vector import vectorizer
    from baselines.model import Model
    from baselines.rul import grouped_ids, metrics, Predictor
    return dict(read_dataset=read_dataset, vectorizer=vectorizer,
                Model=Model, grouped_ids=grouped_ids, metrics=metrics,
                Predictor=Predictor)


def load_data(mod, data_dir, ckpt):
    model = mod["Model"].load(ckpt)
    enc = mod["vectorizer"](model.meta["paths"])
    out = {}
    for split in ("train", "validation"):
        path = Path(data_dir) / "public" / f"{split}.jsonl"
        out[split] = mod["read_dataset"](str(path), "regression",
                                         expected_paths=model.meta["paths"],
                                         encode_inputs=enc)
        out[split]["groups"] = mod["grouped_ids"](out[split])
    return model, out


def bucket_report(pred, y):
    rows = []
    for lo, hi in ((0, 60), (60, 240), (240, 1e9)):
        mask = (y >= lo) & (y < hi)
        if not mask.any():
            continue
        e = pred[mask] - y[mask]
        rows.append(dict(bucket=f"[{lo},{hi if hi < 1e9 else 'inf'})",
                         n=int(mask.sum()),
                         rmse=float(np.sqrt(np.mean(e ** 2))),
                         bias=float(np.mean(e))))
    return rows


def report(mod, pred, data, label=""):
    y, groups = data["y"], data["groups"]
    agg = mod["metrics"](pred, y)
    per = {}
    for name in np.unique(groups):
        mask = groups == name
        m = mod["metrics"](pred[mask], y[mask])
        per[str(name)] = dict(n=int(mask.sum()), rmse=round(m["rmse"], 2),
                              bias=round(m["bias"], 1))
    balanced = float(np.sqrt(np.mean([v["rmse"] ** 2 for v in per.values()])))
    return dict(label=label,
                rmse=round(agg["rmse"], 4), mae=round(agg["mae"], 4),
                bias=round(agg["bias"], 2), balanced_rmse=round(balanced, 2),
                per_bearing=per, buckets=bucket_report(pred, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--data", default="/tmp/abcx/B/数据/x")
    ap.add_argument("--ckpt", default="/tmp/abcx/B/数据/x/checkpoint.npz")
    ap.add_argument("--plans", default="vibration95")
    ap.add_argument("--epochs", type=int, default=0, help="override nominal epochs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    np.random.seed(args.seed)
    mod = load_module(args.app)
    parent_model, data = load_data(mod, args.data, args.ckpt)
    tr, val = data["train"], data["validation"]
    parent = mod["Predictor"](parent_model)

    base = report(mod, parent.predict(val["x"]), val, "parent (official checkpoint)")
    print(json.dumps(base, ensure_ascii=False, indent=1))

    sys.path.insert(0, str(Path(args.app).resolve()))
    submission = __import__("contest_submission")
    out = [base]
    for name in args.plans.split(","):
        name = name.strip()
        if not name:
            continue
        options = dict(submission.PLANS[name])
        if args.epochs:
            options["epochs"] = args.epochs
        candidate, trace = submission.continue_parent(parent, tr, val, options)
        row = report(mod, candidate.predict(val["x"]), val, name)
        row["trace"] = dict(selected_epoch=trace["selected_epoch"],
                            trained_steps=trace["trained_steps"],
                            grouping=trace["grouping"],
                            epochs=[round(t["rmse"], 2) for t in trace["history"]])
        guard = submission.group_guard(val, tr["groups"], parent.predict(val["x"]), candidate)
        row["group_guard"] = dict(active=guard["active"], passed=guard["passed"])
        print(json.dumps(row, ensure_ascii=False, indent=1))
        out.append(row)
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main()
