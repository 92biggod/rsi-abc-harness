"""Run one app's ten-round chain on a fold and dump the final predictions.

`b_rounds.py` reports the public slice only; this helper writes the final
model's predictions for whichever rows a caller hands over, so `b_target.py`
can score the chain on bearings it was never tuned on.  Run it through a
subprocess: the 0.4.2 and 0.5.1 trees share module names and cannot coexist.

    python3 bench/b_chain_pred.py <app> <fold.npz> <out.npz> [--rounds 10]

fold.npz holds x/y/ids/groups/sha256 for `train_*` and `val_*`, plus `ev_x`
(the rows to predict) and `ev_groups`.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("app")
    ap.add_argument("fold")
    ap.add_argument("out")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--ckpt", default="/tmp/abcx/B/数据/x/checkpoint.npz")
    ap.add_argument("--ungated", action="store_true", help="disable the long-life parent fallback")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.app).resolve()))
    from baselines.model import Model
    from baselines.rul import metrics, Predictor
    submission = importlib.import_module("contest_submission")

    z = np.load(args.fold, allow_pickle=True)

    def rows(prefix):
        return dict(x=z[f"{prefix}_x"], y=z[f"{prefix}_y"], ids=list(z[f"{prefix}_ids"]),
                    groups=z[f"{prefix}_groups"], sha256=str(z[f"{prefix}_sha256"]),
                    paths=[str(v) for v in z[f"{prefix}_paths"]])

    tr, val = rows("train"), rows("val")
    hashes = {"train": tr["sha256"], "validation": val["sha256"]}
    parent = Predictor(Model.load(args.ckpt))
    parent_id, history = "round-00-parent", []
    adopted = []
    for index in range(1, args.rounds + 1):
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
        if name == "hold":
            continue
        before = parent.predict(val["x"])
        candidate, _ = submission.continue_parent(parent, tr, val, submission.effective_options(name, history, parent_id, hashes))
        after = candidate.predict(val["x"])
        guard = submission.group_guard(val, tr["groups"], before, candidate)
        adopt = metrics(after, val["y"])["rmse"] < metrics(before, val["y"])["rmse"] and guard["passed"]
        history.append({"selected_artifact_id": parent_id, "configuration": {
            "plan": name, "hashes": hashes, "parent": parent_id, "adopt": bool(adopt),
            "parent_rmse": metrics(before, val["y"])["rmse"], "host_candidate_rmse": metrics(after, val["y"])["rmse"]}})
        if adopt:
            parent, parent_id = candidate, f"round-{index:02d}-{name}"
            adopted.append(parent_id)
    if args.ungated:
        parent.base = None
    np.savez(args.out, pred=parent.predict(z["ev_x"]), groups=z["ev_groups"], adopted=json.dumps(adopted),
             train_pred=parent.predict(tr["x"]), train_y=tr["y"], train_groups=tr["groups"],
             val_pred=parent.predict(val["x"]), val_y=val["y"], val_groups=val["groups"])


if __name__ == "__main__":
    main()
