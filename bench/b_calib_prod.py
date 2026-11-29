#!/usr/bin/env python3
"""Production-style high-RUL offset calibration, leave-one-bearing-out.

For each fold train the logkick candidate on the fold's training rows, then fit
a single offset on:
  - the candidate's training predictions (train fit), or
  - the public validation predictions (validation fit),
for rows with prediction > T; apply it to the held-out rows.
No parent artifact is needed at inference; the offset lives in checkpoint meta.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b_eval as E
import b_target as BT

DATA = "/tmp/abcx/B/数据/x"
APP = "app/b"
OPTS = dict(lr=.0005, epochs=8, weight=.05, balance=True, balance_power=.5,
            eps=25., power=0., restart=dict(lr=.0005, epochs=8, weight=.5))


def fit_offset(pred, y, T):
    m = pred > T
    if m.sum() < 8:
        return 0.0
    return float(np.mean(y[m] - pred[m]))


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    mod = E.load_module(APP)
    sys.path.insert(0, str(Path(APP).resolve()))
    import importlib
    rul = mod
    rul["prepare"] = importlib.import_module("baselines.rul").prepare
    model, data = E.load_data(mod, DATA, DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    parent = mod["Predictor"](model)
    T = BT.predictor_class(mod["Predictor"])
    rows = []
    for name, train_rows, ev in BT.folds_of(tr, val):
        c = BT.train(T, rul, parent, train_rows, val, OPTS, 0)
        p_ev = c.predict(ev["x"])
        p_tr = c.predict(train_rows["x"])
        p_val = c.predict(val["x"])
        rec = dict(fold=name, n=len(ev["y"]), base=rmse(p_ev, ev["y"]))
        for fit_name, pred, y in (("train", p_tr, train_rows["y"]), ("val", p_val, val["y"])):
            if fit_name == "val" and name == "val":
                # in-sample for the validation fold; skip as a clean estimate
                pass
            for th in (800, 1000, 1200, 1500):
                off = fit_offset(pred, y, th)
                rec[f"{fit_name}_{th}"] = rmse(np.maximum(0, p_ev + (p_ev > th) * off), ev["y"])
                rec[f"{fit_name}_{th}_off"] = off
        rows.append(rec)
        print(name, {k: round(v, 1) if isinstance(v, float) else v for k, v in rec.items() if k.endswith(("base", "800", "1000", "1200", "1500"))})
    # aggregate LOO only (exclude val fold for a clean fit)
    loo = [r for r in rows if r["fold"] != "val"]
    print("\nLOO aggregate (n=%d):" % len(loo))
    for key in ("base", "train_800", "train_1000", "train_1200", "train_1500",
                "val_800", "val_1000", "val_1200", "val_1500"):
        vals = [r[key] for r in loo]
        print(f"  {key:12s} {np.sqrt(np.mean(np.square(vals))):7.1f}")
    (HERE / "b_calib_prod.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
