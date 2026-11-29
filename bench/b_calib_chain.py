#!/usr/bin/env python3
"""Fit a high-RUL offset on the real logkick chain's training predictions.

Runs the production ten-round chain per fold (ungated), saves its train/val/ev
predictions, then fits one offset on high training rows and applies it to the
held-out bearing.  A single-checkpoint alternative to the parent gate.
"""
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b_eval as E
import b_gate as G
import b_target as BT

APP = "app/b"
DATA = "/tmp/abcx/B/数据/x"


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    mod = E.load_module(APP)
    sys.path.insert(0, str(Path(APP).resolve()))
    model, data = E.load_data(mod, DATA, DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    rows = []
    with tempfile.TemporaryDirectory(prefix="calib-chain-") as tmp:
        tmp = Path(tmp)
        for name, train_rows, ev in BT.folds_of(tr, val):
            fold = tmp / f"{name}.npz"
            out = tmp / f"{name}-out.npz"
            G.fold_npz(fold, train_rows, val, ev)
            run = subprocess.run([sys.executable, str(HERE / "b_chain_pred.py"), APP,
                                  str(fold), str(out), "--ungated"], capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(run.stderr[-1500:])
            z = np.load(out)
            p_ev, y_ev = z["pred"], ev["y"]
            p_tr, y_tr = z["train_pred"], z["train_y"]
            p_val, y_val = z["val_pred"], z["val_y"]
            rec = dict(fold=name, base=rmse(p_ev, y_ev))
            for fit_name, pp, yy in (("train", p_tr, y_tr), ("val", p_val, y_val)):
                for th in (400, 600, 800, 1000, 1200, 1500):
                    m = pp > th
                    off = float(np.mean(yy[m] - pp[m])) if m.sum() >= 8 else 0.0
                    q = p_ev.copy()
                    q[q > th] += off
                    q = np.maximum(0, q)
                    rec[f"{fit_name}_{th}"] = rmse(q, y_ev)
                    rec[f"{fit_name}_{th}_off"] = off
                    rec[f"{fit_name}_{th}_n"] = int(m.sum())
            rows.append(rec)
            print(name, {k: round(v, 1) if isinstance(v, float) else v for k, v in rec.items() if k in ("base",) or k.endswith("_off")})
    loo = [r for r in rows if r["fold"] != "val"]
    print("\nLOO 9 aggregate:")
    for key in ("base", "train_400", "train_600", "train_800", "train_1000", "train_1200", "train_1500",
                "val_400", "val_600", "val_800", "val_1000", "val_1200", "val_1500"):
        vals = [r[key] for r in loo]
        print(f"  {key:12s} {np.sqrt(np.mean(np.square(vals))):7.1f}")
    (HERE / "b_calib_chain.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
