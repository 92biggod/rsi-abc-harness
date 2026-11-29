#!/usr/bin/env python3
"""Learned per-row gate: choose parent vs candidate from predictions + features.

Leave-one-bearing-out on the 12 proxy bearings.  A logistic gate is trained on
the other 11 bearings' out-of-fold predictions and features, then applied to the
held-out bearing.  Compare with the fixed parent gate.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b_eval as E

APP = "app/b"
DATA = "/tmp/abcx/B/数据/x"


def load_cache():
    out = {}
    for p in sorted((HERE / "b_gate_cache").glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        out[p.stem] = {k: z[k] for k in ("parent_pred", "cand_pred", "y", "groups", "ids")}
    return out


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def fit_logistic(F, t, l2=1.0, iters=300):
    F = np.column_stack([F, np.ones(len(F))])
    w = np.zeros(F.shape[1])
    for _ in range(iters):
        z = F @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        g = F.T @ (p - t) / len(t) + l2 * w
        g[-1] -= l2 * w[-1]
        H = (F.T * (p * (1 - p))) @ F / len(t) + l2 * np.eye(F.shape[1])
        H[-1, -1] -= l2
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def apply_logistic(w, F):
    F = np.column_stack([F, np.ones(len(F))])
    return 1.0 / (1.0 + np.exp(-np.clip(F @ w, -40, 40)))


def main():
    mod = E.load_module(APP)
    sys.path.insert(0, str(Path(APP).resolve()))
    model, data = E.load_data(mod, DATA, DATA + "/checkpoint.npz")
    id2x = {str(i): x for i, x in zip(data["train"]["ids"], data["train"]["x"])}
    id2x.update({str(i): x for i, x in zip(data["validation"]["ids"], data["validation"]["x"])})
    cache = load_cache()
    # stack, with bearing and feature matrix
    rows = []
    for name, z in cache.items():
        x = np.stack([id2x[str(i)] for i in z["ids"]])
        rows.append(dict(name=name, x=x, parent=z["parent_pred"], cand=z["cand_pred"],
                         y=z["y"], groups=z["groups"]))
    bearings = sorted({str(g) for r in rows for g in np.unique(r["groups"])})
    # all rows by bearing
    by = {}
    for r in rows:
        for g in np.unique(r["groups"]):
            m = r["groups"] == g
            by.setdefault(str(g), []).append(dict(x=r["x"][m], parent=r["parent"][m],
                                                 cand=r["cand"][m], y=r["y"][m]))
    for b in by:
        by[b] = {k: np.concatenate([d[k] for d in by[b]]) for k in ("x", "parent", "cand", "y")}
    parent = {b: rmse(by[b]["parent"], by[b]["y"]) for b in bearings}
    cand = {b: rmse(by[b]["cand"], by[b]["y"]) for b in bearings}
    print("parent 12", round(float(np.sqrt(np.mean([parent[b] ** 2 for b in bearings]))), 1))
    print("cand 12", round(float(np.sqrt(np.mean([cand[b] ** 2 for b in bearings]))), 1))
    for feature_mode in ("preds", "preds+x"):
        per = {}
        for b in bearings:
            tr = [x for x in bearings if x != b]
            X = np.concatenate([by[x]["x"] for x in tr])
            P = np.concatenate([by[x]["parent"] for x in tr])
            C = np.concatenate([by[x]["cand"] for x in tr])
            Y = np.concatenate([by[x]["y"] for x in tr])
            F = np.column_stack([P, C, P - C, P / (C + 1.0)])
            if feature_mode == "preds+x":
                F = np.column_stack([F, X])
            # standardize
            mu, sd = F.mean(0), F.std(0); sd[sd < 1e-8] = 1.0
            F = (F - mu) / sd
            t = (np.abs(P - Y) < np.abs(C - Y)).astype(float)
            w = fit_logistic(F, t, l2=1.0)
            Xb = by[b]["x"]
            Pb, Cb = by[b]["parent"], by[b]["cand"]
            Fb = np.column_stack([Pb, Cb, Pb - Cb, Pb / (Cb + 1.0)])
            if feature_mode == "preds+x":
                Fb = np.column_stack([Fb, Xb])
            Fb = (Fb - mu) / sd
            prob = apply_logistic(w, Fb)
            pred = np.where(prob > 0.5, Pb, Cb)
            per[b] = rmse(pred, by[b]["y"])
        bal = float(np.sqrt(np.mean([per[b] ** 2 for b in bearings])))
        print(feature_mode, "12 equal", round(bal, 1), "long", round(float(np.sqrt(np.mean([per[b] ** 2 for b in bearings if by[b]["y"].max() > 600]))), 1),
              "3_1", round(per.get("Bearing3_1", float("nan")), 1), "3_2", round(per.get("Bearing3_2", float("nan")), 1),
              "3_4", round(per.get("Bearing3_4", float("nan")), 1))


if __name__ == "__main__":
    main()
