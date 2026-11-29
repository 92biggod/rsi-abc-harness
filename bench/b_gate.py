#!/usr/bin/env python3
"""Can a per-row parent/candidate gate fix B's long-life (worst) stage?

The 0.5.2 chain is much better on short bearings but underestimates long-life
ones; the official parent is much better on 3_1/3_2.  This script caches the
per-row parent and 0.5.2 predictions for the public validation fold and the
leave-one-bearing-out folds, then sweeps simple gates that use only the current
row's two predictions (no bearing id, no cross-row information).

    python3 bench/b_gate.py --folds val,3_1,3_2,3_3
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b_eval as E
import b_target as BT

DATA = "/tmp/abcx/B/数据/x"


def fold_npz(path, train_rows, val, ev):
    np.savez(path,
             train_x=train_rows["x"], train_y=train_rows["y"],
             train_ids=np.array(train_rows["ids"], dtype=object), train_groups=train_rows["groups"],
             train_sha256=train_rows["sha256"], train_paths=np.array(train_rows["paths"], dtype=object),
             val_x=val["x"], val_y=val["y"], val_paths=np.array(val["paths"], dtype=object),
             val_ids=np.array(val["ids"], dtype=object), val_groups=val["groups"], val_sha256=val["sha256"],
             ev_x=ev["x"], ev_groups=ev["groups"])


def collect(app, data_dir, ckpt, folds_wanted, cache_dir):
    mod = E.load_module(app)
    sys.path.insert(0, str(Path(app).resolve()))
    model, data = E.load_data(mod, data_dir, ckpt)
    tr, val = data["train"], data["validation"]
    parent = mod["Predictor"](model)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    with tempfile.TemporaryDirectory(prefix="b-gate-") as tmp:
        tmp = Path(tmp)
        for name, train_rows, ev in BT.folds_of(tr, val):
            if folds_wanted and name not in folds_wanted:
                continue
            cache = cache_dir / f"{name}.npz"
            if cache.exists():
                z = np.load(cache, allow_pickle=True)
                out[name] = {k: z[k] for k in ("parent_pred", "cand_pred", "y", "groups", "ids")}
                continue
            fold = tmp / f"{name}.npz"
            out_npz = tmp / f"{name}-pred.npz"
            fold_npz(fold, train_rows, val, ev)
            run = subprocess.run([sys.executable, str(HERE / "b_chain_pred.py"), app,
                                  str(fold), str(out_npz), "--ungated"], capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(f"chain {name} failed:\n{run.stderr[-2000:]}")
            cand = np.load(out_npz)["pred"]
            parent_pred = parent.predict(ev["x"])
            np.savez(cache, parent_pred=parent_pred, cand_pred=cand, y=ev["y"],
                     groups=ev["groups"], ids=np.array(ev["ids"], dtype=object))
            out[name] = dict(parent_pred=parent_pred, cand_pred=cand, y=ev["y"],
                             groups=ev["groups"], ids=ev["ids"])
            print(f"cached {name}: {len(ev['y'])} rows", flush=True)
    return out


def stack(preds):
    return {k: np.concatenate([v[k] for v in preds.values()]) for k in
            ("parent_pred", "cand_pred", "y", "groups", "ids")}


def metrics(pred, y, groups):
    per = {}
    for g in np.unique(groups):
        m = groups == g
        per[str(g)] = float(np.sqrt(np.mean((pred[m] - y[m]) ** 2)))
    vals = list(per.values())
    return dict(per=per, balanced=float(np.sqrt(np.mean(np.square(vals)))),
                aggregate=float(np.sqrt(np.mean((pred - y) ** 2))))


def evaluate(name, pred, data, short, long):
    m = metrics(pred, data["y"], data["groups"])
    m["name"] = name
    m["short"] = float(np.sqrt(np.mean([m["per"][b] ** 2 for b in short])))
    m["long"] = float(np.sqrt(np.mean([m["per"][b] ** 2 for b in long])))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--ckpt", default=DATA + "/checkpoint.npz")
    ap.add_argument("--folds", default="val,3_1,3_2,3_3")
    ap.add_argument("--cache", default=str(HERE / "b_gate_cache"))
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    wanted = {x for x in args.folds.split(",") if x}
    if not wanted:
        wanted = None
    data = collect(args.app, args.data, args.ckpt, wanted, Path(args.cache))
    d = stack(data)
    bearings = [str(g) for g in np.unique(d["groups"])]
    life = {}
    for name, rows in data.items():
        for g in np.unique(rows["groups"]):
            life[str(g)] = float(rows["y"][rows["groups"] == g].max())
    short = [b for b in bearings if life[b] <= 600]
    long = [b for b in bearings if life[b] > 600]
    cand = evaluate("candidate", d["cand_pred"], d, short, long)
    par = evaluate("parent", d["parent_pred"], d, short, long)
    print(f"\n轴承 {len(bearings)} 根；短 {short}；长 {long}")
    print(f"{'方案':<26}{'12等权':>10}{'短':>9}{'长':>9}{'聚合':>9}")
    for r in (par, cand):
        print(f"{r['name']:<26}{r['balanced']:>10.1f}{r['short']:>9.1f}{r['long']:>9.1f}{r['aggregate']:>9.1f}")
    print("逐根 candidate / parent：")
    for b in bearings:
        print(f"  {b:10s} cand {cand['per'].get(b, float('nan')):8.1f}  parent {par['per'].get(b, float('nan')):8.1f}")

    rows = []
    for t in [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600]:
        for kind, gate in (
            ("parent>T", d["parent_pred"] > t),
            ("cand>T", d["cand_pred"] > t),
            ("max>T", np.maximum(d["parent_pred"], d["cand_pred"]) > t),
            ("parent-cand>D", d["parent_pred"] - d["cand_pred"] > t),
        ):
            pred = np.where(gate, d["parent_pred"], d["cand_pred"])
            r = evaluate(f"{kind}={t}", pred, d, short, long)
            rows.append(r)
    # a few blends on the parent>T gate
    for t in (1200, 1400, 1600, 1800, 2000):
        for a in (0.5, 0.75, 1.0):
            gate = d["parent_pred"] > t
            pred = np.where(gate, a * d["parent_pred"] + (1 - a) * d["cand_pred"], d["cand_pred"])
            rows.append(evaluate(f"blend{t}@{a}", pred, d, short, long))
    rows.sort(key=lambda r: r["balanced"])
    print("\n最佳 15 个门（按 12 根等权）：")
    print(f"{'方案':<24}{'12等权':>10}{'短':>9}{'长':>9}{'聚合':>9}")
    for r in rows[:15]:
        print(f"{r['name']:<24}{r['balanced']:>10.1f}{r['short']:>9.1f}{r['long']:>9.1f}{r['aggregate']:>9.1f}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(
            life=life, short=short, long=long, candidate=cand, parent=par, gates=rows),
            ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()