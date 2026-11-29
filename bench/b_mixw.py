"""Post-hoc: the curve weight of the shipped logkick, swept on the trained phase-two model.

Prediction = (1-w) * network + w * curve, so w can be changed after training without re-fitting.
Reports public per-bearing RMSE for w in 0..1, and a 'stage score' under the inferred hidden composition
(two long-life slices like Bearing3_4, one short-life slice = mean of Bearing1_4 / Bearing2_4), relative to
the parent, normalised by the parent (reference assumed far below the baseline: gain = improvement).

  python3 bench/b_mixw.py [--json bench/b_mixw.json]
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import b_eval as E, b_target as B

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--app", default="app/b"); ap.add_argument("--json", default="")
    a = ap.parse_args()
    mod = E.load_module(a.app); sys.path.insert(0, str(Path(a.app).resolve()))
    model, data = E.load_data(mod, B.DATA, B.DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    rul = __import__("baselines.rul", fromlist=["continue_parent"])
    plans = __import__("contest_submission", fromlist=["PLANS"]).PLANS
    opts = dict(plans["logkick"]); opts.pop("name", None)
    seed = opts.pop("seed", None)
    pred0 = mod["Predictor"](model)
    for seed in (0, 1, 2):
        model.meta["seed"] = seed
        p, info = rul.continue_parent(mod["Predictor"](model), tr, val, opts)
        base = p.parent.meta["rul_aux_weight"]
        rows = []
        for w in np.round(np.arange(0, 1.01, .1), 2):
            p.parent.meta["rul_aux_weight"] = float(w)
            pred = p.predict(val["x"])
            per = {str(g): float(np.sqrt(np.mean((pred[val["groups"] == g] - val["y"][val["groups"] == g]) ** 2))) for g in np.unique(val["groups"])}
            par = {str(g): float(np.sqrt(np.mean((pred0.predict(val["x"])[val["groups"] == g] - val["y"][val["groups"] == g]) ** 2))) for g in np.unique(val["groups"])}
            agg = float(np.sqrt(np.mean((pred - val["y"]) ** 2)))
            rel = {g: 1 - per[g] / par[g] for g in per}
            stage = (2 * rel["Bearing3_4"] + (rel["Bearing1_4"] + rel["Bearing2_4"]) / 2) / 3
            rows.append(dict(w=float(w), aggregate=agg, equal=float(np.sqrt(np.mean(np.square(list(per.values()))))), per=per, stage_inferred=float(stage)))
        p.parent.meta["rul_aux_weight"] = base
        print(f"seed {seed}: selected phase {info['selected_phase']} epoch {info['selected_epoch']}, shipped weight {base}")
        print('  %5s %9s %7s %7s %7s %7s   %8s' % ('w', '公开聚合', '等权', '1_4', '2_4', '3_4', '推断构成得分'))
        for r in rows:
            print('  %5.2f %9.1f %7.1f %7.1f %7.1f %7.1f   %+8.3f' % (r["w"], r["aggregate"], r["equal"], r["per"]["Bearing1_4"], r["per"]["Bearing2_4"], r["per"]["Bearing3_4"], r["stage_inferred"]))
        if a.json and seed == 0:
            Path(a.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
