"""How much would a seed ensemble of the shipped logkick buy?

The residual analysis says the error is mostly a per-bearing constant (bias), which averaging cannot remove.
This measures the part it can: train the production logkick configuration with 5 seeds per fold
(3 validation bearings + 9 leave-one-bearing-out), then score single seeds against the average prediction of
2 / 3 / 5 seeds. Bench-only; nothing in app/ changes.

  python3 bench/b_ensemble.py [--seeds 5] [--json bench/b_ensemble.json]
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import b_eval as E  # noqa: E402
import b_target as B  # noqa: E402

DATA = "/tmp/abcx/B/数据/x"
KICK = dict(eps=25., power=0., lr=.0005, epochs=8, weight=.05,
            restart=dict(lr=.0005, epochs=8, weight=.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    mod = E.load_module(args.app)
    sys.path.insert(0, str(Path(args.app).resolve()))
    mod["prepare"] = __import__("baselines.rul", fromlist=["prepare"]).prepare
    model, data = E.load_data(mod, DATA, DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    parent = mod["Predictor"](model)
    T = B.predictor_class(mod["Predictor"])
    seeds = list(range(args.seeds))
    opts = dict(B.SHARED, **KICK)

    sq = collections.defaultdict(lambda: collections.defaultdict(dict))   # variant -> bearing -> seed -> mse
    bias = collections.defaultdict(dict)
    for fold, a, ev in B.folds_of(tr, val):
        preds = []
        for s in seeds:
            c = B.train(T, mod, parent, a, val, opts, s)
            preds.append(c.predict(ev["x"]))
        preds = np.stack(preds)
        variants = {"single_%d" % (i + 1): preds[i] for i in range(len(seeds))}
        for k in (2, 3, 5):
            if k <= len(seeds):
                variants["ens%d" % k] = preds[:k].mean(axis=0)
        for name, pred in variants.items():
            for g in np.unique(ev["groups"]):
                m = ev["groups"] == g
                sq[name][str(g)][fold] = float(np.mean((pred[m] - ev["y"][m]) ** 2))
                bias[name][str(g)] = float(np.mean(pred[m] - ev["y"][m]))

    def agg(name, names):
        return float(np.sqrt(np.mean([np.mean(list(sq[name][n].values())) for n in names])))

    names = [str(g) for g in np.unique(val["groups"])]
    short = [n for n in names if val["y"][val["groups"] == n].max() <= 600]
    longs = [n for n in names if n not in short]
    rows_n = {str(g): int((val["groups"] == g).sum()) for g in np.unique(val["groups"])}
    life = {str(g): float(np.where(val["groups"] == g, val["y"], 0).max()) for g in np.unique(val["groups"])}
    unseen = [str(g) for g in np.unique(tr["groups"])]
    life.update({n: float(tr["y"][tr["groups"] == n].max()) for n in unseen})
    short += [n for n in unseen if life[n] <= 600]
    longs += [n for n in unseen if life[n] > 600]

    out = {}
    print('%-9s %8s %8s %8s %8s   %s' % ('变体', '公开聚合', '公开等权', '短未见9', '长未见3', '公开三根'))
    for name in sq:
        # public aggregate: pool the squared errors of the three validation bearings weighted by rows
        pub_pool = sum(sq[name][n]["val"] * rows_n[n] for n in names) / sum(rows_n[n] for n in names)
        per = [np.sqrt(sq[name][n]["val"]) for n in names]
        rec = dict(pub_aggregate=float(np.sqrt(pub_pool)), pub_equal=agg(name, names), per_public=[round(v, 1) for v in per],
                   short_unseen=agg(name, short), long_unseen=agg(name, longs),
                   per_bearing={n: round(float(np.sqrt(np.mean(list(sq[name][n].values())))), 1) for n in sq[name]})
        out[name] = rec
        print('%-9s %8.1f %8.1f %8.1f %8.1f   %s' % (name, rec["pub_aggregate"], rec["pub_equal"], rec["short_unseen"], rec["long_unseen"], per))
    singles = [n for n in out if n.startswith("single")]
    for key in ("pub_aggregate", "pub_equal", "short_unseen", "long_unseen"):
        out.setdefault("summary", {})[key] = dict(
            single_mean=float(np.mean([out[n][key] for n in singles])),
            **{"ens%d" % k: out["ens%d" % k][key] for k in (2, 3, 5) if "ens%d" % k in out})
    print("\n汇总：", json.dumps(out["summary"], ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
