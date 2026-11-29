"""Post-hoc probe: give only the curve half of logkick its own operating condition.

Trains the production logkick (phase one log(RUL+25), phase two minutes with the restart,
network and curve 50/50), then rebuilds the prediction from its two halves:
    pooled     : (1-a) * network + a * pooled curve, a = the checkpoint's weight (what ships today)
    harmonic   : whole prediction times the class factor               (= kick_h)
    cur_harm   : the class factor on the curve term only
    cond(l)    : a * ((1-l) * pooled curve + l * class curve) + (1-a) * network
A condition curve is `baselines.curve.fit` on the training bearings of one class only,
selected per snapshot by the production harmonic code (dominant frequency). Snapshots
whose class is not identified keep the pooled curve.

Result (2026-11-29): the harmonic classes are not operating conditions. The training rows
of all three conditions land in every class, and no single feature separates the
conditions (between/within spread of per-bearing medians at most 1.22). The condition
curves therefore do not help; the file is kept as the record of that negative result.

The training-time epoch selection still looks at the pooled mixture, so a winner has to be
re-trained with the condition curve inside continue_parent before it means anything.
  python bench/b_condcurve.py --seeds 3 --json bench/b_condcurve.json
"""
import argparse
import collections
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import b_eval as E  # noqa: E402
import b_target as B  # noqa: E402

BASE = dict(lr=.0005, epochs=8, weight=.05, balance=True, log_eps=25.)
RESTART = dict(lr=.0005, epochs=8, weight=.5)
LAMBDAS = (.5, 1.)


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))


def condition_curves(tr, cfg, curve_mod):
    """One pooled `curve.fit` per operating condition; index -1 keeps the pooled curve."""
    factor = curve_mod["adjustment"](tr["x"], cfg)
    rates = np.asarray(cfg["factors"])
    index = np.argmin(np.abs(factor[:, None] - rates[None, :]), axis=1)
    index[np.abs(factor - rates[index]) > 1e-9] = -1
    out = {}
    for k in np.unique(index[index >= 0]):
        mask = index == k
        names, counts = np.unique(tr["groups"][mask], return_counts=True)
        if len(names) < 2 or counts.min() < 4:
            continue
        part = dict(x=tr["x"][mask], y=tr["y"][mask], paths=tr["paths"])
        model, _, _ = curve_mod["fit"](part, tr["groups"][mask], np.ones(int(mask.sum()), bool), bearing_exponent=0.)
        out[int(k)] = dict(model=model, bearings=[str(n) for n in names], rows=int(mask.sum()))
    return out, index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    mod = E.load_module(args.app)
    rul = __import__("baselines.rul", fromlist=["continue_parent"])
    harm = __import__("baselines.harmonics", fromlist=["fit_harmonics", "adjustment"])
    curve_mod = __import__("baselines.curve", fromlist=["fit"])
    model, data = E.load_data(mod, B.DATA, B.DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    names_all = [str(g) for g in np.unique(val["groups"])] + [str(g) for g in np.unique(tr["groups"])]
    pub = [str(g) for g in np.unique(val["groups"])]
    lives = {str(g): float(np.where(val["groups"] == g, val["y"], 0).max()) for g in np.unique(val["groups"])}
    lives.update({str(g): float(tr["y"][tr["groups"] == g].max()) for g in np.unique(tr["groups"])})
    nrows = {str(g): int((val["groups"] == g).sum()) for g in np.unique(val["groups"])}

    labels = ["network", "pooled", "harmonic", "cur_harm"] + [f"cond{l:g}" for l in LAMBDAS] + ["cond_only"]
    sq = collections.defaultdict(lambda: collections.defaultdict(list))
    psq = collections.defaultdict(list)
    coverage = []
    for fold, a, ev in B.folds_of(tr, val):
        cfg = harm.fit_harmonics(a, rul.grouped_ids(a))
        curves, train_index = condition_curves(a, cfg, dict(fit=curve_mod.fit, adjustment=harm.adjustment))
        factor = harm.adjustment(ev["x"], cfg)
        rates = np.asarray(cfg["factors"])
        ev_index = np.argmin(np.abs(factor[:, None] - rates[None, :]), axis=1)
        ev_index[np.abs(factor - rates[ev_index]) > 1e-9] = -1
        for b in np.unique(ev["groups"]):
            coverage.append(dict(fold=fold, bearing=str(b), life=lives[str(b)], n=int((ev["groups"] == b).sum()),
                                 identified=float(np.mean(ev_index[ev["groups"] == b] >= 0)),
                                 condition=int(np.bincount(ev_index[ev["groups"] == b].clip(0)).argmax()),
                                 curve_available=bool(int(np.bincount(ev_index[ev["groups"] == b].clip(0)).argmax()) in curves)))
        for seed in range(args.seeds):
            m = copy.deepcopy(model)
            m.meta["seed"] = int(seed)
            parent = mod["Predictor"](m)
            before = parent.predict(ev["x"])
            cand, _ = rul.continue_parent(parent, a, ev, dict(BASE, restart=dict(RESTART)))
            net = np.asarray(cand.network_output(ev["x"]))
            pooled = np.asarray(cand.curve.predict(ev["x"]))
            # The selected epoch may come from phase one (5% curve), so read the weight.
            alpha = float(cand.parent.meta.get("rul_aux_weight", 0.))

            def mix(curve):
                return (1 - alpha) * net + alpha * curve
            cond = pooled.copy()
            for k, item in curves.items():
                sel = ev_index == k
                cond[sel] = item["model"].predict(ev["x"][sel])
            preds = dict(network=net, pooled=mix(pooled), harmonic=mix(pooled) * factor,
                         cur_harm=mix(pooled * factor))
            for l in LAMBDAS:
                preds[f"cond{l:g}"] = mix((1 - l) * pooled + l * cond)
            preds["cond_only"] = cond
            if cand.stages is not None:  # the terminal-life correction Predictor.predict applies last
                scores = cand.stages.probabilities(ev["x"])
                preds = {k: cand.stages.correct(v, scores) for k, v in preds.items()}
            for label, pred in preds.items():
                for b in np.unique(ev["groups"]):
                    mask = ev["groups"] == b
                    sq[label][str(b)].append(rmse(pred[mask], ev["y"][mask]) ** 2)
            for b in np.unique(ev["groups"]):
                mask = ev["groups"] == b
                psq[str(b)].append(rmse(before[mask], ev["y"][mask]) ** 2)

    per = {v: {b: float(np.sqrt(np.mean(x))) for b, x in d.items()} for v, d in sq.items()}
    per = dict(parent={b: float(np.sqrt(np.mean(x))) for b, x in psq.items()}, **per)

    def equal(nb, r):
        return float(np.sqrt(np.mean([r[b] ** 2 for b in nb])))

    def aggregate(r):
        return float(np.sqrt(sum(r[b] ** 2 * nrows[b] for b in pub) / sum(nrows.values())))

    short = [b for b in names_all if lives[b] < 1200]
    long_ = [b for b in names_all if lives[b] >= 1200]
    ref = per["pooled"]
    parent_agg = aggregate(per["parent"])
    rows = []
    print(f"{'predictor':<11}{'pub agg':>9}{'pub equal':>10}{'short 9':>9}{'long 3':>8}{'win':>6}{'worst':>8}{'agg vs parent':>15}")
    for v, r in per.items():
        gains = [(1 - r[b] / ref[b]) for b in names_all] if v not in ("pooled",) else [0.] * len(names_all)
        row = dict(predictor=v, pub_aggregate=aggregate(r), pub_equal=equal(pub, r), short=equal(short, r),
                   long=equal(long_, r), wins_vs_pooled=int(sum(g > 0 for g in gains)),
                   worst_vs_pooled=float(min(gains)), per_bearing=r)
        rows.append(row)
        vs = "+" if row["pub_aggregate"] < parent_agg else " "
        print(f"{v:<11}{row['pub_aggregate']:>9.1f}{row['pub_equal']:>10.1f}{row['short']:>9.1f}{row['long']:>8.1f}"
              f"{row['wins_vs_pooled']:>4}/12{100 * row['worst_vs_pooled']:>7.1f}%{vs}{100 * (1 - row['pub_aggregate'] / parent_agg):>14.1f}%")
    print("\nper-bearing RMSE (validation bearings first, then leave-one-out)")
    print(f"{'predictor':<11}" + "".join(f"{b.replace('Bearing', ''):>9}" for b in names_all))
    for r in rows:
        print(f"{r['predictor']:<11}" + "".join(f"{r['per_bearing'][b]:>9.1f}" for b in names_all))
    print("\ncondition identification on the evaluation bearings")
    for c in coverage:
        print(f"  {c['fold']:<8}{c['bearing']:<11}life {c['life']:>5.0f}  identified {100 * c['identified']:>5.1f}%  "
              f"condition {c['condition']}  condition curve available: {c['curve_available']}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(seeds=args.seeds, rows=rows, coverage=coverage), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
