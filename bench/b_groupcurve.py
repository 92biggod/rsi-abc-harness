"""Does a condition-aware level help logkick on bearings the network never saw?

Everything here goes through the production `continue_parent` and `group_guard`, so a
variant that wins can be copied into PLANS as is. The twelve evaluation bearings are the
public validation slice (3) plus leave-one-bearing-out over the nine training bearings,
the same proxy as bench/b_target.py.

The lever is the existing harmonic correction (baselines/harmonics.py): it reads the
operating condition from the dominant frequency of a single snapshot and multiplies the
prediction by sqrt(class mean life / overall mean life). Today it is only attached to
`vibration20`, which has no restart and a 20% curve.

  python bench/b_groupcurve.py --seeds 3 --json bench/b_groupcurve.json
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
VARIANTS = collections.OrderedDict([
    ("kick", dict(restart=dict(RESTART))),
    ("kick_h", dict(restart=dict(RESTART), harmonic=True)),
    ("kick_h35", dict(restart=dict(RESTART, weight=.35), harmonic=True)),
    ("kick_h65", dict(restart=dict(RESTART, weight=.65), harmonic=True)),
    ("vib", dict(restart=dict(RESTART), harmonic=True, grouping="vibration")),
    ("vib35", dict(restart=dict(RESTART, weight=.35), harmonic=True, grouping="vibration")),
])


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--variants", default="", help="comma list; default = all in VARIANTS")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    mod = E.load_module(args.app)
    rul = __import__("baselines.rul", fromlist=["continue_parent"])
    sub = __import__("contest_submission", fromlist=["group_guard"])
    model, data = E.load_data(mod, B.DATA, B.DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    names_all = [str(g) for g in np.unique(val["groups"])] + [str(g) for g in np.unique(tr["groups"])]
    pub = [str(g) for g in np.unique(val["groups"])]
    lives = {str(g): float(np.where(val["groups"] == g, val["y"], 0).max()) for g in np.unique(val["groups"])}
    lives.update({str(g): float(tr["y"][tr["groups"] == g].max()) for g in np.unique(tr["groups"])})
    nrows = {str(g): int((val["groups"] == g).sum()) for g in np.unique(val["groups"])}
    variants = args.variants.split(",") if args.variants else list(VARIANTS)

    sq = collections.defaultdict(lambda: collections.defaultdict(list))  # variant -> bearing -> mse per seed
    psq = collections.defaultdict(list)
    decision = collections.defaultdict(list)
    for fold, a, ev in B.folds_of(tr, val):
        for seed in range(args.seeds):
            m = copy.deepcopy(model)
            m.meta["seed"] = int(seed)
            parent = mod["Predictor"](m)
            before = parent.predict(ev["x"])
            for name in np.unique(ev["groups"]):
                psq[str(name)].append(rmse(before[ev["groups"] == name], ev["y"][ev["groups"] == name]) ** 2)
            for v in variants:
                opts = dict(BASE, **VARIANTS[v])
                cand, trace = rul.continue_parent(parent, a, ev, opts)
                pred = cand.predict(ev["x"])
                for name in np.unique(ev["groups"]):
                    mask = ev["groups"] == name
                    sq[v][str(name)].append(rmse(pred[mask], ev["y"][mask]) ** 2)
                if fold == "val":
                    guard = sub.group_guard(ev, a["groups"], before, cand)
                    agg_after, agg_before = rmse(pred, ev["y"]), rmse(before, ev["y"])
                    decision[v].append(dict(adopt=bool(agg_after < agg_before and guard["passed"]),
                                            guard=bool(guard["passed"]), agg=agg_after,
                                            balanced_gain=guard.get("balanced_gain"),
                                            worst=guard.get("worst_bearing_gain"),
                                            phase=trace["selected_phase"], epoch=trace["selected_epoch"]))

    per = {v: {b: float(np.sqrt(np.mean(x))) for b, x in d.items()} for v, d in sq.items()}
    per = dict(parent={b: float(np.sqrt(np.mean(x))) for b, x in psq.items()}, **per)

    def equal(nb, r):
        return float(np.sqrt(np.mean([r[b] ** 2 for b in nb])))

    def aggregate(r):
        return float(np.sqrt(sum(r[b] ** 2 * nrows[b] for b in pub) / sum(nrows.values())))

    short = [b for b in names_all if lives[b] < 1200]
    long_ = [b for b in names_all if lives[b] >= 1200]
    ref = per["kick"]
    rows = []
    print(f"{'variant':<10}{'pub agg':>9}{'pub equal':>10}{'short 9':>9}{'long 3':>8}{'win/kick':>9}{'worst':>8}{'adopt r1':>9}")
    for v, r in per.items():
        gains = [(1 - r[b] / ref[b]) for b in names_all] if v != "kick" else [0.] * len(names_all)
        d = decision.get(v) or []
        adopt = f"{sum(x['adopt'] for x in d)}/{len(d)}" if d else "-"
        row = dict(variant=v, pub_aggregate=aggregate(r), pub_equal=equal(pub, r), short=equal(short, r),
                   long=equal(long_, r), wins_vs_kick=int(sum(g > 0 for g in gains)),
                   worst_vs_kick=float(min(gains)), per_bearing=r,
                   round1=[dict(adopt=x["adopt"], guard=x["guard"], agg=x["agg"],
                                balanced_gain=x["balanced_gain"], worst_bearing_gain=x["worst"],
                                phase=x["phase"], epoch=x["epoch"]) for x in d])
        rows.append(row)
        print(f"{v:<10}{row['pub_aggregate']:>9.1f}{row['pub_equal']:>10.1f}{row['short']:>9.1f}{row['long']:>8.1f}"
              f"{row['wins_vs_kick']:>7}/12{100 * row['worst_vs_kick']:>7.1f}%{adopt:>9}")
    print("\nper-bearing RMSE (validation bearings first, then leave-one-out)")
    print(f"{'variant':<10}" + "".join(f"{b.replace('Bearing', ''):>9}" for b in names_all))
    for r in rows:
        print(f"{r['variant']:<10}" + "".join(f"{r['per_bearing'][b]:>9.1f}" for b in names_all))
    if args.json:
        Path(args.json).write_text(json.dumps(dict(seeds=args.seeds, variants=dict(VARIANTS), base=BASE, rows=rows),
                                              ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
