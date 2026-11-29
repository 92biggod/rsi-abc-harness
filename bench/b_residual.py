"""Where does logkick's remaining error sit on bearings the network never saw?

Splits each held-out bearing into the two halves of the mixture (network alone,
curve alone) and scores a few oracles on the same predictions:
  level oracle   : subtract the per-bearing mean error (what a perfect life-level guess buys)
  side oracle    : per bearing, the better of network / curve / 50-50 mix (what a perfect
                   per-row gate could buy at most, by bearing)
  threshold gate : alpha(net) = 0 when the network alone says less than t, else 0.5.
                   A per-row rule from one snapshot only. The threshold is read off the
                   evaluation bearings here, so this is a peeked upper bound, not a result.
No platform host is involved. Usage:
  python bench/b_residual.py --seeds 3 --json bench/b_residual.json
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


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    mod = E.load_module(args.app)
    mod["prepare"] = __import__("baselines.rul", fromlist=["prepare"]).prepare
    model, data = E.load_data(mod, B.DATA, B.DATA + "/checkpoint.npz")
    parent = mod["Predictor"](model)
    T = B.predictor_class(mod["Predictor"])
    tr, val = data["train"], data["validation"]
    opts = dict(B.SHARED, eps=25., power=0., restart=dict(lr=.0005, epochs=8, weight=.5))

    pred = collections.defaultdict(list)  # bearing -> per seed dict of arrays
    life, nrows = {}, {}
    for fold, a, ev in B.folds_of(tr, val):
        for seed in range(args.seeds):
            c = B.train(T, mod, parent, a, ev, dict(opts), seed)
            net = np.asarray(c.network_output(ev["x"]))
            cur = np.asarray(c.curve.predict(ev["x"])) if c.curve is not None else None
            mix = np.asarray(c.predict(ev["x"]))
            par = np.asarray(parent.predict(ev["x"]))
            for name in np.unique(ev["groups"]):
                m = ev["groups"] == name
                life[str(name)] = float(ev["y"][m].max())
                nrows[str(name)] = int(m.sum())
                pred[str(name)].append(dict(y=ev["y"][m], par=par[m], net=net[m],
                                            cur=None if cur is None else cur[m], mix=mix[m]))

    names = list(pred)
    short = [n for n in names if life[n] < 1200]
    long_ = [n for n in names if life[n] >= 1200]
    pub = [n for n in names if n in set(map(str, np.unique(val["groups"])))]
    thresholds = [40, 60, 80, 120, 160, 240, 320]

    def per_bearing(score):  # score(d) -> RMSE ; averaged over seeds of squared error
        return {n: float(np.sqrt(np.mean([score(d) ** 2 for d in pred[n]]))) for n in names}

    def equal(nb, r):
        return float(np.sqrt(np.mean([r[n] ** 2 for n in nb])))

    def aggregate(r):
        return float(np.sqrt(sum(r[n] ** 2 * nrows[n] for n in pub) / sum(nrows[n] for n in pub)))

    out = {}
    print(f"{'bearing':<22}{'life':>6}{'rows':>6} | {'mix .5':>7} {'bias':>7} | {'net':>7} {'curve':>7} | {'level oracle':>12} | " +
          " ".join(f"gate>={t:>3}" for t in thresholds))
    R = {}
    R["mix"] = per_bearing(lambda d: rmse(d["mix"], d["y"]))
    R["net"] = per_bearing(lambda d: rmse(d["net"], d["y"]))
    R["cur"] = per_bearing(lambda d: rmse(d["cur"], d["y"]) if d["cur"] is not None else np.nan)
    R["lev"] = per_bearing(lambda d: rmse(d["mix"] - np.mean(d["mix"] - d["y"]), d["y"]))
    R["side"] = per_bearing(lambda d: min(rmse(d["mix"], d["y"]), rmse(d["net"], d["y"]),
                                          rmse(d["cur"], d["y"]) if d["cur"] is not None else np.inf))
    R["par"] = per_bearing(lambda d: rmse(d["par"], d["y"]))
    for t in thresholds:
        R[("gate", t)] = per_bearing(lambda d, t=t: rmse(np.where(d["net"] < t, d["net"], d["mix"]), d["y"]))
    for n in names:
        p, net, cur, lev, side = (R[k][n] for k in ("mix", "net", "cur", "lev", "side"))
        bias = float(np.mean([np.mean(d["mix"] - d["y"]) for d in pred[n]]))
        gates = {t: R[("gate", t)][n] for t in thresholds}
        out[n] = dict(life=life[n], rows=nrows[n], mix=p, bias=bias, net=net, curve=cur,
                      level_oracle=lev, side_oracle=side, gate={str(t): gates[t] for t in thresholds})
        print(f"{n:<22}{life[n]:>6.0f}{nrows[n]:>6} | {p:>7.1f} {bias:>+7.1f} | {net:>7.1f} {cur:>7.1f} | {lev:>12.1f} | " +
              " ".join(f"{gates[t]:>8.1f}" for t in thresholds))

    print("\noracles and the peeked gate, averaged the same way as B-FIX.md")
    print(f"{'':<18}{'pub aggregate':>14}{'pub equal':>10}{'unseen short (9)':>18}{'unseen long (3)':>16}")
    rows = collections.OrderedDict()
    for label, key in (("parent (official)", "par"), ("logkick (mix .5)", "mix"), ("network alone", "net"),
                       ("curve alone", "cur"), ("level oracle", "lev"), ("side oracle", "side")):
        rows[label] = R[key]
    for t in thresholds:
        rows[f"gate net<{t}"] = R[("gate", t)]
    summary = {}
    for label, r in rows.items():
        s = dict(pub_aggregate=aggregate(r), pub_equal=equal(pub, r), short=equal(short, r), long=equal(long_, r))
        summary[label] = s
        print(f"{label:<18}{s['pub_aggregate']:>14.1f}{s['pub_equal']:>10.1f}{s['short']:>18.1f}{s['long']:>16.1f}")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(seeds=args.seeds, bearings=out, summary=summary), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
