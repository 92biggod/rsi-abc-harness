"""Post-hoc probe: is the operating condition (and hence the life scale) learnable in a SUPERVISED way?

Earlier probes were unsupervised (harmonic classes, between/within spread of per-bearing medians) and concluded
that a single snapshot carries no condition information. This asks the question the other way round: train a
classifier / regressor on the 11 other bearings and read the condition and the log life of the held-out one.

  cond_true : 3-class multinomial logistic regression -> majority vote per held-out bearing
  cond_rand : same with the condition labels permuted over training bearings (reference level)
  life      : ridge on log(bearing life) -> mean prediction per held-out bearing
  curve_pool: the production cross-bearing curve fitted on all 11 training bearings (what ships)
  curve_cond: the same curve fitted on the training bearings of the held-out bearing's TRUE condition
  curve_pred: the same, on the bearings of the PREDICTED condition

Leave-one-bearing-out over the 12 public bearings (3 validation + 9 training).

  python3 bench/b_condclf.py [--json bench/b_condclf.json]
"""
import argparse
from statistics import NormalDist
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import b_eval as E  # noqa: E402
import b_target as B  # noqa: E402

SEED = 0


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))


def gauss_rank(xtr, xev):
    """Per-feature rank -> normal quantile, fitted on training rows; evaluation rows by interpolation."""
    out_tr, out_ev = np.empty_like(xtr, dtype=float), np.empty_like(xev, dtype=float)
    n = len(xtr)
    grid = (np.arange(n) + .5) / n
    z = np.array([NormalDist().inv_cdf(g) for g in grid])
    for j in range(xtr.shape[1]):
        order = np.sort(xtr[:, j])
        r = np.empty(n)
        r[np.argsort(xtr[:, j], kind='stable')] = z
        out_tr[:, j] = r
        out_ev[:, j] = np.interp(xev[:, j], order, z)
    return out_tr, out_ev


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def logreg(a, t, w, l2=1e-2, iters=400, lr=.5):
    k = t.max() + 1
    onehot = np.eye(k)[t]
    theta = np.zeros((a.shape[1], k))
    for _ in range(iters):
        p = softmax(a @ theta)
        g = a.T @ ((p - onehot) * w[:, None]) / w.sum() + l2 * theta
        theta -= lr * g
    return theta


def ridge(a, t, w, l2=1.0):
    aw = a * np.sqrt(w)[:, None]
    tw = t * np.sqrt(w)
    return np.linalg.solve(aw.T @ aw / w.sum() + l2 * np.eye(a.shape[1]), aw.T @ tw / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    mod = E.load_module(args.app)
    curve_mod = __import__("baselines.curve", fromlist=["fit"])
    model, data = E.load_data(mod, B.DATA, B.DATA + "/checkpoint.npz")
    tr, val = data["train"], data["validation"]
    x = np.concatenate([tr["x"], val["x"]])
    y = np.concatenate([tr["y"], val["y"]])
    groups = np.concatenate([tr["groups"], val["groups"]])
    paths = tr["paths"]
    names = [str(g) for g in np.unique(groups)]
    life = {n: float(y[groups == n].max()) for n in names}
    cond = {n: int(n.split('_')[0][-1]) for n in names}
    labels = np.array([cond[str(g)] for g in groups])
    rng = np.random.default_rng(SEED)

    rows = []
    for held in names:
        m = groups == held
        a_tr, a_ev = gauss_rank(x[~m], x[m])
        a_tr = np.column_stack([a_tr, np.ones(len(a_tr))])
        a_ev = np.column_stack([a_ev, np.ones(len(a_ev))])
        gtr = groups[~m]
        w = np.ones(len(gtr))
        for n in np.unique(gtr):
            w[gtr == n] = 1. / (gtr == n).sum()
        w /= w.sum()
        row = dict(bearing=held, condition=cond[held], life=round(life[held]))

        theta = logreg(a_tr, labels[~m] - 1, w)
        prob = softmax(a_ev @ theta)
        row["cond_true"] = int(prob.mean(axis=0).argmax() + 1)
        row["cond_conf"] = round(float(prob.mean(axis=0).max()), 3)
        row["row_acc"] = round(float((prob.argmax(axis=1) + 1 == labels[m]).mean()), 3)
        # reference: permuted condition labels over training bearings
        bearings_tr = [str(g) for g in np.unique(gtr)]
        perm = dict(zip(bearings_tr, rng.permutation([cond[n] for n in bearings_tr])))
        tperm = np.array([perm[str(g)] for g in gtr])
        keep = np.isin(labels[~m], np.unique(tperm))
        theta_p = logreg(a_tr[keep], tperm[keep] - 1, w[keep])
        row["cond_rand"] = int(softmax(a_ev @ theta_p).mean(axis=0).argmax() + 1)

        life_tr = np.array([np.log(life[str(g)]) for g in gtr])
        beta = ridge(a_tr, life_tr, w)
        row["life_pred"] = round(float(np.exp(a_ev @ beta).mean()), 1)

        part = dict(x=x[~m], y=y[~m], paths=paths)
        pooled, _, _ = curve_mod.fit(part, gtr, np.ones(len(gtr), bool), bearing_exponent=0.)
        row["curve_pool"] = round(rmse(pooled.predict(x[m]), y[m]), 1)
        for key, c in (("curve_cond", cond[held]), ("curve_pred", row["cond_true"])):
            sel = np.array([cond[str(g)] == c for g in gtr])
            if sel.sum() < 4:
                row[key] = None
                continue
            cm, _, _ = curve_mod.fit(dict(x=x[~m][sel], y=y[~m][sel], paths=paths), gtr[sel],
                                     np.ones(int(sel.sum()), bool), bearing_exponent=0.)
            row[key] = round(rmse(cm.predict(x[m]), y[m]), 1)
        rows.append(row)

    def summarize(key):
        out = {}
        for n in names:
            r = next(q for q in rows if q["bearing"] == n)
            if r.get(key) is not None:
                out[n] = r[key]
        return out

    acc = np.mean([r["cond_true"] == r["condition"] for r in rows])
    acc_rand = np.mean([r["cond_rand"] == r["condition"] for r in rows])
    lp = np.array([r["life_pred"] for r in rows]); lt = np.array([r["life"] for r in rows])
    rank = lambda v: np.argsort(np.argsort(v))
    spearman = np.corrcoef(rank(lp), rank(lt))[0, 1]
    summary = dict(condition_accuracy=float(acc), condition_accuracy_permuted=float(acc_rand),
                   condition_accuracy_by_condition={c: float(np.mean([r["cond_true"] == r["condition"] for r in rows if r["condition"] == c])) for c in (1, 2, 3)},
                   life_spearman=float(spearman), life_median_ratio=float(np.median(lp / lt)))
    for key in ("curve_pool", "curve_cond", "curve_pred"):
        vals = summarize(key)
        summary[key + "_equal"] = float(np.mean(list(vals.values())))
        summary[key + "_values"] = vals
    print(f"工况分类（按轴承多数票）准确率 {acc:.2f}，标签打乱后 {acc_rand:.2f}；按工况 {summary['condition_accuracy_by_condition']}")
    print(f"寿命预测与真值的 Spearman {spearman:.2f}，预测/真值中位比 {summary['life_median_ratio']:.2f}")
    print('%-12s %4s %6s %9s %6s %8s %10s %10s %10s' % ('轴承', '工况', '寿命', '预测工况', '置信', '行准确', '寿命预测', '池化曲线', '本工况曲线'))
    for r in rows:
        print('%-12s %4d %6d %9d %6.2f %8.2f %10.1f %10.1f %10s' % (r["bearing"], r["condition"], r["life"], r["cond_true"], r["cond_conf"], r["row_acc"], r["life_pred"], r["curve_pool"], r["curve_cond"]))
    print('等权曲线 RMSE：池化 %.1f，按真实工况 %.1f，按预测工况 %.1f' % (summary["curve_pool_equal"], summary["curve_cond_equal"], summary["curve_pred_equal"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(dict(summary=summary, rows=rows), f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
