"""Which training target generalises to bearings the network has never seen?

The public validation slice holds three unseen bearings (1_4, 2_4, 3_4) and
90% of its rows belong to one of them.  Leaving each of the nine training
bearings out in turn adds nine more unseen bearings.  Every candidate is
trained here the way `continue_parent` trains it (same sampler, learning rate,
epoch rule) and only the target differs, so the table isolates the target.

    python3 bench/b_target.py --seeds 5 --json bench/b_target.json
"""
import argparse
import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b_eval as E

DATA = "/tmp/abcx/B/数据/x"
SHARED = dict(lr=.0005, epochs=8, weight=.05, balance=True, balance_power=.5)
# power 0 = log(y+eps); power 1 = y+eps; in between = Box-Cox style compromise.
CANDIDATES = {
    "linear": dict(eps=None, power=1.),
    "log10": dict(eps=10., power=0.),
    "log25": dict(eps=25., power=0.),
    "log50": dict(eps=50., power=0.),
    "log100": dict(eps=100., power=0.),
    "cbrt25": dict(eps=25., power=1. / 3.),
    "sqrt25": dict(eps=25., power=.5),
    "pow75_25": dict(eps=25., power=.75),
}
# Blends of two checkpoints: a reference ceiling only, the platform takes one checkpoint.
BLENDS = {"blend_lin+log25": ("linear", "log25"), "blend_lin+sqrt25": ("linear", "sqrt25")}


def target_of(y, eps, power):
    if eps is None:
        return y
    if power == 0:
        return np.log(y + eps)
    return (y + eps) ** power


def predictor_class(Predictor):
    class TargetPredictor(Predictor):
        eps = 0.
        power = 1.

        def network_output(self, x):
            p = self.parent.predict(x)
            # For the log target the checkpoint decides: phase two of a restart leaves it.
            eps = self.parent.meta.get("rul_log_eps") if self.power == 0 else self.eps
            if not eps:
                return p
            if self.power == 0:
                return np.maximum(0., np.exp(np.minimum(p, 50.)) - float(eps))
            return np.maximum(0., np.maximum(p, 1e-6) ** (1. / self.power) - float(eps))
    return TargetPredictor


def train(T, rul, parent, tr, val, opts, seed):
    groups = rul["grouped_ids"](tr)
    candidate = rul["prepare"](parent, tr, groups, opts["weight"])
    model = candidate.parent
    model.meta.update(learning_rate=opts["lr"], batch_size=64, seed=int(seed))
    eps, power = opts["eps"], opts["power"]
    target = target_of(tr["y"], eps, power)
    model.meta["rul_log_eps"] = float(eps) if (eps and power == 0) else None
    if opts.get("norm") != "keep":
        model.meta["target_mean"] = float(target.mean())
        model.meta["target_scale"] = max(float(target.std()), 1e-6)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), model.meta["steps"]]))
    w = None
    if opts["balance"]:
        _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
        w = 1 / counts[idx] ** float(opts.get("balance_power", .5))
        w /= w.sum()
    prediction = candidate.validation_predictor(val["x"])
    best, keep = float("inf"), None
    best_epoch = 0
    for epoch in range(1, opts["epochs"] + 1):
        ix = rng.choice(len(w), len(w), p=w) if w is not None else slice(None)
        model.fit(tr["x"][ix], target[ix], 1)
        pred = prediction()
        per = [np.sqrt(np.mean((pred[val["groups"] == g] - val["y"][val["groups"] == g]) ** 2))
               for g in np.unique(val["groups"])]
        score = float(np.sqrt(np.mean(np.square(per))))
        if score < best:
            best, keep = score, copy.deepcopy(model)
            best_epoch = epoch
        if epoch - best_epoch >= 4:  # same stale rule as continue_parent
            break
    restart = opts.get("restart")
    if restart and eps and power == 0:
        # Phase two of the production plan: minutes again, log-scale statistics kept.
        if restart.get("from") == "best":
            candidate = T(copy.deepcopy(keep), candidate.curve, candidate.stages)
            model = candidate.parent
            prediction = candidate.validation_predictor(val["x"])
        model.meta.update(learning_rate=restart["lr"], rul_aux_weight=restart["weight"], rul_log_eps=None)
        phase_target = tr["y"]
        if opts.get("distill") and opts.get("distill_weight", 0.):
            teacher = parent.predict(tr["x"])
            aux_w = float(restart["weight"])
            if candidate.curve is not None:
                curve_pred = candidate.curve.predict(tr["x"])
            else:
                curve_pred = np.full(len(tr["y"]), float(parent.meta.get("rul_prior", 0.)))
            if aux_w < 1.:
                net_target = (teacher - aux_w * curve_pred) / (1. - aux_w)
            else:
                net_target = teacher
            teacher_mask = teacher > float(opts.get("distill_threshold", 1200.))
            lam = float(opts.get("distill_weight", 0.))
            phase_target = np.where(teacher_mask,
                                    (1. - lam) * tr["y"] + lam * np.clip(net_target, 0., 6000.),
                                    tr["y"])
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), model.meta["steps"]]))
        phase_best, best_epoch = float("inf"), 0
        for epoch in range(1, restart["epochs"] + 1):
            ix = rng.choice(len(w), len(w), p=w) if w is not None else slice(None)
            model.fit(tr["x"][ix], phase_target[ix], 1)
            pred = prediction()
            per = [np.sqrt(np.mean((pred[val["groups"] == g] - val["y"][val["groups"] == g]) ** 2))
                   for g in np.unique(val["groups"])]
            score = float(np.sqrt(np.mean(np.square(per))))
            if score < phase_best:
                phase_best, best_epoch = score, epoch
            if score < best:
                best, keep = score, copy.deepcopy(model)
            if epoch - best_epoch >= 4:
                break
    out = T(keep, candidate.curve, candidate.stages)
    out.eps, out.power = float(eps or 0.), power
    return out


def subset(tr, mask):
    return dict(x=tr["x"][mask], y=tr["y"][mask], ids=[i for i, m in zip(tr["ids"], mask) if m],
                groups=tr["groups"][mask], paths=tr["paths"], sha256=tr["sha256"])


def folds_of(tr, val):
    """(name, training rows, evaluation rows): the real slice first, then leave-one-bearing-out."""
    out = [("val", tr, val)]
    for g in np.unique(tr["groups"]):
        held = tr["groups"] == g
        out.append((str(g), subset(tr, ~held), subset(tr, held)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--ckpt", default=DATA + "/checkpoint.npz")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--json", default="")
    ap.add_argument("--chains", default="", help="comma list name=app_dir; each app's ten-round chain is added as a row")
    ap.add_argument("--grid", default="", help="replace the candidate list: name:eps:power:lr:epochs;...")
    ap.add_argument("--stack", default="", help="train every candidate on top of this base (name:eps:power:lr:epochs:weight), like round 2 of the chain")
    ap.add_argument("--long-life", type=float, default=600., help="bearings living longer than this count as long")
    ap.add_argument("--balance-power", type=float, default=.5, help="sampler weight = 1/count**power (0.5 = sqrt, 1 = per-bearing)")
    ap.add_argument("--distill-threshold", type=float, default=1200., help="teacher RUL above which phase two distills the parent")
    ap.add_argument("--distill-weight", type=float, default=0., help="blend weight towards the parent-derived network target (0 disables)")
    args = ap.parse_args()

    SHARED["balance_power"] = args.balance_power
    SHARED["distill"] = args.distill_weight > 0
    SHARED["distill_threshold"] = args.distill_threshold
    SHARED["distill_weight"] = args.distill_weight
    mod = E.load_module(args.app)
    sys.path.insert(0, str(Path(args.app).resolve()))
    rul = mod
    rul["prepare"] = __import__("baselines.rul", fromlist=["prepare"]).prepare
    model, data = E.load_data(mod, args.data, args.ckpt)
    tr, val = data["train"], data["validation"]
    parent = mod["Predictor"](model)
    T = predictor_class(mod["Predictor"])
    seeds = list(range(args.seeds))
    global CANDIDATES, BLENDS
    if args.grid:
        CANDIDATES, BLENDS = {}, {}
        for item in args.grid.split(";"):
            fields = item.split(":")
            name, eps, power, lr, epochs = fields[:5]
            CANDIDATES[name] = dict(eps=None if eps == "lin" else float(eps), power=float(power), lr=float(lr), epochs=int(epochs))
            if len(fields) > 5:
                CANDIDATES[name]["weight"] = float(fields[5])
            if len(fields) > 6:
                CANDIDATES[name]["norm"] = fields[6]  # "keep": leave target_mean/scale untouched (the reuse branch)
            if len(fields) > 7 and fields[7] != "-":
                # restart as lr,epochs,weight[,from]; e.g. 0.0005,8,0.5,best
                f = fields[7].split(",")
                CANDIDATES[name]["restart"] = dict(lr=float(f[0]), epochs=int(f[1]), weight=float(f[2]),
                                                   **(dict(**{"from": f[3]}) if len(f) > 3 else {}))
    stack = None
    if args.stack:
        n, eps, power, lr, epochs, weight = args.stack.split(":")
        stack = dict(eps=None if eps == "lin" else float(eps), power=float(power), lr=float(lr), epochs=int(epochs), weight=float(weight))
    if not "linear" in CANDIDATES:  # rows[1] is the linear reference in the gain columns
        CANDIDATES = {"linear": dict(eps=None, power=1., **{k: SHARED[k] for k in ("lr", "epochs")}), **CANDIDATES}

    # sq[name][fold][bearing][seed] = mean squared error over that bearing's rows
    sq, bias = {}, {}
    # A chain is deterministic and lives in its own tree: run it in a subprocess.
    chains = [c.split("=", 1) for c in args.chains.split(",") if c]
    work = Path(tempfile.mkdtemp(prefix="b-target-"))

    def add(name, fold, ev, pred, seed):
        d = sq.setdefault(name, {}).setdefault(fold, {})
        for g in np.unique(ev["groups"]):
            m = ev["groups"] == g
            d.setdefault(str(g), {})[seed] = float(np.mean((pred[m] - ev["y"][m]) ** 2))
            bias.setdefault(name, {}).setdefault(fold, {}).setdefault(str(g), {})[seed] = float(np.mean(pred[m] - ev["y"][m]))

    for fold, train_rows, ev in folds_of(tr, val):
        add("parent", fold, ev, parent.predict(ev["x"]), 0)
        trained = {}
        base = [train(T, rul, parent, train_rows, val, dict(SHARED, **stack), s) for s in seeds] if stack else None
        for name, opts in CANDIDATES.items():
            if base is None:
                trained[name] = [train(T, rul, parent, train_rows, val, dict(SHARED, **opts), s) for s in seeds]
            else:
                trained[name] = [train(T, rul, b, train_rows, val, dict(SHARED, **opts), s) for s, b in zip(seeds, base)]
            for s, c in zip(seeds, trained[name]):
                add(name, fold, ev, c.predict(ev["x"]), s)
        for name, (a, b) in BLENDS.items():
            for s, ca, cb in zip(seeds, trained[a], trained[b]):
                add(name, fold, ev, .5 * (ca.predict(ev["x"]) + cb.predict(ev["x"])), s)
        if chains:
            path = work / f"{fold}.npz"
            np.savez(path, train_x=train_rows["x"], train_y=train_rows["y"],
                     train_ids=np.array(train_rows["ids"], dtype=object), train_groups=train_rows["groups"],
                     train_sha256=train_rows["sha256"], train_paths=np.array(train_rows["paths"], dtype=object),
                     val_x=val["x"], val_y=val["y"], val_paths=np.array(val["paths"], dtype=object),
                     val_ids=np.array(val["ids"], dtype=object), val_groups=val["groups"], val_sha256=val["sha256"],
                     ev_x=ev["x"], ev_groups=ev["groups"])
            for name, app in chains:
                out = work / f"{fold}-{name}.npz"
                run = subprocess.run([sys.executable, str(Path(__file__).with_name("b_chain_pred.py")), app,
                                      str(path), str(out)], capture_output=True, text=True)
                if run.returncode:
                    raise RuntimeError(f"chain {name} on fold {fold} failed:\n{run.stderr[-1500:]}")
                add(name, fold, ev, np.load(out)["pred"], 0)

    val_bearings = [str(g) for g in np.unique(val["groups"])]
    lobo_bearings = [str(g) for g in np.unique(tr["groups"])]
    life = {str(g): float(val["y"][val["groups"] == g].max()) for g in np.unique(val["groups"])}
    life.update({str(g): float(tr["y"][tr["groups"] == g].max()) for g in np.unique(tr["groups"])})
    # XJTU-SY holds five bearings per condition; the public twelve are the first four, so the
    # hidden three are the fifth of each (52 / 339 / 114 minutes).  Score the unseen bearings
    # that live as long as those.
    short = [b for b in val_bearings + lobo_bearings if life[b] <= args.long_life]
    rmse = {n: {f: {b: float(np.sqrt(np.mean(list(v.values())))) for b, v in fb.items()}
                for f, fb in fd.items()} for n, fd in sq.items()}
    val_n = {b: int((val["groups"] == b).sum()) for b in val_bearings}

    def fold_of(n, b):
        return "val" if b in val_bearings else b

    def agg(n):
        if n == "parent":
            return mod["metrics"](parent.predict(val["x"]), val["y"])["rmse"]
        mse = sum(rmse[n]["val"][b] ** 2 * val_n[b] for b in val_bearings) / sum(val_n.values())
        return float(np.sqrt(mse))

    def bal(n, bearings):
        return float(np.sqrt(np.mean([rmse[n][fold_of(n, b)][b] ** 2 for b in bearings])))

    rows = []
    for n in ["parent"] + list(CANDIDATES) + list(BLENDS) + [c[0] for c in chains]:
        r = dict(candidate=n, val_aggregate=agg(n), val_balanced=bal(n, val_bearings),
                 lobo_balanced=bal(n, lobo_bearings), unseen12=bal(n, val_bearings + lobo_bearings),
                 short_unseen=bal(n, short), long_unseen=bal(n, [b for b in val_bearings + lobo_bearings if b not in short]),
                 per_bearing={b: rmse[n][fold_of(n, b)][b] for b in val_bearings + lobo_bearings},
                 per_bearing_bias={b: float(np.mean(list(bias[n][fold_of(n, b)][b].values())))
                                   for b in val_bearings + lobo_bearings})
        rows.append(r)

    def gain(r, ref, b):
        return 1 - r["per_bearing"][b] / ref["per_bearing"][b]
    for r in rows:
        p, lin = rows[0], rows[1]
        r["wins_vs_parent"] = sum(gain(r, p, b) > 0 for b in p["per_bearing"])
        r["wins_vs_linear"] = sum(gain(r, lin, b) > 0 for b in lin["per_bearing"])
        r["short_wins_vs_parent"] = sum(gain(r, p, b) > 0 for b in short)
        r["short_worst_vs_parent"] = float(min(gain(r, p, b) for b in short))
        r["worst_vs_linear"] = min(gain(r, lin, b) for b in lin["per_bearing"])
        r["mean_gain_vs_linear"] = float(np.mean([gain(r, lin, b) for b in lin["per_bearing"]]))

    head = (f"{'候选':<18}{'val聚合':>9}{'val等权':>9}{'短寿命未见':>12}{'长寿命未见':>12}{'LOBO等权':>10}"
            f"{'胜父':>6}{'短根胜父':>10}{'短根最差':>10}")
    print(f"种子 {seeds}；短寿命未见 = {len(short)} 根（寿命 ≤ {args.long_life} 分钟）：{' '.join(short)}")
    print(head)
    for r in rows:
        print(f"{r['candidate']:<18}{r['val_aggregate']:>9.1f}{r['val_balanced']:>9.1f}{r['short_unseen']:>12.1f}"
              f"{r['long_unseen']:>12.1f}{r['lobo_balanced']:>10.1f}{r['wins_vs_parent']:>4}/12"
              f"{r['short_wins_vs_parent']:>6}/{len(short)}{100 * r['short_worst_vs_parent']:>9.1f}%")
    bearings = val_bearings + lobo_bearings
    for title, key in (("逐根 RMSE", "per_bearing"), ("逐根偏差（预测 − 真值）", "per_bearing_bias")):
        print(f"\n{title}（前 3 列为验证集轴承，其后为训练集留一；括号内为该轴承寿命）：")
        print(f"{'候选':<18}" + "".join(f"{b.replace('Bearing', '') + '(' + str(int(life[b])) + ')':>11}" for b in bearings))
        for r in rows:
            print(f"{r['candidate']:<18}" + "".join(f"{r[key][b]:>11.1f}" for b in bearings))
    if args.json:
        Path(args.json).write_text(json.dumps(dict(seeds=seeds, shared=SHARED, candidates=CANDIDATES,
                                                   blends=BLENDS, chains=args.chains, long_life=args.long_life,
                                                   life=life, short=short, rows=rows), ensure_ascii=False, indent=1))
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
