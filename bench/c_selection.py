"""Measure how much of the ten-round B gain is selection bias.

The chain in `bench/b_rounds.py` scores every candidate on the same 1,679
validation rows and adopts whatever lowers that number. Ten rounds of that is a
hill-climb on one sample, so the reported 488.7 -> 415.7 is an in-sample figure.

This bench puts two referees in front of it:

  C1 leave-one-bearing-out   replay the chain with 2 of the 3 validation
                             bearings visible, then read the score on the third.
  C4 split-half replay       rows split 50/50 inside every bearing; adopt on the
                             first half, read the score on the second.

and two probes on the candidate menu itself:

  C2 winner's curse          candidates are fixed, so resampling rows only
                             changes the score. Pick on half, read on the other.
  C3 effective trials        the eight plans fail on the same rows, so eight
                             candidates are worth fewer than eight independent
                             draws. Participation ratio of the error matrix.

Usage:
    python3 bench/c_selection.py --app app/b --reps 200
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def bootstrap(app, data_dir, ckpt):
    sys.path.insert(0, str(Path(app).resolve()))
    import contest_submission as submission
    from baselines.data import read_dataset
    from baselines.input_vector import vectorizer
    from baselines.model import Model
    from baselines.rul import grouped_ids, metrics, Predictor, continue_parent

    model = Model.load(ckpt)
    enc = vectorizer(model.meta["paths"])
    data = {}
    for split in ("train", "validation"):
        d = read_dataset(str(Path(data_dir) / "public" / f"{split}.jsonl"), "regression",
                         expected_paths=model.meta["paths"], encode_inputs=enc)
        d["groups"] = grouped_ids(d)
        data[split] = d
    return dict(sub=submission, metrics=metrics, Predictor=Predictor,
                continue_parent=continue_parent, grouped_ids=grouped_ids,
                model=model, train=data["train"], val=data["validation"])


def take(val, mask):
    """Slice every per-row array in a dataset dict, then re-derive the groups."""
    out = {}
    for key, value in val.items():
        if isinstance(value, np.ndarray) and len(value) == len(mask):
            out[key] = value[mask]
        elif isinstance(value, (list, tuple)) and len(value) == len(mask) and not isinstance(value[0], (int, float)):
            out[key] = [v for v, keep in zip(value, mask) if keep]
        else:
            out[key] = value
    out["groups"] = take.grouper(out) if getattr(take, "grouper", None) else None
    return out


def aggregate(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def menu_options(sub, count, history_unused=None):
    """Same ordering rule as the live `train()` menu."""
    options = [p for p in sub.PLANS if p not in ("vibration20", "vibration95")]
    first = "vibration20" if "vibration20" in sub.PLANS else "vibration95"
    if count >= 7:
        options.insert(1, first)  # same slot as contest_submission.train()
    else:
        options.insert(0, "curve95" if count == 0 else "curve20")
        options = [p for p in options if p != first]
    return options


def balanced(pred, y, groups):
    per = [aggregate(pred[groups == b], y[groups == b]) for b in np.unique(groups)]
    return float(np.sqrt(np.mean(np.square(per))))


def replay(env, parent, sel, rounds, adopt_on="aggregate"):
    """Ten-round chain with every decision taken on `sel` only."""
    sub, metrics = env["sub"], env["metrics"]
    continue_parent, grouped_ids = env["continue_parent"], env["grouped_ids"]
    tr = env["train"]
    count = len(np.unique(tr["groups"])) if tr["groups"] is not None else 0
    options = menu_options(sub, count)
    hashes = {"train": tr["sha256"], "validation": sel["sha256"]}
    y = sel["y"]
    groups = grouped_ids(sel)
    parent_id = "round-00-parent"
    history, rows = [], []
    for index in range(1, rounds + 1):
        choices = sub.available_plans(history, parent_id, hashes, options)
        name = choices[0] if choices else "hold"
        before = parent.predict(sel["x"])
        before_agg = aggregate(before, y)
        before_bal = balanced(before, y, groups)
        if name == "hold":
            rows.append(dict(round=index, plan="hold", adopt=False, aggregate=before_agg))
            continue
        opts = sub.effective_options(name, history, parent_id, hashes)
        candidate, trace = continue_parent(parent, tr, sel, opts)
        guard = sub.group_guard(sel, tr["groups"], before, candidate)
        after = candidate.predict(sel["x"])
        after_agg = aggregate(after, y)
        after_bal = balanced(after, y, groups)
        key_before = before_agg if adopt_on == "aggregate" else before_bal
        key_after = after_agg if adopt_on == "aggregate" else after_bal
        adopt = key_after < key_before and guard["passed"]
        rows.append(dict(round=index, plan=name, adopt=bool(adopt), aggregate=after_agg,
                         balanced=after_bal, parent_aggregate=before_agg,
                         guard=bool(guard.get("passed")),
                         guard_detail={k: guard.get(k) for k in
                                       ("balanced_gain", "worst_bearing_gain")}))
        history.append({"selected_artifact_id": parent_id,
                        "configuration": {"plan": name, "hashes": hashes, "parent": parent_id,
                                          "adopt": bool(adopt), "parent_rmse": before_agg,
                                          "host_candidate_rmse": after_agg}})
        if adopt:
            parent, parent_id = candidate, f"round-{index:02d}-{name}"
    return parent, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--data", default="/tmp/abcx/B/数据/x")
    ap.add_argument("--ckpt", default="/tmp/abcx/B/数据/x/checkpoint.npz")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--c5", type=int, default=60, help="均权构成重放次数")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adopt", default="aggregate", choices=("aggregate", "balanced"),
                    help="判定采纳用哪个口径：聚合（现状）或按轴承等权")
    ap.add_argument("--json", default="bench/c_selection.json")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    env = bootstrap(args.app, args.data, args.ckpt)
    sub, metrics = env["sub"], env["metrics"]
    tr, val = env["train"], env["val"]
    take.grouper = env["grouped_ids"]
    parent = env["Predictor"](env["model"])
    y, groups = val["y"], val["groups"]
    names = list(np.unique(groups))
    print(f"验证集 {len(y)} 行 / {len(names)} 根轴承   方案 {len(sub.PLANS)} 个\n")

    # ---- candidate set: predictions are fixed, only the score changes ----
    base = parent.predict(val["x"])
    preds = {"parent": base}
    for name in sub.PLANS:
        cand, _ = env["continue_parent"](parent, tr, val, sub.PLANS[name])
        preds[name] = cand.predict(val["x"])
    keys = list(preds)
    scores = {k: aggregate(preds[k], y) for k in keys}
    print("全验证集（样本内）")
    for k in keys:
        per = [aggregate(preds[k][groups == b], y[groups == b]) for b in names]
        print(f"  {k:12s} 聚合 {scores[k]:7.1f}  等权 "
              f"{np.sqrt(np.mean(np.square(per))):7.1f}  逐根 {' '.join(f'{v:.0f}' for v in per)}")

    # ---- C3 effective number of trials ----
    # The score is a mean of squared errors, so what decides how independent two
    # candidates are is the correlation of their squared-error vectors, not of
    # their signed errors (which share the huge common bias).
    signed = np.stack([preds[k] - y for k in keys if k != "parent"])
    corr = np.corrcoef(signed ** 2)
    lam = np.clip(np.linalg.eigvalsh(corr), 1e-12, None)
    n_eff = float(lam.sum() ** 2 / np.sum(lam ** 2))
    off = corr[np.triu_indices_from(corr, 1)]
    signed_off = np.corrcoef(signed)[np.triu_indices_from(corr, 1)]
    print(f"\nC3 候选误差相关（平方误差）：均值 {off.mean():.3f}  最小 {off.min():.3f}  "
          f"→ 有效试验数 N_eff {n_eff:.2f} / {len(keys) - 1}")
    print(f"   （带符号误差的平均相关 {signed_off.mean():.3f}，反映共同偏置）")

    # ---- C2 winner's curse, split-half over rows within each bearing ----
    def split_half():
        pick = np.zeros(len(y), bool)
        for b in names:
            idx = np.flatnonzero(groups == b)
            idx = rng.permutation(idx)
            pick[idx[:len(idx) // 2]] = True
        return pick, ~pick

    def best_on(mask):
        return min(keys, key=lambda k: aggregate(preds[k][mask], y[mask]))

    ins, outs, chosen = [], [], []
    for _ in range(args.reps):
        sel_m, ev_m = split_half()
        k = best_on(sel_m)
        chosen.append(k)
        ins.append(aggregate(preds[k][sel_m], y[sel_m]))
        outs.append(aggregate(preds[k][ev_m], y[ev_m]))
    pick_counts = {k: chosen.count(k) / args.reps for k in keys if chosen.count(k)}
    c2 = dict(in_sample=float(np.mean(ins)), out_of_sample=float(np.mean(outs)))
    # honest baseline: parent scored on the same eval halves
    base_out = []
    for _ in range(args.reps):
        _, ev_m = split_half()
        base_out.append(aggregate(preds["parent"][ev_m], y[ev_m]))
    c2["parent_out_of_sample"] = float(np.mean(base_out))
    c2["optimism"] = c2["in_sample"] - c2["out_of_sample"]
    c2["out_improvement_pct"] = float(100 * (1 - c2["out_of_sample"] / c2["parent_out_of_sample"]))
    c2["pick_rate"] = pick_counts
    print(f"\nC2 单轮挑方案（{args.reps} 次对半抽样）")
    print(f"  选中方案样本内 {c2['in_sample']:.1f}  折外 {c2['out_of_sample']:.1f}  "
          f"乐观偏差 {c2['optimism']:+.1f}")
    print(f"  父模型折外 {c2['parent_out_of_sample']:.1f} → 折外增益 {c2['out_improvement_pct']:+.1f}%")
    print(f"  选中频次 {json.dumps({k: round(v, 2) for k, v in pick_counts.items()}, ensure_ascii=False)}")

    # ---- C1 leave-one-bearing-out replay ----
    c1 = []
    for held in names:
        sel = take(val, groups != held)
        ev = take(val, groups == held)
        final, rows = replay(env, parent, sel, args.rounds, args.adopt)
        sel_score = aggregate(final.predict(sel["x"]), sel["y"])
        ev_score = aggregate(final.predict(ev["x"]), ev["y"])
        base_ev = aggregate(base[groups == held], ev["y"])
        adopted = [r["plan"] for r in rows if r.get("adopt")]
        c1.append(dict(held=str(held), n=int((groups == held).sum()),
                       adopted=adopted, selection_score=sel_score,
                       heldout_score=ev_score, parent_heldout=base_ev,
                       gain_pct=100 * (1 - ev_score / base_ev)))
        print(f"\nC1 留出 {held}（{int((groups == held).sum())} 行，采纳 {adopted or '无'}）"
              f"  选择集 {sel_score:.1f}  折外 {ev_score:.1f}  "
              f"父 {base_ev:.1f}  {c1[-1]['gain_pct']:+.1f}%")

    # ---- C4 split-half chain replay ----
    reps, gains, finals = [], [], []
    for _ in range(args.reps):
        sel_m, ev_m = split_half()
        sel, ev = take(val, sel_m), take(val, ev_m)
        final, rows = replay(env, parent, sel, args.rounds, args.adopt)
        s_in = aggregate(final.predict(sel["x"]), sel["y"])
        s_out = aggregate(final.predict(ev["x"]), ev["y"])
        p_out = aggregate(base[ev_m], ev["y"])
        c4_rows = rows
        reps.append(dict(in_sample=s_in, out_of_sample=s_out, parent_out=p_out,
                         adopted=[r["plan"] for r in rows if r.get("adopt")]))
        gains.append(100 * (1 - s_out / p_out))
        finals.append(reps[-1]["adopted"][-1] if reps[-1]["adopted"] else "parent")
    gains = np.array(gains)
    print(f"\nC4 十轮链条对半重放（{args.reps} 次）")
    print(f"  样本内均值 {np.mean([r['in_sample'] for r in reps]):.1f}  "
          f"折外均值 {np.mean([r['out_of_sample'] for r in reps]):.1f}  "
          f"父 {np.mean([r['parent_out'] for r in reps]):.1f}")
    print(f"  折外增益 % : 均值 {gains.mean():+.1f}  中位 {np.median(gains):+.1f}  "
          f"p10 {np.percentile(gains, 10):+.1f}  p90 {np.percentile(gains, 90):+.1f}  "
          f"为正的比例 {100 * np.mean(gains > 0):.0f}%")
    tail = {}
    for name in finals:
        tail[name] = tail.get(name, 0) + 1
    print(f"  最终采纳者 {json.dumps({k: round(v / args.reps, 2) for k, v in sorted(tail.items(), key=lambda kv: -kv[1])}, ensure_ascii=False)}")
    zero = sum(1 for r in reps if not r["adopted"])
    print(f"  一轮都没采纳的比例 {100 * zero / args.reps:.0f}%")

    # ---- C5 balanced-composition replay ----
    # LOBO shrinks the judging set tenfold, which confounds "wrong bearings" with
    # "too few rows". This keeps row counts comparable but makes each bearing
    # contribute `small` rows, so the 90%-of-rows bearing cannot drive decisions.
    small = min(int((groups == b).sum()) for b in names)
    parent_bal = balanced(base, y, groups)
    g5_agg, g5_bal, f5 = [], [], []
    for _ in range(args.c5):
        mask = np.zeros(len(y), bool)
        for b in names:
            idx = rng.permutation(np.flatnonzero(groups == b))[:small]
            mask[idx] = True
        sel = take(val, mask)
        final, rows = replay(env, parent, sel, args.rounds, args.adopt)
        pred = final.predict(val["x"])
        g5_agg.append(100 * (1 - aggregate(pred, y) / scores["parent"]))
        g5_bal.append(100 * (1 - balanced(pred, y, groups) / parent_bal))
        adopted = [r["plan"] for r in rows if r.get("adopt")]
        f5.append(adopted[-1] if adopted else "parent")
    g5_agg, g5_bal = np.array(g5_agg), np.array(g5_bal)
    print(f"\nC5 均权构成重放（{args.c5} 次，每根截到 {small} 行后重放，在全验证集上计分）")
    print(f"  全验证集聚合增益 %: 均值 {g5_agg.mean():+.1f}  中位 {np.median(g5_agg):+.1f}  "
          f"p10 {np.percentile(g5_agg, 10):+.1f}  p90 {np.percentile(g5_agg, 90):+.1f}")
    print(f"  全验证集等权增益 %: 均值 {g5_bal.mean():+.1f}  中位 {np.median(g5_bal):+.1f}  "
          f"p10 {np.percentile(g5_bal, 10):+.1f}  p90 {np.percentile(g5_bal, 90):+.1f}  "
          f"为正 {100 * np.mean(g5_bal > 0):.0f}%")
    tail5 = {}
    for name in f5:
        tail5[name] = tail5.get(name, 0) + 1
    print(f"  最终采纳者 {json.dumps({k: round(v / args.c5, 2) for k, v in sorted(tail5.items(), key=lambda kv: -kv[1])}, ensure_ascii=False)}")

    out = dict(adopt_on=args.adopt, candidates=dict(scores=scores), c3=dict(n_eff=n_eff, corr_mean=float(off.mean()),
                                                       corr_max=float(off.max())),
               c2=c2, c1=c1,
               c5=dict(small=small, agg_mean=float(g5_agg.mean()),
                       agg_median=float(np.median(g5_agg)),
                       bal_mean=float(g5_bal.mean()), bal_median=float(np.median(g5_bal)),
                       bal_positive=float(np.mean(g5_bal > 0)),
                       final_tail={k: v / args.c5 for k, v in tail5.items()}),
               c4=dict(out_gain_mean=float(gains.mean()), out_gain_median=float(np.median(gains)),
                       p10=float(np.percentile(gains, 10)), p90=float(np.percentile(gains, 90)),
                       positive_rate=float(np.mean(gains > 0)),
                       final_tail={k: v / args.reps for k, v in tail.items()},
                       never_adopted=zero / args.reps,
                       in_sample_mean=float(np.mean([r["in_sample"] for r in reps])),
                       out_sample_mean=float(np.mean([r["out_of_sample"] for r in reps])),
                       parent_out_mean=float(np.mean([r["parent_out"] for r in reps]))))
    Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return out


if __name__ == "__main__":
    main()
