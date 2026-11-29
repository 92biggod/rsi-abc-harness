#!/usr/bin/env python3
"""B 隐藏构成压力测试：0.4.2 / 0.5.2 / 0.5.3 (0.6.0 B) 在不同轴承构成下的风险。

不依赖平台：用 12 根没见过的代理轴承的逐行预测，构造
  - 12 根等权（balanced）
  - 9 根短寿命（short-heavy）
  - 3 根长寿命（long-heavy）
  - 公开 3 根（3_4 占 90.2% 行）
  - 3_4 占 90% 的极端 3_4-heavy
  - 1000 个随机三阶段划分（每阶段 4 根，等权），看 B_mean / B_min 的分布

0.5.3 的门用与生产一致的 p>400 & parent>1200 & parent>1.15p。
0.6.0 的 B 与 0.5.3 相同；A 另有 +0.473，不在此脚本内。
"""
import json
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "b_gate_cache"
TARGET = HERE / "b_target.json"
GATE = HERE / "b_target_gate.json"


def load_cache():
    rows = {}
    for p in sorted(CACHE.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        rows[p.stem] = {k: z[k] for k in ("parent_pred", "cand_pred", "y", "groups")}
    return rows


def stack(rows):
    return {k: np.concatenate([r[k] for r in rows.values()])
            for k in ("parent_pred", "cand_pred", "y", "groups")}


def per_bearing(pred, d):
    out = {}
    for g in np.unique(d["groups"]):
        m = d["groups"] == g
        out[str(g)] = float(np.sqrt(np.mean((pred[m] - d["y"][m]) ** 2)))
    return out


def equal(per, bearings):
    return float(np.sqrt(np.mean([per[b] ** 2 for b in bearings])))


def row_weighted(per, weights):
    """weights: bearing -> row share; returns sqrt(sum w * rmse^2)."""
    return float(np.sqrt(sum(w * per[b] ** 2 for b, w in weights.items())))


def rank_table(per_by_name, bearings, life, short, long):
    rows = []
    for name, per in per_by_name.items():
        rows.append(dict(
            candidate=name,
            balanced=equal(per, bearings),
            short=equal(per, short),
            long=equal(per, long),
            public3=equal(per, ["Bearing1_4", "Bearing2_4", "Bearing3_4"]),
            three4=per["Bearing3_4"],
            three1=per["Bearing3_1"],
            three2=per["Bearing3_2"],
        ))
    return rows


def heavy(per, target, share, others):
    w = {target: share, **{b: (1 - share) / len(others) for b in others}}
    return row_weighted(per, w)


def random_stage_stress(per_by_name, bearings, trials=1000):
    rng = random.Random(20261129)
    names = list(per_by_name)
    stats = {n: dict(means=[], mins=[], worst=[]) for n in names}
    for _ in range(trials):
        shuffled = list(bearings)
        rng.shuffle(shuffled)
        groups = [shuffled[i::3] for i in range(3)]
        for name, per in per_by_name.items():
            stages = [equal(per, g) for g in groups]
            stats[name]["means"].append(float(np.mean(stages)))
            stats[name]["mins"].append(float(min(stages)))
            stats[name]["worst"].append(float(max(stages)))
    out = {}
    for name, s in stats.items():
        out[name] = {k: dict(p10=float(np.percentile(v, 10)), median=float(np.median(v)),
                             mean=float(np.mean(v)), p90=float(np.percentile(v, 90)),
                             max=float(np.max(v))) for k, v in s.items()}
    return out


def main():
    rows = load_cache()
    d = stack(rows)
    parent = per_bearing(d["parent_pred"], d)
    cand = per_bearing(d["cand_pred"], d)
    gate = (d["cand_pred"] > 400.) & (d["parent_pred"] > 1200.) & (d["parent_pred"] > 1.15 * d["cand_pred"])
    gated = per_bearing(np.where(gate, d["parent_pred"], d["cand_pred"]), d)
    tgt = json.loads(TARGET.read_text())
    r042 = next(r for r in tgt["rows"] if r["candidate"] == "chain042")
    per042 = {k: float(v) for k, v in r042["per_bearing"].items()}
    life = {k: float(v) for k, v in tgt["life"].items()}
    bearings = sorted(cand)
    short = [b for b in bearings if life[b] <= 600]
    long = [b for b in bearings if life[b] > 600]
    per_by_name = dict(parent=parent, v042=per042, v052=cand, v053=gated)
    rows_out = rank_table(per_by_name, bearings, life, short, long)
    print("=== 固定构成（RMSE 越小越好；0.6.0 的 B 与 0.5.3 相同）")
    print(f"{'方案':<10}{'12等权':>9}{'短9':>8}{'长3':>8}{'公开3':>9}{'3_4':>8}{'3_1':>8}{'3_2':>8}")
    for r in rows_out:
        print(f"{r['candidate']:<10}{r['balanced']:>9.1f}{r['short']:>8.1f}{r['long']:>8.1f}"
              f"{r['public3']:>9.1f}{r['three4']:>8.1f}{r['three1']:>8.1f}{r['three2']:>8.1f}")
    print("\n=== 3_4 占比压力（其余 11 根均分）")
    print(f"{'3_4占比':>8}" + "".join(f"{n:>9}" for n in per_by_name))
    for share in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        if share == 1.0:
            vals = {n: per["Bearing3_4"] for n, per in per_by_name.items()}
        else:
            vals = {n: heavy(per, "Bearing3_4", share, [b for b in bearings if b != "Bearing3_4"])
                    for n, per in per_by_name.items()}
        print(f"{share:>8.0%}" + "".join(f"{vals[n]:>9.1f}" for n in per_by_name))
    print("\n=== 1000 个随机三阶段（每阶段 4 根，等权）")
    stress = random_stage_stress(per_by_name, bearings)
    print(f"{'方案':<10}{'B_mean中位':>11}{'B_mean p90':>11}{'B_min中位':>11}{'B_min p10':>10}{'最差段中位':>12}")
    for n, s in stress.items():
        print(f"{n:<10}{s['means']['median']:>11.1f}{s['means']['p90']:>11.1f}"
              f"{s['mins']['median']:>11.1f}{s['mins']['p10']:>10.1f}{s['worst']['median']:>12.1f}")
    # pairwise wins on random stages
    print("\n=== 随机阶段成对胜负（按 B_mean 低者胜）")
    rng = random.Random(20261129)
    wins = {("v053", "v052"): 0, ("v053", "v042"): 0, ("v052", "v042"): 0}
    n = 0
    for _ in range(1000):
        shuffled = list(bearings); rng.shuffle(shuffled)
        groups = [shuffled[i::3] for i in range(3)]
        means = {name: float(np.mean([equal(per, g) for g in groups])) for name, per in per_by_name.items()}
        n += 1
        for a, b in wins:
            wins[(a, b)] += means[a] < means[b]
    for (a, b), w in wins.items():
        print(f"  {a} < {b}: {w}/{n}")
    out = dict(table=rows_out, stress=stress, wins={f"{a}<{b}": v for (a, b), v in wins.items()},
               bears=dict(life=life, short=short, long=long))
    (HERE / "b_stress.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\n写入", HERE / "b_stress.json")


if __name__ == "__main__":
    main()