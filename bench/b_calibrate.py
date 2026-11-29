#!/usr/bin/env python3
"""Post-hoc high-RUL calibration on the 12 unseen proxy bearings.

For each held-out bearing, fit a calibration on the other 11 bearings' rows
with candidate prediction > T, then apply it to the held-out bearing.  This is
a leave-one-bearing-out test of a single-model alternative to the parent gate.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / "b_gate_cache"


def load():
    rows = {}
    for p in sorted(CACHE.glob("*.npz")):
        z = np.load(p, allow_pickle=True)
        rows[p.stem] = {k: z[k] for k in ("parent_pred", "cand_pred", "y", "groups")}
    return rows


def stack(rows):
    return {k: np.concatenate([r[k] for r in rows.values()])
            for k in ("parent_pred", "cand_pred", "y", "groups")}


def rmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def apply_calib(p, mode, c):
    if mode == "offset":
        return p + c
    if mode == "scale":
        return p * c
    if mode == "linear":
        return c[0] + c[1] * p
    raise ValueError(mode)


def fit(p, y, mode):
    if mode == "offset":
        return float(np.mean(y - p))
    if mode == "scale":
        return float(np.dot(p, y) / max(np.dot(p, p), 1e-9))
    if mode == "linear":
        return tuple(float(v) for v in np.polyfit(p, y, 1))
    raise ValueError(mode)


def main():
    rows = load()
    d = stack(rows)
    bearings = sorted(set(str(g) for g in d["groups"]))
    life = {str(g): float(d["y"][d["groups"] == g].max()) for g in np.unique(d["groups"])}
    short = [b for b in bearings if life[b] <= 600]
    long = [b for b in bearings if life[b] > 600]
    base = {b: rmse(d["cand_pred"][d["groups"] == b], d["y"][d["groups"] == b]) for b in bearings}
    print("base 12", round(float(np.sqrt(np.mean([base[b] ** 2 for b in bearings]))), 1),
          "short", round(float(np.sqrt(np.mean([base[b] ** 2 for b in short]))), 1),
          "long", round(float(np.sqrt(np.mean([base[b] ** 2 for b in long]))), 1))
    results = []
    for mode in ("offset", "scale", "linear"):
        for T in (800, 1000, 1200, 1500):
            per = {}
            for b in bearings:
                fit_rows = [x for x in bearings if x != b]
                fit_mask = np.isin(d["groups"], fit_rows) & (d["cand_pred"] > T)
                if fit_mask.sum() < 8:
                    c = 0.0 if mode != "linear" else (0.0, 1.0)
                else:
                    c = fit(d["cand_pred"][fit_mask], d["y"][fit_mask], mode)
                m = d["groups"] == b
                p = d["cand_pred"][m].copy()
                high = p > T
                p[high] = apply_calib(p[high], mode, c)
                p = np.maximum(0.0, p)
                per[b] = rmse(p, d["y"][m])
            bal = float(np.sqrt(np.mean([per[b] ** 2 for b in bearings])))
            sh = float(np.sqrt(np.mean([per[b] ** 2 for b in short])))
            lo = float(np.sqrt(np.mean([per[b] ** 2 for b in long])))
            results.append(dict(mode=mode, threshold=T, balanced=bal, short=sh, long=lo,
                                per_bearing={b: per[b] for b in bearings}))
    results.sort(key=lambda r: r["balanced"])
    print(f"{'mode':<8}{'T':>6}{'12等权':>9}{'短9':>8}{'长3':>8}")
    for r in results[:12]:
        print(f"{r['mode']:<8}{r['threshold']:>6}{r['balanced']:>9.1f}{r['short']:>8.1f}{r['long']:>8.1f}")
    (HERE / "b_calibrate.json").write_text(json.dumps(dict(life=life, results=results), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
