"""Parent/GBDT blend sweep with the fixed-tree head (no validation early stopping).

Produces evidence/gbdt/blend_sweep.json, which backs TRAINING-RECORD 5.1 and 5.2b.
Change the three constants below before running on another machine.
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(r'C:\Users\Lenovo\Desktop\harness')
APP = ROOT / 'rsi-abc-harness-gbdt' / 'app' / 'b'
OFF = Path(r'C:\Users\Lenovo\Downloads\cpu-b-rul-20261110-v1')
OUT = ROOT / 'rsi-abc-harness-gbdt' / 'evidence' / 'gbdt' / 'blend_sweep.json'

sys.path.insert(0, str(APP))
from baselines.data import read_dataset
from baselines.input_vector import vectorizer
from baselines.model import Model
import baselines.gbdt as G


def per_bearing(pred, y, ids):
    groups = np.array([i.split('_s')[0] for i in ids])
    out = {}
    for name in sorted(set(groups)):
        m = groups == name
        e = pred[m] - y[m]
        out[name] = round(float(np.sqrt(np.mean(e ** 2))), 2)
    e = pred - y
    return dict(pooled=round(float(np.sqrt(np.mean(e ** 2))), 2),
                macro=round(float(np.mean(list(out.values()))), 2),
                worst=round(max(out.values()), 2),
                bearings=out)


def main():
    parent = Model.load(OFF / 'checkpoint.npz')
    paths = parent.meta['paths']
    enc = vectorizer(paths)
    tr = read_dataset(OFF / 'public' / 'train.jsonl', 'regression', expected_paths=paths, encode_inputs=enc)
    val = read_dataset(OFF / 'public' / 'validation.jsonl', 'regression', expected_paths=paths, encode_inputs=enc)

    pv = parent.predict(val['x'])
    res_parent = per_bearing(pv, val['y'], val['ids'])
    print('parent', res_parent, flush=True)

    m_es = G.fit_gbdt(tr, val, early_stop=True)
    res_es = per_bearing(m_es.predict(val['x']), val['y'], val['ids'])
    print('early_stop trees=%d' % m_es.meta['tree_count'], res_es, flush=True)

    m_fx = G.fit_gbdt(tr, val, early_stop=False)
    p_fx = m_fx.predict(val['x'])
    res_fx = per_bearing(p_fx, val['y'], val['ids'])
    print('fixed      trees=%d' % m_fx.meta['tree_count'], res_fx, flush=True)

    rows = []
    for w in (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20):
        blend = np.maximum(0.0, (1 - w) * p_fx + w * pv)
        r = per_bearing(blend, val['y'], val['ids'])
        r['w'] = w
        r['delta_vs_gbdt'] = round(r['pooled'] - res_fx['pooled'], 2)
        rows.append(r)
        print(f"w={w:.2f} pooled={r['pooled']:.2f} worst={r['worst']:.2f}", flush=True)

    OUT.write_text(json.dumps(dict(
        parent=res_parent,
        gbdt_early_stop_trees=m_es.meta['tree_count'], gbdt_early_stop=res_es,
        gbdt_fixed_trees=m_fx.meta['tree_count'], gbdt_fixed=res_fx,
        sweep=rows), indent=2, ensure_ascii=False), encoding='utf-8')
    print('saved ->', OUT, flush=True)


if __name__ == '__main__':
    main()
