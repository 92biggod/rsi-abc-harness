"""Independent check of the teammate GBDT auxiliary head on the public B projection."""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(r'C:\Users\Lenovo\Desktop\harness')
APP = ROOT / 'gbdt_app' / 'app' / 'b'
OFF = Path(r'C:\Users\Lenovo\Downloads\cpu-b-rul-20261110-v1')
sys.path.insert(0, str(APP))
from baselines.data import read_dataset
from baselines.input_vector import vectorizer
from baselines.model import Model
import baselines.gbdt as G


def per_bearing(pred, y, ids, label):
    groups = np.array([i.split('_s')[0] for i in ids])
    out = {}
    for name in sorted(set(groups)):
        m = groups == name
        e = pred[m] - y[m]
        out[name] = dict(n=int(m.sum()), rmse=round(float(np.sqrt(np.mean(e ** 2))), 2),
                         mae=round(float(np.mean(abs(e))), 2), bias=round(float(np.mean(e)), 2))
    e = pred - y
    pooled = dict(n=len(y), rmse=round(float(np.sqrt(np.mean(e ** 2))), 2),
                  mae=round(float(np.mean(abs(e))), 2), bias=round(float(np.mean(e)), 2))
    print(f'== {label} ==')
    print(' pooled', pooled)
    for k, v in out.items():
        print(' ', k, v)
    return dict(pooled=pooled, bearings=out)


def main():
    parent = Model.load(OFF / 'checkpoint.npz')
    paths = parent.meta['paths']
    enc = vectorizer(paths)
    tr = read_dataset(OFF / 'public' / 'train.jsonl', 'regression', expected_paths=paths, encode_inputs=enc)
    val = read_dataset(OFF / 'public' / 'validation.jsonl', 'regression', expected_paths=paths, encode_inputs=enc)
    print('train', tr['x'].shape, 'val', val['x'].shape)

    model = G.fit_gbdt(tr, val)
    pred = model.predict(val['x'])
    report = dict(nodes=int(model.meta['node_count']), trees=int(model.meta['tree_count']),
                  params=int(model.meta['parameter_count']))
    print('model meta', report)
    res = per_bearing(pred, val['y'], val['ids'], 'as-shipped (early stop on the same validation set)')
    np.save(ROOT / 'work_b' / 'gbdt_val_preds.npy', pred)

    # Sensitivity: disable the validation-based early stopping (stop on train RMSE instead,
    # which keeps every requested tree) and re-measure the same validation set.
    original = G._train_gb

    def no_val_early_stop(X, y, Xv, yv, depth, min_leaf, lr, n_estimators, subsample, seed, cuts=24):
        return original(X, y, X, y, depth, min_leaf, lr, n_estimators, subsample, seed, cuts)

    G._train_gb = no_val_early_stop
    try:
        model2 = G.fit_gbdt(tr, val)
    finally:
        G._train_gb = original
    pred2 = model2.predict(val['x'])
    res2 = per_bearing(pred2, val['y'], val['ids'], 'no validation early-stop (fixed 170/40 trees)')

    out = dict(as_shipped=res, no_early_stop=res2, meta=report)
    (ROOT / 'work_b' / 'gbdt_check.json').write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()