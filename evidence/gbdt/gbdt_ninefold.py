"""Nine-fold (7032 rows) evaluation of the teammate GBDT auxiliary head.

Two protocols, mirroring the two rows of the GPT comparison table:

  selection_on_heldout : train on the other eight bearings and use the ninth
      (held-out) bearing as the early-stopping validation set, then score it.
      Same protocol as "九折，使用同一官方父检查点" row (v3 811.216 / patch 307.944).

  selection_on_public_val : train on the other eight bearings and use the
      official public validation set for early stopping, then score the held-out
      bearing. Held-out bearing never seen -> closed-book.
      Same protocol as "九折，每折连父模型也只用另外八根训练" row
      (parent 1186.551 / v3 856.554 / patch 1138.200).
"""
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

OUT = ROOT / 'work_b' / 'gbdt_ninefold.json'


def subset(rows, idx):
    return {
        'ids': np.asarray(rows['ids'], dtype=object)[idx],
        'x': rows['x'][idx],
        'y': rows['y'][idx],
        'paths': rows['paths'],
        'sha256': rows['sha256'],
    }


def metrics(pred, y):
    e = pred - y
    return dict(n=int(len(y)), rmse=round(float(np.sqrt(np.mean(e ** 2))), 3),
                mae=round(float(np.mean(np.abs(e))), 3),
                bias=round(float(np.mean(e)), 3))


def main():
    parent = Model.load(OFF / 'checkpoint.npz')
    paths = parent.meta['paths']
    enc = vectorizer(paths)
    tr = read_dataset(OFF / 'public' / 'train.jsonl', 'regression',
                      expected_paths=paths, encode_inputs=enc)
    va = read_dataset(OFF / 'public' / 'validation.jsonl', 'regression',
                      expected_paths=paths, encode_inputs=enc)
    groups = np.array([i.split('_s')[0] for i in tr['ids']])
    names = sorted(set(groups))
    print('train rows', len(tr['y']), 'bearings', names)
    print('public validation rows', len(va['y']))

    report = {'train_rows': int(len(tr['y'])), 'bearings': names,
              'protocols': {}, 'per_bearing': {}}
    preds = {}

    for protocol in ('selection_on_heldout', 'selection_on_public_val'):
        print('=' * 20, protocol)
        preds[protocol] = {}
        for name in names:
            held = groups == name
            train_rows = subset(tr, ~held)
            target = subset(tr, held)
            validation = target if protocol == 'selection_on_heldout' else va
            model = G.fit_gbdt(train_rows, validation)
            p = model.predict(target['x'])
            preds[protocol][name] = p
            m = metrics(p, target['y'])
            print(f'  {name}: n={m["n"]} rmse={m["rmse"]} mae={m["mae"]} bias={m["bias"]}')
            report['per_bearing'].setdefault(protocol, {})[name] = m

    for protocol, by_bearing in preds.items():
        flat = np.concatenate([by_bearing[name] for name in names])
        y = np.concatenate([tr['y'][groups == name] for name in names])
        pooled = metrics(flat, y)
        rm = np.array([report['per_bearing'][protocol][n]['rmse'] for n in names])
        summary = dict(pooled=pooled,
                       macro_rmse=round(float(rm.mean()), 3),
                       worst_rmse=round(float(rm.max()), 3),
                       best_rmse=round(float(rm.min()), 3))
        report['protocols'][protocol] = summary
        print('=' * 20, protocol, json.dumps(summary))

    OUT.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('saved', OUT)


if __name__ == '__main__':
    main()
