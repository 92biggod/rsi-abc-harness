"""Tests for the opt-in re-initialised ensemble (0.4.2 recipe) in B.

Covers what the harness actually depends on: one averaged prediction path, the
exact save/load round trip of every member, the batch/single-sample agreement,
and the guarantee that a plain checkpoint still loads as a plain Predictor.

Run:  cd app/b && python test_ensemble.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import contest_submission as cs
from baselines.ensemble import (DEFAULT_TAGS, EnsemblePredictor, fit_ensemble,
                                fit_weighted, load_predictor, reinitialise,
                                snapshot)
from baselines.model import Model
from baselines.rul import Predictor, bias_of, predict_values

# Ships-off in 0.4.9 (segment bias only); ships-on in 0.4.10.
DEFAULT_SWITCH = False

PASSED = []


def check(name, condition, detail=''):
    assert condition, f'FAIL {name} {detail}'
    PASSED.append(name)


def make_parent(rows=180, features=6, seed=11):
    """A small regression checkpoint shaped like the real B parent."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (rows, features))
    y = np.clip(700 + 260 * x[:, 0] + 40 * x[:, 1] + rng.normal(0, 30, rows), 0, None)
    paths = [f'f{i}' for i in range(features)]
    model = Model('regression', paths, [], x, y, hidden=8, seed=seed, learning_rate=.003, batch_size=32)
    model.fit(x, y, 6)
    return Predictor(model), dict(x=x, y=y, ids=np.array([f'b{i // 20}' for i in range(rows)]))


def fit_two(parent, tr, lr=.01, epochs=3):
    options = dict(lr=lr, epochs=epochs, batch=32, alpha=.5)
    return fit_ensemble(parent, tr, options, harmonic=None, tags=[42, 7])


def main():
    parent, tr = make_parent()

    # --- 1) re-initialisation actually discards the parent weights -----------
    copy = np.array(parent.parent.params['w1'], copy=True)
    model = reinitialise(parent.parent, 42)
    check('reinitialise draws fresh weights',
          not np.allclose(model.params['w1'], copy), float(np.abs(model.params['w1'] - copy).max()))
    check('reinitialise clears optimiser state',
          model.meta['steps'] == 0 and model.meta['epochs'] == 0)
    check('same tag reproduces the same draw',
          np.allclose(reinitialise(parent.parent, 42).params['w1'], model.params['w1']))

    # --- 2) weighted fit moves the weights and is not the plain fit ----------
    fit_weighted(model, tr['x'], tr['y'], 1, np.ones(len(tr['y'])))
    check('weighted fit increments the step counter', model.meta['steps'] > 0)
    check('weighted fit increments the epoch counter', model.meta['epochs'] == 1)
    uniform = model.predict(tr['x'])
    skew = np.where(tr['y'] < np.median(tr['y']), 1.0, 0.02)
    model2 = reinitialise(parent.parent, 42)
    fit_weighted(model2, tr['x'], tr['y'], 1, skew)
    check('skewed weights change the fitted network',
          not np.allclose(uniform, model2.predict(tr['x'])),
          float(np.abs(uniform - model2.predict(tr['x'])).max()))
    bad = reinitialise(parent.parent, 42)
    try:
        fit_weighted(bad, tr['x'], tr['y'], 1, np.full(len(tr['y']), -1.))
    except ValueError:
        PASSED.append('negative weights rejected')
    else:
        raise AssertionError('FAIL negative weights rejected')

    # --- 3) the ensemble averages its members -------------------------------
    ensemble, trace = fit_two(parent, tr)
    check('two members fitted', len(ensemble) == 2 and trace['members'] == 2)
    check('ensemble parent is member 0', ensemble.parent is ensemble.members[0].parent)
    member_mean = np.mean([m.predict(tr['x']) for m in ensemble.members], axis=0)
    check('predict equals the member mean',
          np.allclose(ensemble.predict(tr['x']), member_mean, atol=1e-12))
    check('members differ from each other',
          not np.allclose(ensemble.members[0].predict(tr['x']), ensemble.members[1].predict(tr['x'])))
    check('trace carries the training metrics',
          set(('training', 'member_training', 'trained_steps', 'init_tags')) <= set(trace))
    check('trace reports the reinit scheme', trace['scheme'] == 'reinit_weighted_ensemble')
    check('steps are summed over members',
          trace['trained_steps'] == sum(m.parent.meta['steps'] for m in ensemble.members))

    # --- 4) auxiliary metadata from the parent does not leak ----------------
    parent.parent.meta['rul_bias'] = 123.
    parent.parent.meta['rul_seen'] = {'stage': 'leaked'}
    parent.parent.meta['rul_segment_bias'] = {'version': 1, 'edges': [60], 'offsets': [7.]}
    clean, _ = fit_two(parent, tr)
    for key in ('rul_bias', 'rul_seen', 'rul_segment_bias'):
        check(f'member drops inherited {key}', key not in clean.parent.meta)

    # --- 5) save / load round trip keeps every member -----------------------
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        files = ensemble.save(dest)
        check('save writes one file per member', files == ['checkpoint.npz', 'member1.npz'], files)
        check('every declared file exists', all((dest / f).is_file() for f in files))
        again = load_predictor(dest / 'checkpoint.npz')
        check('reload rebuilds an ensemble', isinstance(again, EnsemblePredictor) and len(again) == 2)
        check('reload reproduces the prediction',
              np.allclose(again.predict(tr['x']), ensemble.predict(tr['x']), atol=1e-9),
              float(np.abs(again.predict(tr['x']) - ensemble.predict(tr['x'])).max()))

        # An adopted ensemble becomes the next round's parent, and train() loads
        # it through the artifact resolver. That path must also average.
        via_resolver = load_predictor(dest / 'checkpoint.npz', lambda name: dest / name)
        check('resolver load rebuilds the same ensemble',
              isinstance(via_resolver, EnsemblePredictor) and
              np.allclose(via_resolver.predict(tr['x']), ensemble.predict(tr['x']), atol=1e-9))

        # bias / segment readers must see member 0's meta, not a wrapper's
        ensemble.parent.meta['rul_bias'] = 55.
        check('bias_of reads through the ensemble', bias_of(ensemble) == 55.)

        # --- 6) batch and single-sample agree -----------------------------
        compiled = snapshot(ensemble)
        for row in (0, 3, len(tr['y']) - 1):
            single = compiled(tr['x'][row])
            batch = float(ensemble.predict(tr['x'][row:row + 1])[0])
            check(f'single-sample matches batch at row {row}', abs(single - batch) < 1e-9, (single, batch))

        # --- 7) plain checkpoints still load as plain predictors ----------
        flat = Path(tmp) / 'flat'
        flat.mkdir()
        parent.save(flat)
        plain_loaded = load_predictor(flat / 'checkpoint.npz')
        check('plain checkpoint stays a Predictor', isinstance(plain_loaded, Predictor))
        check('plain reload is numerically identical',
              np.allclose(predict_values(plain_loaded, tr['x']), predict_values(parent, tr['x']), atol=1e-12))

        # --- 8) row_weight is honoured -----------------------------------
        holdout = np.ones(len(tr['y']))
        holdout[: len(holdout) // 2] = 0.
        weighted, wtrace = fit_ensemble(parent, tr, dict(lr=.01, epochs=2, batch=32, alpha=.5),
                                        tags=[42], row_weight=holdout)
        reference, _ = fit_ensemble(parent, tr, dict(lr=.01, epochs=2, batch=32, alpha=.5), tags=[42])
        check('row_weight changes the fitted result',
              not np.allclose(weighted.predict(tr['x']), reference.predict(tr['x'])))

    # --- 9) the default tag set is the 0.4.2 one ----------------------------
    check('default tags match 0.4.2', tuple(DEFAULT_TAGS) == (42, 7, 1234, 99, 2024), DEFAULT_TAGS)
    check('module switch matches the shipped default', cs.ENSEMBLE_ON is DEFAULT_SWITCH)

    print(f'{len(PASSED)} checks passed')
    for name in PASSED:
        print('  ok  ' + name)


if __name__ == '__main__':
    main()
