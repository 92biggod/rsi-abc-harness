"""Regression tests for the 0.4.8 per-segment level correction.

Covers the production paths the change touches: bucketing, clamping, legacy
scalar checkpoints, accumulation across rounds, refit invariance, and the
batch / single-sample consistency the online handler depends on.

Run:  cd app/b && python test_segment_bias.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import contest_submission as cs
from baselines.rul import (SEGMENT_EDGES, apply_bias, apply_correction, bias_of,
                           bucket_of, predict_values, segment_bias_of)

PASSED = []


def check(name, condition, detail=''):
    assert condition, f'FAIL {name} {detail}'
    PASSED.append(name)


class Stub:
    """Minimal stand-in for Predictor: one fixed raw prediction + meta."""

    def __init__(self, prediction, meta=None):
        self.prediction = np.asarray(prediction, dtype=float)
        self.parent = SimpleNamespace(meta=dict(meta or {}))

    def predict(self, x):
        n = len(np.asarray(x)) if np.ndim(x) else 1
        if self.prediction.size == 1:
            return np.full(n, float(self.prediction))
        return self.prediction


def test_bucket_boundaries():
    values = np.array([0., 59.999, 60., 60.001, 149.999, 150., 299.9, 300., 599.9, 600., 600.1, 5000.])
    got = bucket_of(values).tolist()
    want = [0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    check('bucket boundaries 60/150/300/600 are half-open [lo,hi)', got == want, f'{got} != {want}')


def test_negative_offset_clamps_at_zero():
    segment = ([60., 150., 300., 600.], [-30., -30., -30., -30., -30.])
    out = apply_correction(np.array([5., 100., 450., 900.]), 0., segment)
    check('negative offset clamps at zero', out.tolist() == [0., 70., 420., 870.], out.tolist())


def test_segment_meta_validation():
    good = dict(version=1, edges=[60, 150, 300, 600], offsets=[1, 2, 3, 4, 5])
    model = Stub(0., {'rul_segment_bias': good})
    check('valid vector is accepted', segment_bias_of(model) is not None)

    bad = [
        ('wrong length', dict(version=1, edges=[60, 150], offsets=[1, 2])),
        ('non increasing', dict(version=1, edges=[150, 60, 300, 600], offsets=[0] * 5)),
        ('nan offset', dict(version=1, edges=[60, 150, 300, 600], offsets=[0, float('nan'), 0, 0, 0])),
        ('over limit', dict(version=1, edges=[60, 150, 300, 600], offsets=[0, 0, 901, 0, 0])),
        ('wrong version', dict(version=2, edges=[60, 150, 300, 600], offsets=[0] * 5)),
        ('not a dict', [1, 2, 3]),
    ]
    for label, spec in bad:
        check(f'malformed vector rejected: {label}',
              segment_bias_of(Stub(0., {'rul_segment_bias': spec})) is None)


def test_legacy_scalar_checkpoint():
    model = Stub(np.array([10., 200., 800.]), {'rul_bias': 37.})
    out = predict_values(model, np.zeros((3, 1)))
    check('legacy scalar checkpoint still adds its global bias',
          np.allclose(out, [47., 237., 837.]), out.tolist())
    check('legacy scalar has no segment vector', segment_bias_of(model) is None)
    check('bias_of still reads the scalar', bias_of(model) == 37.)


def test_vector_takes_precedence_over_scalar():
    meta = {'rul_bias': 100., 'rul_segment_bias': dict(
        version=1, edges=[60, 150, 300, 600], offsets=[10, 10, 10, 10, 10])}
    out = predict_values(Stub(np.array([5., 400.]), meta), np.zeros((2, 1)))
    check('vector wins over scalar when both present', np.allclose(out, [15., 410.]), out.tolist())


def make_rows(y, prediction):
    y = np.asarray(y, dtype=float)
    tr = dict(x=np.zeros((len(y), 1)), y=y)
    new_rows = dict(new_train=np.ones(len(y), dtype=bool), new_val=np.zeros(len(y), dtype=bool))
    return tr, new_rows, Stub(prediction)


def test_small_bucket_keeps_old_offset():
    # 1 row at 800 min, 5 rows at 20 min. The long bucket has < 3 rows and must
    # keep its old offset; the short bucket is refit.
    y = np.array([10., 12., 14., 16., 18., 800.])
    prediction = np.array([30., 30., 30., 30., 30., 500.])
    tr, new_rows, model = make_rows(y, prediction)
    old = (list(SEGMENT_EDGES), [5., 0., 0., 0., -40.])
    offsets, info = cs.fit_segment_bias(model, tr, new_rows, old)
    check('bucket with 0-2 rows keeps its old offset', offsets[4] == -40., offsets)
    check('small bucket is reported as skipped',
          info['buckets']['4'].get('skipped') == 'bucket_too_small', info['buckets']['4'])
    check('short bucket is refit', offsets[0] != 5., offsets)
    check('per-round move is capped at shrink*step',
          abs(offsets[0] - 5.) <= 0.35 * 200 + 1e-9, offsets[0])


def test_two_consecutive_corrections_accumulate():
    y = np.array([100., 100., 100., 100.])
    prediction = np.array([40., 40., 40., 40.])     # bucket 0, residual +60
    tr, new_rows, model = make_rows(y, prediction)
    first, info1 = cs.fit_segment_bias(model, tr, new_rows, None)
    step1 = first[0]
    check('first round moves by shrink*median residual',
          abs(step1 - 0.35 * 60.) < 1e-9, (step1, info1['buckets']['0']))
    model.parent.meta['rul_segment_bias'] = cs.segment_meta(first)
    second, info2 = cs.fit_segment_bias(model, tr, new_rows, segment_bias_of(model))
    check('second round accumulates on the persisted absolute offset',
          second[0] > step1 and info2['inherited'] is True, (first[0], second[0]))
    check('accumulated offset never exceeds the +-900 guard',
          all(abs(v) <= 900. for v in second), second)


def test_refit_ignores_new_validation_rows():
    y = np.array([100., 110., 120., 700., 720., 740.])
    prediction = np.array([50., 50., 50., 600., 600., 600.])
    tr, rows_a, model = make_rows(y, prediction)
    rows_b = dict(rows_a)
    rows_b['new_val'] = np.array([0, 0, 1, 1, 1, 0], dtype=bool)   # same total, different split
    a, _ = cs.fit_segment_bias(model, tr, rows_a, None)
    b, _ = cs.fit_segment_bias(model, tr, rows_b, None)
    check('new validation rows cannot change the fitted vector', a == b, (a, b))


def test_row_order_invariance():
    rng = np.random.default_rng(7)
    y = np.concatenate([rng.uniform(0, 60, 8), rng.uniform(160, 290, 8), rng.uniform(650, 900, 8)])
    prediction = np.concatenate([rng.uniform(0, 60, 8), rng.uniform(160, 290, 8), rng.uniform(650, 900, 8)])
    tr, rows, model = make_rows(y, prediction)
    a, _ = cs.fit_segment_bias(model, tr, rows, None)
    order = rng.permutation(len(y))
    shuffled = dict(x=tr['x'][order], y=tr['y'][order])
    shuffled_rows = dict(new_train=rows['new_train'][order], new_val=rows['new_val'][order])
    # The stub returns a fixed vector, so the prediction has to be permuted with
    # the rows; otherwise the test shuffles the labels but not the features.
    b, _ = cs.fit_segment_bias(Stub(prediction[order]), shuffled, shuffled_rows, None)
    check('reordering the projection does not change the vector',
          np.allclose(a, b, atol=1e-9), (a, b))


def test_single_sample_matches_batch():
    meta = {'rul_segment_bias': dict(version=1, edges=[60, 150, 300, 600],
                                     offsets=[12., -8., 25., -60., 140.])}
    prediction = np.array([25., 130., 260., 480., 900.])
    model = Stub(prediction, meta)
    batch = predict_values(model, np.zeros((5, 1)))
    single = [float(apply_correction(float(model.prediction[i]), bias_of(model),
                                     segment_bias_of(model))) for i in range(5)]
    check('batch and single-sample paths agree', np.allclose(batch, single), (batch.tolist(), single))


def test_meta_round_trip_through_json():
    offsets = [12.5, -8.25, 25., 0., 140.125]
    meta = cs.segment_meta(offsets)
    restored = json.loads(json.dumps(meta))
    model = Stub(0., {'rul_segment_bias': restored})
    check('persisted meta survives a JSON round trip',
          segment_bias_of(model)[1] == [12.5, -8.25, 25.0, 0.0, 140.125],
          segment_bias_of(model)[1])


def test_no_rows_keeps_old():
    tr, rows, model = make_rows(np.array([10., 20.]), np.array([10., 20.]))
    old = (list(SEGMENT_EDGES), [1., 2., 3., 4., 5.])
    offsets, info = cs.fit_segment_bias(model, tr, rows, old)
    check('fewer new train rows than the minimum keeps every offset',
          offsets == [1., 2., 3., 4., 5.] and info['skipped'] == 'too_few_train_rows', (offsets, info))


def test_real_checkpoint_round_trip():
    """A real Model -> Predictor.save -> Predictor.load must keep the vector.

    This is the path the platform actually exercises: the candidate is written to
    disk, reloaded by `reload_check`, and only then submitted.
    """
    import tempfile
    from baselines.model import Model
    from baselines.rul import Predictor

    rng = np.random.default_rng(3)
    paths = [f'f{i}' for i in range(6)]
    x = rng.normal(size=(40, 6))
    y = np.linspace(0, 900, 40)
    model = Model('regression', paths, [], x, y, hidden=8, seed=1)
    model.meta['rul_bias'] = 0.
    model.meta['rul_segment_bias'] = cs.segment_meta([5., -12., 30., 0., 180.])
    predictor = Predictor(model)
    before = predict_values(predictor, x)

    with tempfile.TemporaryDirectory() as tmp:
        predictor.save(Path(tmp))
        restored = Predictor.load(Path(tmp) / 'checkpoint.npz')
        after = predict_values(restored, x)

    check('real checkpoint save/load preserves the segment vector',
          np.allclose(before, after, atol=1e-9), float(np.abs(before - after).max()))
    check('restored predictor exposes a valid vector', segment_bias_of(restored) is not None)


if __name__ == '__main__':
    tests = [value for name, value in sorted(globals().items()) if name.startswith('test_')]
    for test in tests:
        test()
    print(f'{len(PASSED)} checks passed across {len(tests)} tests:')
    for name in PASSED:
        print('  OK', name)
