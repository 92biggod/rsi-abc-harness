"""Seed-averaged re-initialised refit for B — the 0.4.2 recipe, as an option.

Why this file exists
--------------------
0.4.2 scored 428.37 on the public validation projection with five independently
initialised members averaged together. From 0.4.7 onwards B switched to
`continue_parent` (a single network continued from the mounted parent) and the
same projection moved to ~642. The lr/epoch sweep in 0.4.9 could not close that
gap, which points at the architecture of the update rather than the step size:
five re-initialised members with inverse-life weights, averaged, versus one
continued network.

This module restores the ensemble *as an opt-in* so the two arms can be
compared under the same harness. Nothing here is active unless `B_ENSEMBLE=1`.

What it does not do
-------------------
No auxiliary curve, no terminal stages and no parent anchor: 0.4.2 had none of
them, and mixing a freshly initialised member with the parent network at 50%
would simply undo the re-initialisation. The optional harmonic correction is
kept when the plan asks for it, so the ensemble arm differs from the continued
arm in exactly one axis (reinit+weights+average vs continuation).
"""
import copy
from pathlib import Path

import numpy as np

from .model import Model
from .rul import Predictor, metrics

# Metadata that must not leak from the mounted parent into a freshly
# initialised member: level corrections, fingerprints, auxiliary heads and the
# anchor weight all describe a different network.
AUX_KEYS = (
    "rul_anchor_weight", "rul_aux_weight", "rul_auxiliary", "rul_prior",
    "rul_stages", "rul_harmonic", "rul_curve_fit", "rul_shrink",
    "rul_bias", "rul_segment_bias", "rul_seen", "rul_member_tag", "target_space",
)

DEFAULT_TAGS = (42, 7, 1234, 99, 2024)


def reinitialise(model, tag):
    """Same architecture and seeding rule as Model.__init__, fresh Adam state."""
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], int(tag)]))
    inputs, hidden = len(model.meta["paths"]), model.meta["hidden"]
    model.params = {
        "w1": rng.normal(0, np.sqrt(1 / inputs), (inputs, hidden)),
        "b1": np.zeros(hidden),
        "w2": rng.normal(0, np.sqrt(1 / hidden), (hidden, 1)),
        "b2": np.zeros(1),
    }
    model.first = {key: np.zeros_like(value) for key, value in model.params.items()}
    model.second = {key: np.zeros_like(value) for key, value in model.params.items()}
    model.meta["steps"] = 0
    model.meta["epochs"] = 0
    return model


def fit_weighted(model, x, y, epochs, weights):
    """Mirror of Model.fit for a normalised weighted squared loss.

    Model.fit minimises the plain mean squared error. The inverse-life weights
    need a different normaliser (sum of weights instead of row count), so the
    loop is duplicated here rather than special-cased in the shared module: A is
    a classification task and must not see this path at all.
    """
    if type(epochs) is not int or not 1 <= epochs <= 10000:
        raise ValueError("epochs must be between 1 and 10000")
    x = model.normalized(x)
    if y.shape != (len(x),) or not len(x):
        raise ValueError("target shape mismatch")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != y.shape or not np.all(np.isfinite(w)) or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("invalid sample weights")
    ws = float(w.sum())
    target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    epoch_losses = []
    for _ in range(epochs):
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), model.meta["batch_size"]):
            indices = order[start:start + model.meta["batch_size"]]
            batch, expected = x[indices], target[indices]
            sample_w = w[indices]
            hidden, logits = model.forward(batch)
            error = logits[:, 0] - expected
            loss_sum += float(np.sum(sample_w * error ** 2))
            delta = (2 * sample_w * error / ws)[:, None]
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
            gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
            norm = float(np.sqrt(sum(float(np.sum(g * g)) for g in gradients.values())))
            if not np.isfinite(norm):
                raise ValueError("nonfinite gradient")
            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                gradient = gradient * min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = .9 * model.first[name] + .1 * gradient
                model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
                first = model.first[name] / (1 - .9 ** model.meta["steps"])
                second = model.second[name] / (1 - .999 ** model.meta["steps"])
                model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
            if not all(np.all(np.isfinite(p)) for p in model.params.values()):
                raise ValueError("nonfinite model state")
        model.meta["epochs"] += 1
        epoch_losses.append(loss_sum / ws)
    model.validate()
    return epoch_losses


class EnsemblePredictor:
    """Mean of several independently initialised members of the same network.

    `parent` is member 0's network, so every existing reader (`bias_of`,
    `segment_bias_of`, `vectorizer(meta['paths'])`, reload checks) keeps working
    without knowing that an average is behind `predict`.
    """

    def __init__(self, members):
        members = list(members)
        if not members:
            raise ValueError("ensemble needs at least one member")
        self.members = members
        self.parent = members[0].parent
        # Present the same auxiliary surface a plain Predictor has, so readers
        # that inspect these attributes keep working (they are all empty here).
        self.curve = None
        self.stages = None
        self.anchor = None
        self._single = None

    def __len__(self):
        return len(self.members)

    def predict(self, x):
        return np.mean(np.stack([member.predict(x) for member in self.members], axis=0), axis=0)

    def predict_one(self, values):
        if self._single is None:
            from .single import build
            self._single = [build(member) for member in self.members]
        total = 0.0
        for evaluate in self._single:
            total += evaluate(values)
        return total / len(self._single)

    def save(self, directory):
        directory = Path(directory)
        files = []
        for index, member in enumerate(self.members):
            name = "checkpoint.npz" if index == 0 else f"member{index}.npz"
            member.parent.save(directory / name)
            files.append(name)
        return files


def load_predictor(path, resolve=None):
    """Load either a plain checkpoint or an ensemble written by `save`.

    `resolve` is forwarded so an artifact that carries curve/stages/anchor next
    to `checkpoint.npz` still loads; member files never need it because a member
    is a bare network.
    """
    path = Path(path)
    members = [Predictor.load(path, resolve)]
    index = 1
    while (path.parent / f"member{index}.npz").exists():
        members.append(Predictor.load(path.parent / f"member{index}.npz"))
        index += 1
    return members[0] if len(members) == 1 else EnsemblePredictor(members)


def snapshot(model):
    """Compile the averaged single-snapshot path used by the online handler."""
    from .single import build
    if not isinstance(model, EnsemblePredictor):
        return build(model)
    compilers = [build(member) for member in model.members]

    def evaluate(values):
        total = 0.0
        for compile_member in compilers:
            total += compile_member(values)
        return total / len(compilers)

    return evaluate


def fit_ensemble(parent, tr, options, harmonic=None, tags=None, row_weight=None):
    """Return (EnsemblePredictor, trace) fitted from a re-initialised parent copy.

    `row_weight` is the optional per-row multiplier the caller already uses for
    the continued path (fresh-row up-weighting and the bias hold-out). It is
    applied on top of the inverse-life weights so the two arms see the same
    rows during training; without it the ensemble would train on the very rows
    the level correction is fitted against.
    """
    tags = list(tags or options.get("init_tags") or DEFAULT_TAGS)
    alpha = float(options.get("alpha", .5))
    y = np.asarray(tr["y"], dtype=np.float64)
    weights = 1.0 / np.power(y + 1.0, alpha)
    if row_weight is not None:
        extra = np.asarray(row_weight, dtype=np.float64)
        if extra.shape != weights.shape:
            raise ValueError("row_weight must match the training projection")
        weights = weights * extra
    members, first_history, member_training = [], None, []
    for tag in tags:
        model = copy.deepcopy(parent.parent)
        for key in AUX_KEYS:
            model.meta.pop(key, None)
        if model.meta.get("task") != "regression":
            raise ValueError("B ensemble fit needs a regression checkpoint")
        reinitialise(model, int(tag))
        model.meta.update(learning_rate=float(options["lr"]), batch_size=int(options.get("batch", 128)))
        model.meta["rul_member_tag"] = int(tag)
        if harmonic:
            model.meta["rul_harmonic"] = harmonic
        model.meta["target_mean"] = float(y.mean())
        model.meta["target_scale"] = max(float(y.std()), 1.0)
        history = fit_weighted(model, tr["x"], y, int(options["epochs"]), weights)
        members.append(Predictor(model))
        member_training.append(metrics(model.predict(tr["x"]), y))
        if first_history is None:
            first_history = history
    ensemble = EnsemblePredictor(members)
    trace = dict(
        scheme="reinit_weighted_ensemble",
        alpha=alpha,
        epochs=int(options["epochs"]),
        selected_epoch=int(options["epochs"]),
        learning_rate=float(options["lr"]),
        batch_size=int(options.get("batch", 128)),
        init_tags=[int(t) for t in tags],
        members=len(members),
        harmonic=bool(harmonic),
        parent_steps=int(parent.parent.meta.get("steps", 0)),
        parent_epochs=int(parent.parent.meta.get("epochs", 0)),
        selected_steps=int(members[0].parent.meta["steps"]),
        trained_steps=int(sum(member.parent.meta["steps"] for member in members)),
        weight_min=float(weights.min()),
        weight_max=float(weights.max()),
        history=[dict(epoch=i + 1, training_loss=float(v)) for i, v in enumerate(first_history)],
        training=metrics(ensemble.predict(tr["x"]), y),
        member_training=member_training,
    )
    return ensemble, trace
