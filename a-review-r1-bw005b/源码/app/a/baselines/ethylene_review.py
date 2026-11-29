"""Review ethanol predictions using sensor response shape and relative amplitude."""
import numpy as np

if __package__:
    from .ethanol_ethylene import BLOCK_WIDTHS, feature_blocks
    from .response_shape import swap_winners
else:
    from ethanol_ethylene import BLOCK_WIDTHS, feature_blocks
    from response_shape import swap_winners

GASES = ("Ethanol", "Ethylene", "Acetaldehyde")


def fit(x, y, labels):
    indices = [labels.index(gas) for gas in GASES]
    mask = np.isin(y, indices)
    targets = y[mask]
    if any(np.sum(targets == i) < 2 for i in indices):
        return None
    heads = {}
    for name, features in feature_blocks(x[mask]).items():
        scale = features.std(axis=0)
        scale[scale < 1e-8] = 1
        z = features / scale
        centers = np.stack([z[targets == i].mean(axis=0) for i in indices])
        # Pool class covariances at equal weight and shrink halfway to identity.
        covariance = np.eye(z.shape[1])
        for i, center in zip(indices, centers):
            residual = z[targets == i] - center
            covariance += (residual.T @ residual) / ((len(residual) - 1) * len(indices))
        weights = np.linalg.solve(0.5 * covariance, centers.T)
        bias = -0.5 * (centers * weights.T).sum(axis=1)
        input_weights = weights / scale[:, None]
        # Reassign to acetaldehyde only for a margin stronger than a typical true training example.
        values = features[targets == indices[2]] @ input_weights + bias
        gap = values[:, 2] - np.maximum(values[:, 0], values[:, 1])
        heads[name] = {"weights": input_weights.tolist(), "bias": bias.tolist(),
                       "acetaldehyde_min_gap": max(0.0, float(np.median(gap)))}
    return {"version": 2, "heads": heads}


def prepare(reference, meta):
    if (meta.get("profile") != "A" or len(meta["paths"]) != 128 or not set(GASES) <= set(meta["classes"])
            or not isinstance(reference, dict) or reference.get("version") not in (1, 2)):
        raise ValueError("invalid A ethylene review")
    heads = reference.get("heads")
    if not isinstance(heads, dict) or set(heads) != set(BLOCK_WIDTHS):
        raise ValueError("missing ethylene review feature block")
    prepared = {}
    for name, width in BLOCK_WIDTHS.items():
        head = heads[name]
        if not isinstance(head, dict):
            raise ValueError("invalid ethylene review head")
        weights, bias = np.asarray(head.get("weights")), np.asarray(head.get("bias"))
        for value, shape in ((weights, (width, len(GASES))), (bias, (len(GASES),))):
            if value.shape != shape or value.dtype.kind not in "if" or not np.isfinite(value).all():
                raise ValueError("invalid ethylene review coefficients")
        minimum = np.inf
        if reference["version"] == 2:
            minimum = head.get("acetaldehyde_min_gap")
            if type(minimum) not in (int, float) or not np.isfinite(minimum) or minimum < 0:
                raise ValueError("invalid acetaldehyde margin")
        prepared[name] = (weights, bias, minimum)
    return prepared


def review(scores, x, labels, heads):
    ethanol, ethylene, acetaldehyde = (labels.index(gas) for gas in GASES)
    rows = np.flatnonzero(scores.argmax(axis=1) == ethanol)
    if not len(rows):
        return
    to_ethylene = np.ones(len(rows), dtype=bool)
    to_acetaldehyde = np.ones(len(rows), dtype=bool)
    for name, features in feature_blocks(x[rows]).items():
        weights, bias, minimum = heads[name]
        values = features @ weights + bias
        # The three columns follow GASES. A tie keeps the original prediction.
        to_ethylene &= (values[:, 1] > values[:, 0]) & (values[:, 1] > values[:, 2])
        gap = values[:, 2] - np.maximum(values[:, 0], values[:, 1])
        to_acetaldehyde &= gap > minimum
    for label, mask in ((ethylene, to_ethylene), (acetaldehyde, to_acetaldehyde)):
        changed = rows[mask]
        if len(changed):
            swap_winners(scores, changed, np.full(len(changed), ethanol), np.full(len(changed), label))
