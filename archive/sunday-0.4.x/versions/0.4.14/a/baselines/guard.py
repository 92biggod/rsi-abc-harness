"""Per-class adoption guard, shared by the trainer and the submission loop.

Why this module exists
----------------------
0.4.9 put the guard only *after* training: `train_run` picked the epoch with the
highest Macro-F1 and the submission loop then rejected the whole candidate if
that epoch had collapsed a healthy class. The second-best epoch -- which may
well have passed the guard -- was already overwritten inside the loop, so a
round that had an acceptable candidate on disk was thrown away.

Fixing that requires the trainer to ask the same question the submission asks.
It therefore cannot live in `contest_submission.py`: `baselines/train.py` cannot
import its parent module without a circular import. Keeping the predicate here
means the epoch filter and the adoption check are literally the same code, so
they cannot drift apart.

Contract
--------
`evaluate(parent_recall, candidate_recall)` is a pure function of two
`{label: recall}` maps plus the three thresholds. It never raises on missing or
malformed input -- an unmeasurable class is skipped rather than treated as a
violation, because a false rejection on a small class is worse than no guard.
"""
import math

DEFAULT_FLOOR = 0.5
DEFAULT_REL = 0.10
DEFAULT_ABS = 0.10


def recall_of(diagnostics_payload):
    """Extract `{label: recall}` from a diagnostics payload; skip unusable values."""
    if not isinstance(diagnostics_payload, dict):
        return {}
    recall = diagnostics_payload.get("recall")
    if not isinstance(recall, dict):
        return {}
    out = {}
    for label, value in recall.items():
        if type(value) in (int, float) and math.isfinite(value) and 0.0 <= value <= 1.0:
            out[str(label)] = float(value)
    return out


def evaluate(parent_recall, candidate_recall, *, floor=DEFAULT_FLOOR,
             rel=DEFAULT_REL, abs_drop=DEFAULT_ABS):
    """Return the guard verdict for one parent/candidate pair.

    A class counts as healthy when the parent's recall is at least `floor`.
    A healthy class may drop by `min(abs_drop, rel * parent value)`; the
    effective floor is whichever of the two is more permissive, matching the
    0.4.9 rule that decided ten real rounds with a single flip.
    """
    violations = []
    checked = 0
    if not parent_recall or not candidate_recall:
        return {"passed": True, "active": False, "checked": 0, "violations": [],
                "reason": "缺少逐类召回，护栏不激活"}
    for label, before in sorted(parent_recall.items()):
        after = candidate_recall.get(label)
        if after is None:                     # missing class: not comparable
            continue
        checked += 1
        if before < floor:                    # already broken, not protected
            continue
        limit = max(before - abs_drop, before * (1.0 - rel))
        if after < limit:
            violations.append({"label": label, "parent": round(float(before), 6),
                               "candidate": round(float(after), 6),
                               "drop": round(float(after - before), 6),
                               "floor": round(float(limit), 6)})
    violations.sort(key=lambda item: item["drop"])
    passed = not violations
    if passed:
        detail = f"{checked} 类均无越界"
    else:
        first = violations[0]
        detail = (f"{len(violations)} 类越界，最重 {first['label']} "
                  f"{first['parent']:.3f}->{first['candidate']:.3f}")
    return {"passed": passed, "active": True, "checked": checked,
            "violations": violations, "reason": detail}
