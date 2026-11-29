"""Run one paired public replay setting. The local host fixes the decision model's training plans."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

import public_host as replay


def configure_replay(replay, data, acquisition_blocks, late_window):
    if late_window:
        def window_projection(rows, index):
            # Keep the order within each gas. End each window with all of its available rows.
            early = index <= 6
            round_in_window, rounds = (index, 6) if early else (index - 6, 4)
            projected = []
            for group in replay.by_gas(rows):
                cut = (3 * len(group) + 2) // 5
                window = group[:cut] if early else group[cut:]
                take = (len(window) * (rounds + round_in_window) + 2 * rounds - 1) // (2 * rounds)
                projected.extend(window[:take])
            return projected
        replay.projection = window_projection
    if acquisition_blocks:
        with zipfile.ZipFile(data) as z:
            full_orders = {tuple(json.loads(line)["id"] for line in z.open(f"public/{name}.jsonl"))
                           for name in ("train", "validation")}
        original_thirds = replay.thirds

        def acquisition_thirds(rows):
            if tuple(r["id"] for r in rows) not in full_orders:
                return original_thirds(rows)
            groups = [[], [], []]
            for row in rows:
                groups[((row["meta"]["source_index"] - 1) // 24) % 3].append(row)
            return groups
        replay.thirds = acquisition_thirds


def experimental_margin(kind):
    from baselines import ethylene_review as er
    original_fit, original_prepare = er.fit, er.prepare
    def fit(x, y, labels):
        ref = original_fit(x, y, labels)
        if ref is not None and kind == "strict":
            samples = x[y == labels.index("Ethylene")]
            for name, features in er.feature_blocks(samples).items():
                head = ref["heads"][name]
                values = features @ head["weights"] + head["bias"]
                gap = values[:, 1] - np.maximum(values[:, 0], values[:, 2])
                head["ethylene_min_gap"] = max(0.0, float(np.quantile(gap, 0.25)))
        return ref

    def prepare(ref, meta):
        prepared = original_prepare(ref, meta)
        return {name: (weights, bias, ref["heads"][name].get("ethylene_min_gap", 0.0))
                for name, (weights, bias, _) in prepared.items()}

    def review(scores, x, labels, heads):
        ethanol, ethylene = labels.index("Ethanol"), labels.index("Ethylene")
        rows = np.flatnonzero(scores.argmax(axis=1) == ethanol)
        if not len(rows):
            return
        agree = np.ones(len(rows), dtype=bool)
        for name, features in er.feature_blocks(x[rows]).items():
            weights, bias, threshold = heads[name]
            values = features @ weights + bias
            agree &= values[:, 1] - np.maximum(values[:, 0], values[:, 2]) > threshold
        changed = rows[agree]
        if len(changed):
            er.swap_winners(scores, changed, np.full(len(changed), ethanol), np.full(len(changed), ethylene))

    er.fit, er.prepare, er.review = fit, prepare, review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("control", "consensus", "strict", "acet", "on_change", "dual"))
    parser.add_argument("setting", choices=("rolling", "rolling_blocks", "late", "late_blocks", "late_intensity"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, help="official cpu-a-guide zip")
    parser.add_argument("--source", type=Path, help="A source directory under test")
    parser.add_argument("--archive", type=Path, help="harness(2).tar for the unmodified control")
    parser.add_argument("--mixed-plans", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    delivery = Path(__file__).resolve().parents[1]
    package = args.data or delivery.parent.parent / "cpu-a-guide-20261110-v1.zip"
    configure_replay(replay, package, args.setting.endswith("blocks"), args.setting.startswith("late"))
    if args.setting == "late_intensity":
        # Proxy for response strength, not a measured gas concentration. Used only to assign holdout folds.
        def strength(row):
            amplitude = np.asarray(row["inputs"]["features"]).reshape(16, 8)[:, 0]
            return float(np.median(np.abs(amplitude)))
        def intensity_thirds(rows):
            parts = [[], [], []]
            for group in replay.by_gas(rows):
                ordered = sorted(group, key=strength)
                for i, indices in enumerate(np.array_split(np.arange(len(ordered)), 3)):
                    parts[i].extend(ordered[j] for j in indices)
            return parts
        replay.thirds = intensity_thirds
    plans = ("standard", "gentle", "short", "small_batch_gentle") if args.mixed_plans else ("standard",)
    with tempfile.TemporaryDirectory() as name:
        source = args.source or delivery / "源码/app/a"
        if args.variant == "control":
            if not args.archive:
                parser.error("--archive is required for control")
            source = Path(name) / "control"
            replay.unpack_control(args.archive, source)
        elif args.source is None and args.variant in ("on_change", "dual"):
            alternate = Path(name) / args.variant
            shutil.copytree(source, alternate)
            patch = Path(__file__).resolve().parent / "候选补丁" / (args.variant + ".patch")
            subprocess.run(["patch", "-p1", "-i", str(patch)], cwd=alternate, check=True)
            source = alternate
        sys.path.insert(0, str(source))
        if args.variant in ("consensus", "strict"):
            experimental_margin(args.variant)
        result = Path(name) / "result.json"
        replay.run_worker(source, package, result, plans=plans)
        with args.output.open("x") as out:
            json.dump({"variant": args.variant, "setting": args.setting, "plans": plans,
                       "folds": json.loads(result.read_text())}, out, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
