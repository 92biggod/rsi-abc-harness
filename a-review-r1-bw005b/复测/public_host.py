"""Local paired A replay using the public CPU development package."""
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import zipfile

import numpy as np


def unpack_control(archive, dest):
    expected = "2d3673fd862f2986048cbc534590c854ba9aa901e52974cc6f7fc615431fcf25"
    if sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Expected the original harness(2).tar with the recorded SHA-256")
    with tarfile.open(archive) as outer:
        for layer in json.load(outer.extractfile("manifest.json"))[0]["Layers"]:
            with tarfile.open(fileobj=outer.extractfile(layer), mode="r|*") as inner:
                for member in inner:
                    name = Path(member.name)
                    if (member.isfile() and name.is_relative_to("app/a") and ".." not in name.parts
                            and name.suffix in (".py", ".json")):
                        target = dest / name.relative_to("app/a")
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(inner.extractfile(member).read())


def by_gas(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["answer"]].append(row)
    return [sorted(group, key=lambda r: r["meta"]["source_index"]) for group in groups.values()]


def thirds(rows):
    parts = [[], [], []]
    for group in by_gas(rows):
        for i, indices in enumerate(np.array_split(np.arange(len(group)), 3)):
            parts[i].extend(group[j] for j in indices)
    return parts


def projection(rows, index):
    # Grow the public release monotonically from 40% to 100% within each gas.
    return [row for group in by_gas(rows) for row in group[:(len(group) * (index + 5) + 14) // 15]]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows))


def run_worker(source, package, output, plans=("standard",)):
    sys.path.insert(0, str(source))
    import contest_submission as submission
    from baselines.data import read_dataset
    from baselines.model import Model

    def evaluate(checkpoint, data):
        model = Model.load(checkpoint)
        labels = model.predict(data["x"]).argmax(axis=1)
        size = len(model.meta["classes"])
        matrix = np.bincount(size * data["y"] + labels, minlength=size ** 2).reshape(size, size)
        denom = matrix.sum(0) + matrix.sum(1)
        present = denom > 0
        score = np.mean(2 * matrix.diagonal()[present] / denom[present])
        return {"n": len(labels), "macro_f1": float(score), "matrix": matrix.tolist()}

    # Local round records below capture every decision. The platform entry keeps its own SwanLab logger.
    submission._sw_init = lambda *args: False
    submission._sw_finish = lambda: None
    with tempfile.TemporaryDirectory() as name, zipfile.ZipFile(package) as z:
        work = Path(name)
        os.environ["CONTEST_WORK"] = str(work)
        initial = work / "initial.npz"
        initial.write_bytes(z.read("checkpoint.npz"))
        batch1, batch2 = ([json.loads(line) for line in z.open(f"public/{s}.jsonl")]
                          for s in ("train", "validation"))
        classes = Model.load(initial).meta["classes"]
        def dataset(path):
            return read_dataset(path, "classification", classes)

        result = {}
        for mode in ("batch2_untouched", "batch2_block_held"):
            for fold in range(3):
                parts = thirds(batch1 if mode == "batch2_untouched" else batch2)
                other = [r for k, part in enumerate(parts) if k != fold for r in part]
                if mode == "batch2_untouched":
                    training, validation, audit = other, parts[fold], batch2
                else:
                    training, validation, audit = batch1, other, parts[fold]
                ids = [{r["id"] for r in rows} for rows in (training, validation, audit)]
                assert all(not ids[i] & ids[j] for i, j in ((0, 1), (0, 2), (1, 2)))
                audit_sets = {}
                for i, rows in enumerate([audit, *thirds(audit)]):
                    path = work / f"audit-{i}.jsonl"
                    write_rows(path, rows)
                    audit_sets[i] = dataset(path)

                parents, selected = {"official": initial}, "official"
                history, rounds, stages = [], [], []
                train_file, valid_file = work / "train.jsonl", work / "validation.jsonl"
                for index in range(1, 11):
                    plan = plans[(index - 1) % len(plans)]
                    write_rows(train_file, projection(training, index))
                    write_rows(valid_file, projection(validation, index))
                    current = dataset(valid_file)
                    parent_path = parents[selected]
                    before = evaluate(parent_path, current)["macro_f1"]
                    ident = f"r{index}"
                    def submit(folder, **kwargs):
                        submitted = work / f"{ident}.npz"
                        shutil.copyfile(folder / "checkpoint.npz", submitted)
                        parents[ident] = submitted
                        measured = evaluate(submitted, current)["macro_f1"]
                        return {"artifact_id": ident, "summary": {"metrics": {"macro_f1": measured}}}

                    def finish(**record):
                        history.append(dict(id=ident, **record))

                    rnd = SimpleNamespace(
                        dataset_key="A", task={"task": "classification"}, stage_id=f"public-{min(2, (index-1)//3)}",
                        round_index=index, max_output_tokens=384, frame={"current_validation": {"macro_f1": before}},
                        parent=SimpleNamespace(descriptor={"checkpoint_paths": ["checkpoint.npz"]},
                                               path=lambda _: parent_path, artifact_id=selected),
                        data=SimpleNamespace(train_path=train_file, validation_path=valid_file),
                        model=lambda *a, **kw: SimpleNamespace(text=json.dumps({"plan": plan, "hypothesis": "固定对照"}),
                                                               call_id="offline-" + plan),
                        history=lambda: history, submit_candidate=submit, finish=finish)
                    submission.train(rnd)
                    selected = history[-1]["selected_artifact_id"]
                    cfg = history[-1]["configuration"]
                    assert cfg["plan"] == plan and cfg["shape_boundary"] == -0.25
                    rounds.append({"round": index, "selected": selected, "offset": cfg["selected_epoch_offset"],
                                   "public_parent_f1": before, "public_candidate_f1": cfg["measured_candidate_score"],
                                   "first_epoch": cfg.get("first_epoch_comparison"),
                                   "data_hashes": cfg["data_hashes"]})
                    if index in (3, 6, 10):
                        stages.append(evaluate(parents[selected], audit_sets[len(stages) + 1]))

                final = evaluate(parents[selected], audit_sets[0])
                old = [evaluate(parents[selected], audit_sets[k]) for k in (1, 2)]
                result[f"{mode}-{fold + 1}"] = dict(
                    classes=classes, train=len(training), validation=len(validation), audit=len(audit),
                    rounds=rounds, stage_end=stages, final_on_old=old, final=final)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
