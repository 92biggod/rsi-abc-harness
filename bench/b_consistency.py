"""Check that the compiled one-snapshot path equals the numpy predictor.

`harness.py predict` runs `baselines.single.build`, while epoch selection and the
group guard run `Predictor.predict`. If the two drift apart, the candidate the
guard approved is not the candidate the host measures.
"""
import sys
from pathlib import Path

import numpy as np

app = sys.argv[1] if len(sys.argv) > 1 else "app/b"
sys.path.insert(0, str(Path(app).resolve()))
from baselines.data import read_dataset
from baselines.input_vector import vectorizer
from baselines.model import Model
from baselines.rul import Predictor, continue_parent
from baselines.single import build
import contest_submission

data = "/tmp/abcx/B/数据/x"
ckpt = f"{data}/checkpoint.npz"
model = Model.load(ckpt)
enc = vectorizer(model.meta["paths"])
sets = {}
for split in ("train", "validation"):
    sets[split] = read_dataset(f"{data}/public/{split}.jsonl", "regression",
                               expected_paths=model.meta["paths"], encode_inputs=enc)
parent = Predictor(model)
rows = [("parent", parent)]
for name in ("logkick", "log25", "log10", "vibration20", "plain", "curve95"):
    if name not in contest_submission.PLANS:
        continue
    candidate, _ = continue_parent(parent, sets["train"], sets["validation"],
                                   contest_submission.PLANS[name])
    rows.append((name, candidate))

x = sets["validation"]["x"]
for name, predictor in rows:
    fast = build(predictor)
    reference = predictor.predict(x)
    compiled = np.array([fast(row) for row in x])
    delta = float(np.max(np.abs(compiled - reference)))
    print(f"{name:12s} 最大差 {delta:.3e}  {'一致' if delta < 1e-6 else '★不一致'}")
    if delta >= 1e-6:
        worst = int(np.argmax(np.abs(compiled - reference)))
        print(f"   最差行 {worst}: fast={compiled[worst]:.4f} ref={reference[worst]:.4f}")
