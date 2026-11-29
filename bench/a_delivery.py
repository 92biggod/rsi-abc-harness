"""Delivery gates for the B submission, runnable without the platform.

Four checks the handoff doc calls for:

  describe      the SDK sees a valid submission
  fast==numpy   `harness.py predict` uses baselines.single.build, while the guard
                and epoch selection use Predictor.predict. They must agree.
  save==reload  a candidate round-tripped through checkpoint.npz predicts the
                same numbers to the last bit.
  log_eps       the log-target epsilon survives the round trip, and the parent
                (which has no log target) does not inherit one.

Usage:
    python3 bench/a_delivery.py --app app/b
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def gate_describe(harness_dir, py):
    """The platform copies harness.py next to the router, so describe runs there."""
    root = Path(harness_dir).resolve()
    env = dict(os.environ, PYTHONPATH=str(root))
    out = subprocess.run([py, "harness.py", "describe"], cwd=str(root),
                         env=env, capture_output=True, text=True)
    text = out.stdout.strip().splitlines()
    payload = json.loads(text[-1]) if text else {}
    ok = (out.returncode == 0
          and str(payload.get("protocol", "")).startswith("contest.harness.")
          and payload.get("sdk_version")
          and set(payload.get("tasks") or ()) == {"classification", "regression"})
    print(f"[1] describe  rc={out.returncode}  {json.dumps(payload, ensure_ascii=False)}")
    if out.stderr.strip():
        print(f"    stderr: {out.stderr.strip().splitlines()[-1]}")
    print(f"    {'通过' if ok else '★失败'}")
    return ok, payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="app/b")
    ap.add_argument("--data", default="/tmp/abcx/B/数据/x")
    ap.add_argument("--ckpt", default="/tmp/abcx/B/数据/x/checkpoint.npz")
    ap.add_argument("--harness-dir", default="app", help="harness.py 与顶层路由所在目录")
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--json", default="bench/a_delivery.json")
    args = ap.parse_args()

    app = str(Path(args.app).resolve())
    sys.path.insert(0, app)
    from baselines.data import read_dataset
    from baselines.input_vector import vectorizer
    from baselines.model import Model
    from baselines.rul import Predictor, continue_parent
    from baselines.single import build
    import contest_submission as submission

    results = {}
    ok, payload = gate_describe(args.harness_dir, args.py)
    results["describe"] = dict(passed=bool(ok), payload=payload)

    model = Model.load(args.ckpt)
    enc = vectorizer(model.meta["paths"])
    val = read_dataset(str(Path(args.data) / "public" / "validation.jsonl"), "regression",
                       expected_paths=model.meta["paths"], encode_inputs=enc)
    tr = read_dataset(str(Path(args.data) / "public" / "train.jsonl"), "regression",
                      expected_paths=model.meta["paths"], encode_inputs=enc)
    parent = Predictor(model)
    x = val["x"]

    roster = [("parent", parent, None)]
    for name in ("logkick", "log25", "log10", "curve50", "curve95", "vibration20"):
        if name in submission.PLANS:
            cand, _ = continue_parent(parent, tr, val, submission.PLANS[name])
            roster.append((name, cand, submission.PLANS[name]))

    print("\n[2] 快路径 vs numpy")
    fast_ok = True
    fast_rows = {}
    atol = rtol = 1e-12
    for name, predictor, _ in roster:
        reference = predictor.predict(x)
        compiled = np.array([build(predictor)(row) for row in x])
        abs_delta = np.abs(compiled - reference)
        # atol + rtol*|ref|: an absolute 1e-12 gate is below one ulp for
        # predictions in the thousands and differs across BLAS builds.
        row_ok = bool(np.all(abs_delta <= atol + rtol * np.abs(reference)))
        delta = float(abs_delta.max())
        rel = float((abs_delta / np.maximum(np.abs(reference), 1e-12)).max())
        fast_rows[name] = dict(max_delta=delta, max_rel=rel, passed=row_ok)
        fast_ok &= row_ok
        print(f"    {name:12s} 最大差 {delta:.3e}  相对 {rel:.3e}  "
              f"{'≤1e-12' if row_ok else '★超出'}")
    results["fast_path"] = dict(passed=bool(fast_ok), atol=atol, rtol=rtol,
                                max_delta={k: v['max_delta'] for k, v in fast_rows.items()},
                                max_rel={k: v['max_rel'] for k, v in fast_rows.items()},
                                rows=fast_rows)

    print("\n[3] 保存 → 重载")
    round_ok = True
    round_rows = {}
    for name, predictor, options in roster:
        with tempfile.TemporaryDirectory() as tmp:
            files = predictor.save(Path(tmp))
            reloaded = Predictor.load(Path(tmp) / "checkpoint.npz")
            delta = float(np.max(np.abs(reloaded.predict(x) - predictor.predict(x))))
            eps_before = predictor.parent.meta.get("rul_log_eps")
            eps_after = reloaded.parent.meta.get("rul_log_eps")
            # A two-phase plan ends in minutes, so its checkpoint carries no log target.
            want = (options or {}).get("log_eps") if not (options or {}).get("restart") else None
            eps_ok = (eps_after == (float(want) if want else None))
            round_ok &= delta == 0.0 and eps_ok
            round_rows[name] = dict(files=files, delta=delta, eps_before=eps_before,
                                    eps_after=eps_after, expected=want, eps_ok=bool(eps_ok))
            print(f"    {name:12s} 预测差 {delta:.1e}  rul_log_eps {eps_before}→{eps_after} "
                  f"(应为 {want})  {'OK' if delta == 0.0 and eps_ok else '★失败'}  {files}")
    results["round_trip"] = dict(passed=bool(round_ok), rows=round_rows)

    verdict = all(r["passed"] for r in results.values())
    print(f"\n合计：{'四项全通过' if verdict else '★有门未过'}")
    Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=1, default=float))
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
