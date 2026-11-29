#!/usr/bin/env python3
"""Regression for the platform's strict parent-file resolver.

The official parent declares only checkpoint.npz.  Predictor.load must not call
resolve('base.npz') in a way that raises PARENT_FILE_NOT_DECLARED; a candidate
that actually saved base.npz must still load it.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app" / "b"))
from baselines.model import Model
from baselines.rul import Predictor

CKPT = "/tmp/abcx/B/数据/x/checkpoint.npz"


def strict_parent(name):
    if name != "checkpoint.npz":
        raise RuntimeError("PARENT_FILE_NOT_DECLARED " + name)
    return Path(CKPT)


def main():
    p = Predictor.load(CKPT, strict_parent)
    print("official parent strict load: base=", p.base)
    assert p.base is None
    with tempfile.TemporaryDirectory() as tmp:
        c = Predictor(Model.load(CKPT), base=Model.load(CKPT))
        files = c.save(Path(tmp))

        def strict_candidate(name):
            if name not in files:
                raise RuntimeError("PARENT_FILE_NOT_DECLARED " + name)
            return Path(tmp) / name

        q = Predictor.load(Path(tmp) / "checkpoint.npz", strict_candidate)
        print("candidate strict load: files=", files, "base=", q.base is not None)
        assert q.base is not None
    print("strict parent loader OK")


if __name__ == "__main__":
    main()
