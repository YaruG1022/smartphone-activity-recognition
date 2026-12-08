"""Compare the packaged orientation CNN on known rigid rotations of UCI windows."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from demo import ROOT, DemoCNN, pocket_scores


def evaluate(data):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    path = data / "test.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["artifacts"][path.name]:
        raise ValueError("Unexpected official test artifact")
    model = DemoCNN(ROOT / "mobile/variants/orientation")
    if manifest["artifacts"]["normalization.json"] != model.manifest["normalization_sha256"]:
        raise ValueError("Unexpected input normalization")
    with np.load(path) as d:
        raw = d["x"] * model.scale + model.mean
        labels = d["y"]
    for top, face, xyz in (("up", "outward", [1, 1, 1]), ("down", "outward", [-1, -1, 1]),
                           ("up", "inward", [-1, 1, -1]), ("down", "inward", [1, -1, -1])):
        baseline, corrected = [], []
        for i in range(0, len(raw), 64):
            observed = raw[i:i+64] * (xyz * 2)
            baseline.extend(model.predict(observed).argmax(1))
            corrected.extend(pocket_scores(model, observed, top, face).argmax(1))
        print(json.dumps({"top": top, "screen": face, "windows": len(labels),
                          "baseline_correct": int(np.sum(baseline == labels)),
                          "pocket_correct": int(np.sum(corrected == labels)),
                          "confusion": np.bincount(labels * 6 + corrected, minlength=36).reshape(6, 6).tolist()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/prepared/uci-har-v1")
    evaluate(parser.parse_args().data)
