"""Score the paired left/right jeans-pocket streams in the Shoaib sensor dataset."""
import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np
from demo import ROOT, DemoCNN, pocket_scores

ACTIVITIES = {"walking": 0, "upstairs": 1, "downstairs": 2}
SIDES = ("left", "right")


def activity(row):
    label = row[-1].strip().lower()
    return "upstairs" if label == "upsatirs" else label


def score_file(path, model):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        positions = next(rows)
        features = [name.strip().lower() for name in next(rows)]
        indices = []
        for side in SIDES:
            start = next(i for i, name in enumerate(positions) if side in name.lower() and "pocket" in name.lower())
            block = features[start:start+13]
            indices.append([start + block.index(axis) for axis in ("ax", "ay", "az", "gx", "gy", "gz")])
        for label, segment in groupby((r for r in rows if r and any(r)), key=activity):
            if label not in ACTIVITIES:
                continue
            # Both phones were sampled at nominal 50 Hz. Keep complete corresponding
            # 128-row windows from the same uninterrupted activity block.
            samples = np.array([[[float(row[i]) if row[i].strip() else np.nan for i in axes]
                                 for axes in indices] for row in segment])
            windows = np.lib.stride_tricks.sliding_window_view(samples, 128, axis=0)[::64].transpose(0, 3, 1, 2) if len(samples) >= 128 else []
            if not len(windows):
                continue
            valid = np.isfinite(windows).all(axis=(1, 2, 3)) & (np.abs(windows) < 1000).all(axis=(1, 2, 3))
            kept = windows[valid].copy()
            kept[..., :3] /= 9.80665
            for j, side in enumerate(SIDES):
                base_correct = new_correct = 0
                for offset in range(0, len(kept), 48):
                    x = kept[offset:offset+48, :, j, :]
                    base_correct += int(np.sum(model.predict(x).argmax(1) == ACTIVITIES[label]))
                    new_correct += int(np.sum(pocket_scores(model, x).argmax(1) == ACTIVITIES[label]))
                yield (path.stem, side, label, len(kept), len(windows)-len(kept), base_correct, new_correct)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.dataset.rglob("Participant_*.csv"))
    if len(files) != 10:
        raise ValueError(f"Expected 10 participant files, found {len(files)}")
    model = DemoCNN(ROOT / "mobile/variants/orientation")
    totals = {}
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["participant", "side", "activity", "windows", "excluded", "baseline_correct", "pocket_correct"])
        for path in files:
            for row in score_file(path, model):
                writer.writerow(row)
                key = row[1:3]
                totals[key] = totals.get(key, np.zeros(4, dtype=int)) + row[3:]
    for key, counts in sorted(totals.items()):
        print(*key, dict(zip(["windows", "excluded", "baseline_correct", "pocket_correct"], counts.tolist())))
    if set(totals) != {(s, a) for s in SIDES for a in ACTIVITIES} or any(v[0] == 0 for v in totals.values()):
        raise ValueError("The paired evaluation did not cover all three activities and both sides")


if __name__ == "__main__":
    main()
