"""Replay the bundled validation windows, or score exported Android recordings."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "mobile/app/src/main/assets"


class DemoCNN:
    """NumPy reader for the same frozen HAR1 parameters packaged in the APK."""

    def __init__(self, assets=ASSETS):
        self.manifest = json.loads((assets / "manifest.json").read_text())
        blob = (assets / "cnn.bin").read_bytes()
        if blob[:4] != b"HAR1" or hashlib.sha256(blob).hexdigest() != self.manifest["model_sha256"]:
            raise ValueError("Bundled model check failed")
        self.mean, self.scale = np.frombuffer(blob, ">f8", 12, offset=4).reshape(2, 6)
        weights = np.frombuffer(blob, ">f4", offset=100).astype(np.float32)
        parts = np.split(weights, np.cumsum([32*6*5, 32, 64*32*5, 64, 6*128]))
        self.blocks = [(parts[0].reshape(32, 6, 5), parts[1]), (parts[2].reshape(64, 32, 5), parts[3])]
        self.head, self.bias = parts[4].reshape(6, 128), parts[5].reshape(6)

    def predict(self, canonical):
        """Input [N,128,6] in g and rad/s, before standardization."""
        x = np.asarray(canonical, dtype=np.float64)
        if x.ndim != 3 or x.shape[1:] != (128, 6) or not np.isfinite(x).all():
            raise ValueError("Expected finite windows of shape [N,128,6]")
        x = ((x - self.mean) / self.scale).astype(np.float32).transpose(0, 2, 1)
        for kernel, bias in self.blocks:
            padded = np.pad(x, ((0, 0), (0, 0), (2, 2)))
            patches = np.lib.stride_tricks.sliding_window_view(padded, 5, axis=2)
            x = np.einsum("nctk,ock->not", patches, kernel, optimize=True) + bias[None, :, None]
            x = np.maximum(0, np.maximum(x[:, :, ::2], x[:, :, 1::2]))
        features = np.concatenate((x.mean(axis=2), x.max(axis=2)), axis=1)
        return features @ self.head.T + self.bias


def replay():
    model = DemoCNN()
    path = ASSETS / "replay.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != model.manifest["replay_sha256"]:
        raise ValueError("Replay fixture checksum differs from the export")
    rows = np.loadtxt(path, delimiter=",")
    np.testing.assert_array_equal(rows[:, 0], np.arange(6))
    windows = rows[:, 8:].reshape(-1, 128, 6).copy()
    windows[:, :, :3] /= 9.80665
    logits = model.predict(windows)
    np.testing.assert_allclose(logits, rows[:, 2:8], atol=1e-4, rtol=1e-3)
    np.testing.assert_array_equal(logits.argmax(axis=1), rows[:, 2:8].argmax(axis=1))
    labels = model.manifest["classes"]
    return [{"activity": labels[int(row[0])], "uci_train_row": int(row[1]),
             "prediction": labels[int(np.argmax(scores))],
             "max_logit_error": float(np.max(np.abs(scores-row[2:8])))}
            for row, scores in zip(rows, logits)]


def score_sessions(directories, purpose):
    from harss_data.recording import load_metadata, read_events, window_recording
    from harss_supervised.metrics import classification_metrics

    model = DemoCNN()
    sessions, true_labels, predicted_labels, seen = [], [], [], set()
    for directory in directories:
        meta = load_metadata(directory / "metadata.json", allow_quick_check=purpose == "quick_check")
        if meta["purpose"] != purpose or meta["session_id"] in seen:
            raise ValueError("Expected unique sessions from the requested evaluation partition")
        seen.add(meta["session_id"])
        x, starts, summary = window_recording(read_events(directory / "events.csv"), meta)
        if len(x) == 0:
            raise ValueError(f"No complete windows in {directory}")
        predicted = np.concatenate([model.predict(x[i:i+64]).argmax(axis=1) for i in range(0, len(x), 64)])
        with (directory / "predictions.csv").open(newline="") as stream:
            live = {int(row["window_start_ns"]): int(row["predicted_activity_id"])-1
                    for row in csv.DictReader(stream)}
        matched = [(int(p), live[int(t)]) for t, p in zip(starts, predicted) if int(t) in live]
        accuracy = None
        if meta["activity_id"] is not None:
            true = np.full(len(x), meta["activity_id"]-1, dtype=int)
            accuracy = float(np.mean(true == predicted))
            true_labels.extend(true)
            predicted_labels.extend(predicted)
        sessions.append({"session": meta["session_id"], "participant": meta["participant_id"],
                         "accuracy": accuracy, **summary,
                         "live_windows": len(live), "matched_windows": len(matched),
                         "matching_predictions": sum(p == q for p, q in matched)})
    return {"purpose": purpose, "sessions": sessions, "classes": model.manifest["classes"],
            "pooled_window_metrics": classification_metrics(true_labels, predicted_labels) if true_labels else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, action="append", help="Directory containing an unpacked app export")
    parser.add_argument("--purpose", choices=["development", "final_test", "quick_check"], default="development")
    args = parser.parse_args()
    if args.session:
        print(json.dumps(score_sessions(args.session, args.purpose), indent=2))
    else:
        for result in replay():
            print("{activity:20} -> {prediction:20}  max logit error {max_logit_error:.2g}".format(**result))
