"""Export the selected CNN and six fixed validation examples for offline replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

from harss_data.source import sha256
from harss_data.spec import CHANNELS, CLASSES
from harss_supervised.data import load_training_data
from harss_supervised.training import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "mobile/app/src/main/assets"


def export(freeze_path, data_dir, output):
    freeze = json.loads(freeze_path.read_text())
    selected = next(r for r in freeze["runs"] if r["id"] == freeze["selected_run_id"])
    checkpoint = ROOT / selected["checkpoint"]
    data = load_training_data(data_dir)
    if (sha256(checkpoint) != selected["sha256"]
            or data.provenance["manifest_sha256"] != freeze["data_manifest_sha256"]):
        raise ValueError("Checkpoint or data differs from the freeze")
    model, metadata = load_checkpoint(checkpoint)
    if metadata["model"] != "cnn" or metadata["class_order"] != list(CLASSES):
        raise ValueError("Expected the six-class CNN")
    norm = json.loads((data_dir / "normalization.json").read_text())
    conv = model.encoder.layers
    layers = [fuse_conv_bn_eval(conv[0], conv[1]), fuse_conv_bn_eval(conv[4], conv[5]), model.head]
    if [tuple(layer.weight.shape) for layer in layers] != [(32, 6, 5), (64, 32, 5), (6, 128)]:
        raise ValueError("Unsupported CNN architecture")
    output.mkdir(parents=True, exist_ok=True)
    # Network byte order matches DataInputStream on Android.
    with (output / "cnn.bin").open("wb") as stream:
        stream.write(b"HAR1")
        for array in [norm["mean"], norm["scale"]]:
            stream.write(np.asarray(array, dtype=">f8").tobytes())
        for layer in layers:
            for tensor in (layer.weight, layer.bias):
                stream.write(tensor.detach().numpy().astype(">f4").tobytes())
    replay = []
    for label in range(len(CLASSES)):
        index = np.flatnonzero(data.validation.y == label)[0]
        window = data.validation.x[index]
        with torch.no_grad():
            logits = model(torch.from_numpy(window[None]))[0].numpy()
        raw = window.astype(float) * norm["scale"] + norm["mean"]
        raw[:, :3] *= 9.80665
        replay.append([label, int(data.validation.source_row[index]), *logits, *raw.ravel()])
    with (output / "replay.csv").open("w", encoding="ascii", newline="\n") as stream:
        np.savetxt(stream, replay, delimiter=",", fmt="%.12g")
    manifest = dict(run=selected["id"], checkpoint_sha256=selected["sha256"],
                    model_sha256=sha256(output / "cnn.bin"), replay_sha256=sha256(output / "replay.csv"),
                    normalization_sha256=data.provenance["training_artifact_hashes"]["normalization.json"],
                    preprocessing_version="preprocessing-v1", channels=list(CHANNELS), classes=list(CLASSES),
                    input_shape=[1, 128, 6], output="six logits", runtime="HAR1 Java float32 CNN",
                    replay_source="First validation window per label in partition order, converted to phone units")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=ROOT / "docs/experiments/desktop-v1/freeze.json")
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/prepared/uci-har-v1")
    parser.add_argument("--output", type=Path, default=ASSETS)
    args = parser.parse_args()
    export(args.freeze, args.data, args.output)
