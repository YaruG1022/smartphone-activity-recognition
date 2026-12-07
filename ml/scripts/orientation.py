"""Fine-tune the bundled CNN for waist phones rotated in the plane of the screen.

Run with the supervised ML dependencies installed. Only train/validation data are
read during fit. Positive angles rotate both sensor triads around the screen normal.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.nn import functional as F

from demo import ASSETS, DemoCNN
from harss_supervised.data import load_training_data

ROOT = Path(__file__).resolve().parents[2]
ANGLES = (0, 90, 180, 270)
SEED = 573


class PocketCNN(nn.Module):
    """Train the same folded layers, pooling and head that the phone executes."""

    def __init__(self, source):
        super().__init__()
        layers = []
        for weight, bias in source.blocks:
            out_ch, in_ch, width = weight.shape
            conv = nn.Conv1d(in_ch, out_ch, width, padding=width // 2)
            conv.load_state_dict({"weight": torch.tensor(weight), "bias": torch.tensor(bias)})
            layers.extend([conv, nn.ReLU(), nn.MaxPool1d(2)])
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(128, 6)
        self.head.load_state_dict({"weight": torch.tensor(source.head), "bias": torch.tensor(source.bias)})

    def forward(self, standardized):
        z = self.layers(standardized.transpose(1, 2))
        return self.head(torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1))


def rotated(x, radians, mean, scale):
    # Work in physical units. Accelerometer and gyro must undergo the same rotation.
    raw = x * scale + mean
    cos, sin = torch.cos(radians), torch.sin(radians)
    out = raw.clone()
    for i in (0, 3):
        out[:, :, i] = cos * raw[:, :, i] - sin * raw[:, :, i + 1]
        out[:, :, i + 1] = sin * raw[:, :, i] + cos * raw[:, :, i + 1]
    return (out - mean) / scale


@torch.no_grad()
def scores(model, x, y, mean, scale):
    result = {}
    for angle in ANGLES:
        radians = torch.tensor(np.deg2rad(angle), dtype=x.dtype)
        labels = []
        for batch in x.split(128):
            inputs = rotated(batch, radians, mean, scale) if angle else batch
            labels.extend(model(inputs).argmax(1).tolist())
        result[angle] = {
            "accuracy": float(np.mean(labels == y)),
            "macro_f1": float(f1_score(y, labels, average="macro")),
            "confusion": confusion_matrix(y, labels, labels=range(6)).tolist(),
        }
    return result


def write_assets(model, source, validation, directory, epoch):
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "cnn.bin"
    with binary.open("wb") as out:
        out.write(b"HAR1")
        out.write(np.array([source.mean, source.scale], dtype=">f8").tobytes())
        for layer in (model.layers[0], model.layers[3], model.head):
            for param in (layer.weight, layer.bias):
                out.write(param.detach().numpy().astype(">f4").tobytes())
    indices = [np.flatnonzero(validation.y == label)[0] for label in range(6)]
    x = validation.x[indices]
    with torch.no_grad():
        logits = model(torch.from_numpy(x)).numpy()
    raw = x.astype(float) * source.scale + source.mean
    raw[:, :, :3] *= 9.80665
    rows = np.column_stack([np.arange(6), validation.source_row[indices], logits, raw.reshape(6, -1)])
    replay = directory / "replay.csv"
    with replay.open("w", encoding="ascii", newline="\n") as out:
        np.savetxt(out, rows, delimiter=",", fmt="%.12g")
    manifest = dict(source.manifest)
    manifest["parent_checkpoint_sha256"] = manifest.pop("checkpoint_sha256")
    manifest.update(run=f"orientation/seed{SEED}/epoch{epoch}", parent_model_sha256=source.manifest["model_sha256"],
                    model_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    replay_sha256=hashlib.sha256(replay.read_bytes()).hexdigest())
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def fit(args, source, mean, scale):
    data = load_training_data(args.data)
    if data.provenance["training_artifact_hashes"]["normalization.json"] != source.manifest["normalization_sha256"]:
        raise ValueError("Prepared data normalization differs from source model")
    x, y = torch.from_numpy(data.train.x), torch.from_numpy(data.train.y).long()
    val = torch.from_numpy(data.validation.x)
    original = PocketCNN(source).eval()
    net = copy.deepcopy(original)
    with torch.no_grad():
        target = torch.cat([original(b) for b in x.split(128)])
    opt = torch.optim.AdamW(net.parameters(), lr=0.0008)
    best = -1
    for epoch in range(1, 25):
        for idx in torch.randperm(len(y)).split(96):
            raw = x[idx]
            angles = (torch.rand(len(idx), 1) * 2 - 1) * torch.pi
            shifted = rotated(raw, angles, mean, scale)
            clean, augmented = net(torch.cat([raw, shifted])).chunk(2)
            # Preserve the base classifier on familiar inputs while learning the new views.
            stability = F.kl_div((clean / 2).log_softmax(1), (target[idx] / 2).softmax(1),
                                 reduction="batchmean") * 4
            loss = F.cross_entropy(augmented, y[idx]) + 0.5 * F.cross_entropy(clean, y[idx]) + stability
            opt.zero_grad()
            loss.backward()
            opt.step()
        measures = scores(net, val, data.validation.y, mean, scale)
        robust = np.mean([measures[a]["macro_f1"] for a in ANGLES[1:]])
        score = (measures[0]["macro_f1"] + robust) / 2
        print(f"epoch {epoch:2d}  original F1 {measures[0]['macro_f1']:.4f}  rotated F1 {robust:.4f}", flush=True)
        if score > best:
            best = score
            write_assets(net, source, data.validation, args.variant, epoch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "evaluate"])
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/prepared/uci-har-v1")
    parser.add_argument("--variant", type=Path, default=ROOT / "mobile/variants/orientation")
    args = parser.parse_args()
    if args.variant.resolve() == ASSETS.resolve():
        parser.error("Choose a separate output directory for the experimental weights")
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    source = DemoCNN()
    mean, scale = [torch.from_numpy(a.astype(np.float32)) for a in (source.mean, source.scale)]
    if args.action == "fit":
        fit(args, source, mean, scale)
    else:
        manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
        digest = hashlib.sha256((args.data / "test.npz").read_bytes()).hexdigest()
        if digest != manifest["artifacts"]["test.npz"]:
            raise ValueError("Test windows differ from the prepared manifest")
        with np.load(args.data / "test.npz") as d:
            x, y = torch.from_numpy(d["x"]), d["y"]
        for name, classifier in [("baseline", source), ("variant", DemoCNN(args.variant))]:
            result = scores(PocketCNN(classifier).eval(), x, y, mean, scale)
            print(json.dumps({"model": name, "angles_degrees": result}))


if __name__ == "__main__":
    main()
