"""Train SimCLR and evaluate validation-selected checkpoints against the published controls."""
import argparse
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from filelock import FileLock
import torch

from evaluate_frozen_test import load_official_test
from freeze_desktop_experiment import ROOT, frozen_text_sha256, read_json, verify_validation
from harss_data.source import sha256
from harss_ssl.classification import train_classifier
from harss_ssl.experiment import load_config, write_record
from harss_ssl.simclr import pretrain_simclr
from harss_ssl.subsets import labeled_subsets, subset_summary
from harss_supervised.data import load_training_data
from harss_supervised.metrics import classification_metrics
from harss_supervised.training import load_checkpoint, predict_neural

REFERENCE = ROOT / "docs/experiments/desktop-v1"


def fit(directory, output):
    data = load_training_data(directory)
    config = load_config(ROOT / "ml/configs/ssl-v1.json")
    reference = read_json(REFERENCE / "validation-results.json")
    lineage = reference["provenance"]["data"]
    required = ("training_artifact_hashes", "split_config_sha256", "preprocessing_version")
    if reference["config"] != config or any(lineage[k] != data.provenance[k] for k in required):
        raise ValueError("Training setup differs from the published controls")
    subsets = {(row["seed"], row["label_percent"]): row["source_rows_sha256"] for row in reference["subsets"]}
    output.mkdir(parents=True, exist_ok=False)
    runs, histories = [], {}
    for seed in config["seeds"]:
        pre = output / f"pretraining-seed{seed}"
        pre.mkdir()
        histories[seed] = pretrain_simclr(data.train.x, seed, config, pre)
        for percent, subset in labeled_subsets(data.train, config["label_percents"], seed).items():
            digest = subset_summary(subset, percent, seed)["source_rows_sha256"]
            if digest != subsets[seed, percent]:
                raise ValueError("Labeled subset differs from matched controls")
            folder = output / f"simclr-labels{percent:03d}-seed{seed}"
            folder.mkdir()
            record = train_classifier(data, subset, seed, config["classifier"], folder, method="simclr",
                                      percent=percent, encoder_path=pre / "encoder.pt")
            validation = verify_validation(record, folder, data.validation)
            runs.append({"seed": seed, "label_percent": percent, "best_epoch": record["best_epoch"],
                         "validation": validation, "checkpoint": folder.name + "/model.pt",
                         "sha256": record["artifacts"]["model.pt"], "subset_sha256": digest})
    write_record(output / "freeze.json", {"manifest_sha256": data.provenance["manifest_sha256"],
                                          "runs": runs, "pretraining_losses": histories})


def evaluate(directory, output):
    freeze = read_json(output / "freeze.json")
    reference = read_json(REFERENCE / "test-results.json")
    data = load_training_data(directory)
    if (freeze["manifest_sha256"] != data.provenance["manifest_sha256"]
            or reference["test_artifact_sha256"] != data.manifest["artifacts"]["test.npz"]):
        raise ValueError("Test comparison requires the same prepared data")
    config = load_config(ROOT / "ml/configs/ssl-v1.json")
    keys = [(r["seed"], r["label_percent"]) for r in freeze["runs"]]
    if sorted(keys) != sorted((s, b) for s in config["seeds"] for b in config["label_percents"]):
        raise ValueError("Expected all nine frozen fine-tuning runs")
    torch.set_num_threads(config["classifier"]["cpu_threads"])
    test = load_official_test(directory, data.manifest)
    runs = []
    for run in freeze["runs"]:
        path = output / run["checkpoint"]
        if sha256(path) != run["sha256"]:
            raise ValueError(f"Frozen checkpoint changed: {path}")
        model, metadata = load_checkpoint(path)
        if (metadata["data_provenance"] != data.provenance or metadata["method"] != "simclr"
                or any(metadata[k] != run[k] for k in ("seed", "label_percent", "best_epoch"))):
            raise ValueError(f"Frozen checkpoint metadata mismatch: {path}")
        metrics = classification_metrics(test.y, predict_neural(model, test.x).argmax(axis=1))
        runs.append({**run, "test": metrics})
    controls = [r for r in reference["runs"] if r["group"] == "self_supervised"]
    summary = []
    for percent in config["label_percents"]:
        for method in ("scratch", "pretrained", "simclr"):
            source = runs if method == "simclr" else [r for r in controls if r["method"] == method]
            group = [r for r in source if r["label_percent"] == percent]
            row = {"label_percent": percent, "method": method}
            for split in ("validation", "test"):
                row[split + "_macro_f1"] = mean(r[split]["macro_f1"] for r in group)
            summary.append(row)
            print(f"{percent:3}% {method:12} val={row['validation_macro_f1']:.4f} test={row['test_macro_f1']:.4f}")
    write_record(output / "test-results.json", {"freeze_sha256": frozen_text_sha256(output / "freeze.json"),
                 "test_sha256": data.manifest["artifacts"]["test.npz"], "runs": runs, "summary": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate"])
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/prepared/uci-har-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/outputs/simclr-v1")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output) + ".lock"):
        if args.stage == "evaluate":
            evaluate(args.data, args.output)
        else:
            if args.output.exists():
                parser.error("Fit requires a new output directory; evaluate an existing completed run.")
            with TemporaryDirectory(dir=args.output.parent) as temp:
                stage = Path(temp) / "run"
                fit(args.data, stage)
                stage.rename(args.output)
