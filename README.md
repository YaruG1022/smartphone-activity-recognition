# HARSS

HARSS recognizes six activities from smartphone accelerometer and gyroscope readings. The experiments compare logistic regression, CNN, GRU and CNN-GRU classifiers on a subject-isolated UCI HAR split, then compare masked pretraining with training from scratch.

## Run the course demo

From the repository root, use Python 3.10+ and NumPy:

```sh
python -m pip install "numpy>=1.26,<3"
python ml/scripts/demo.py
```

The command classifies one recorded UCI validation window per activity and checks its six logits against the original PyTorch model. It runs offline after NumPy installation. Each line shows the activity label, prediction and maximum score difference. The standing example is classified as sitting.

- Open [the project demo notebook](ml/notebooks/03_project_demo.ipynb) to run the same inference and inspect the official benchmark results.
- Follow [the Android guide](mobile/README.md) to build the APK, run live recognition, export sensor logs, or score a session on the desktop.
- Follow [the ML guide](ml/README.md) for data preparation, training, evaluation, and tests. The [desktop experiment record](docs/experiments/desktop-v1/README.md) gives the frozen selection and scores.

The selected pretrained CNN scored **92.09% accuracy and 0.9211 macro-F1** on the 2,947 official UCI test windows. Phone accuracy requires separate labeled recordings.

## Repository structure

```text
mobile/       Android app: sensor recording, preprocessing, inference, and UI
ml/           Python data preparation, training, evaluation, and model export
contracts/    Shared sensor-data and model-input specifications
testdata/     Small, fixed samples for cross-platform replay tests
docs/         Architecture notes, research, and experiment records
```

The Android application and its frozen demo model are in `mobile/`. Training code belongs in
`ml/src/`, configuration files in `ml/configs/`, and Python tests in
`ml/tests/`. Keep large datasets and generated models out of Git unless a
specific artifact is needed for a reproducible release.
