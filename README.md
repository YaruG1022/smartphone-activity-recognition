# Smartphone Activity Recognition (HARSS)

HARSS uses the accelerometer and gyroscope in a smartphone to recognize six activities: walking, walking upstairs, walking downstairs, sitting, standing and lying down. The project studies whether pretraining a small CNN on unlabeled motion signals helps it recognize activities from people outside the training set.

## Run the demo

The complete course project is on the [main branch](https://github.com/YaruG1022/smartphone-activity-recognition/tree/main). For a fresh checkout, use:

```sh
git clone --branch main https://github.com/YaruG1022/smartphone-activity-recognition.git
cd smartphone-activity-recognition
```

From the repository root, install NumPy in a Python 3.10+ environment and run:

```sh
python -m pip install "numpy>=1.26,<3"
python ml/scripts/demo.py
```

The repository includes the selected CNN, training normalization statistics and one UCI validation window per activity. The demo prints the activity label, prediction and maximum difference from the original PyTorch scores. Five of the six examples match their activity labels. The standing example is classified as sitting by both implementations.

| Task | Entry point |
| --- | --- |
| Run the classroom demo and inspect the results | [Project demo notebook](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/ml/notebooks/03_project_demo.ipynb) |
| Build the app, record motion and export a session | [Android guide](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/mobile/README.md) |
| Prepare UCI data, train models and run tests | [ML guide](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/ml/README.md) |
| Inspect the model selection and official test results | [Desktop experiments](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/docs/experiments/desktop-v1/README.md) |
| Inspect the Android integration test and measurements | [Emulator evaluation](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/docs/experiments/android-emulator-v1/README.md) |

## Data and experiments

Each input contains 128 time steps from six sensor channels at 50 Hz, covering 2.56 seconds. We kept participants separate across training (16 people, 5,658 windows), validation (5 people, 1,694 windows) and official testing (9 people, 2,947 windows). We fitted the normalization on training data and froze the selected checkpoint before scoring the test set. Data source: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

| Supervised model | Official test accuracy | Official test macro-F1 |
| --- | ---: | ---: |
| Logistic regression | 83.20% | 0.8288 |
| 1D CNN | 91.04% | 0.9108 |
| GRU | 88.72% | 0.8863 |
| CNN–GRU | 90.67% | 0.9068 |

The neural model rows average three training seeds. Logistic regression uses one fit. To test masked pretraining, we compared the same CNN with and without pretraining at 10%, 25% and 100% labeled training data. Pretraining improved average validation macro-F1 at all three budgets. On the official test set the paired mean changes were −0.36, −0.71 and −0.23 percentage points, respectively.

The single checkpoint selected by validation was the full-label pretrained CNN (seed 572). It achieved **92.09% accuracy and 0.9211 macro-F1** on the official test set. [Selection record](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/docs/experiments/desktop-v1/freeze.json) · [Per-run results and confusion matrices](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/docs/experiments/desktop-v1/test-results.json)

The [SimCLR experiment](docs/experiments/simclr-v1/README.md) compares contrastive pretraining with both controls. Three-seed mean test macro-F1 was 0.8987, 0.8966 and 0.9225 at 10%, 25% and 100% labels.

## Android recognition and verification

The app records raw accelerometer and gyroscope events, aligns them to 50 Hz and updates the activity prediction every 1.28 seconds once a complete window is available. Exporting a session produces a ZIP with raw events, timestamped predictions and device measurements. The desktop scorer can reconstruct the windows and compare predictions by timestamp.

On an Android 15 Pixel 7 emulator, the app recorded continuously for **602.12 seconds**. All **469** live predictions matched offline reconstruction. Median CNN inference took **0.823 ms** and the 95th percentile was **0.930 ms** on that emulator. Recognition accuracy on human activities requires independently labeled physical-phone recordings. [Emulator run and evidence](https://github.com/YaruG1022/smartphone-activity-recognition/actions/runs/47724124526)

## Reproduce the checks

To run the Python test suite, install the training dependencies in a virtual environment:

```sh
python -m pip install -e "./ml[supervised]"
python -m unittest discover -s ml/tests -v
```

To replay the six examples through the Java code used by the app, install a JDK, set `JAVA_HOME`, and run `python mobile/build.py --replay`. To build the APK, follow the [Android SDK setup](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/mobile/README.md). The [shared contracts](https://github.com/YaruG1022/smartphone-activity-recognition/blob/main/contracts/README.md) define units, channel order, windowing and output labels.

## Project documentation

See the [ML guide](ml/README.md) for training and evaluation, and the [Android guide](mobile/README.md) for the phone demo.
The [development roadmap](docs/development-roadmap.md) records the project milestones, acceptance criteria, and fallback plans.
