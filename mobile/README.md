# Mobile

The Android app runs the frozen six-class CNN locally. It records raw events from the accelerometer and gyroscope, shows a prediction every 1.28 seconds after the first 128 samples, and exports a session ZIP. Inference uses a plain Java implementation with the batch-normalization parameters folded into the convolutions.

## Build and install

Use Python 3.10+, a JDK 17 or 21, Android SDK Platform 35 and Build Tools 35.0.0. Set `JAVA_HOME` to that JDK and `ANDROID_HOME` to the SDK. Install Android SDK Platform-Tools for the `adb` commands. From the repository root:

```sh
python mobile/build.py --replay
python mobile/build.py
adb install -r mobile/build/harss-demo.apk
```

The first command needs only Python and the JDK. It compiles the same model and windowing code used by Android and checks six examples against PyTorch. The second builds and verifies a locally signed demo APK using the SDK tools. Build output and the local signing key are under `mobile/build/`. The app runs on Android 8.0 or later. Installation via USB requires enabling USB debugging and authorizing the computer on the device.

## Demonstrate and record

The app opens in **Simple mode**. Wear the phone at your waist and tap **Start recognition**. After the first complete window, the large label shows the current prediction. Tap **Stop** to save. The result shows the recording duration and how many windows the model assigned to each activity. These windows overlap.

Tap **Test again** for a new recording or **Export recording** to save the current ZIP. Each recording gets a unique ID and starts unlabeled. If you did one activity throughout, use **Label activity (optional)** to record it. Leave mixed or unknown activity unlabeled. The label does not change the predictions. Previously saved recordings can be exported from **Experiment mode → Export a saved session**.

Use **Replay demo** on the home screen for the six bundled examples. To collect planned research sessions, open **Experiment mode** and follow the steps below.

1. Launch **HARSS** and press **Replay six benchmark examples**. Each row shows the true activity followed by the app prediction. This works without sensors.
2. For live recording, choose a unique session ID and its preassigned activity, anonymous participant, and purpose from [the session plan](../ml/configs/phone-sessions-v1.csv). Keep the phone at the waist, top toward head, screen outward. Start and stop during a stable activity. Both motion sensors are required.
3. Press **Start recording**. The first window takes about 2.56 seconds. Development sessions display predictions. Final-test sessions hide predictions during collection. Leaving the foreground stops the session. A session needs one complete window to be exportable. Use a fresh ID for each attempt.
4. Press **Stop and save**, then **Export a saved session** and choose a destination. Completed sessions remain in private app storage until the app is removed. The ZIP contains `events.csv`, `metadata.json` and `predictions.csv`. The metadata includes observed sensor rates, gaps, inference latency and sampled process PSS. The latency timer covers CNN inference. PSS is sampled periodically. Keep participant recordings outside Git.

## Score a phone session

For a simple-mode export, use `python ml/scripts/demo.py --purpose quick_check --session path/to/session` after installing the dependencies below. The scorer compares live and offline predictions for all windows. Only labeled sessions contribute to accuracy. Quick checks are kept separate from the planned development and final-test sessions.

Unpack the ZIP into its own folder. Run from the repository root:

```sh
python -m pip install -e "./ml[supervised]"
python ml/scripts/demo.py --session path/to/session
```

Repeat `--session` to pool sessions of the same purpose. Specify `--purpose final_test` to evaluate the reserved recordings after the method is frozen. Output includes accuracy, macro-F1, per-class metrics, a confusion matrix, timing diagnostics and how many time-matched offline predictions agree with the phone. The session plan documents the intended collection. Benchmark replay uses UCI windows and supplies no physical-device measurements.

## Rebuild the model assets

The [export manifest](app/src/main/assets/manifest.json) identifies the selected checkpoint, model checksum, class order and normalization. The assets contain the selected weights and six converted validation windows. They are sufficient for both desktop and Android demos. To regenerate them from the original local experiment artifacts:

```sh
python ml/scripts/export_mobile.py
```

For a reproduced training run, pass its own `--freeze` and `--data` paths. Replay samples derive from the [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) by Reyes-Ortiz and colleagues (CC BY 4.0). The exporter converts acceleration to phone units and stores PyTorch reference scores.
