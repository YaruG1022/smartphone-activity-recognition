# Android emulator evaluation

A Pixel 7 virtual device running Android 15 (API 35, x86-64) installed and launched the signed APK. The test used the foreground recording screen, changed both virtual motion sensors, stopped the session and saved its ZIP through the Android document picker. The desktop reader then reconstructed windows from the exported raw events and compared every time-matched prediction.

| Measurement | Short session | Ten-minute session |
| --- | ---: | ---: |
| Recorded duration (s) | 23.39 | 602.12 |
| Accelerometer events | 1,169 | 30,105 |
| Gyroscope events | 1,170 | 30,107 |
| Mean sampling rate for each sensor (Hz) | 50.0 | 50.0 |
| Observed sensor intervals over 100 ms | 0 | 0 |
| Matching offline / Android window predictions | 17 / 17 | 469 / 469 |
| Median CNN inference (ms) | 0.959 | 0.823 |
| 95th percentile CNN inference (ms) | 9.108 | 0.930 |
| Sampled peak process PSS (KiB) | 18,016 | 23,319 |

Timing excludes the first inference in each session and covers the CNN call. PSS was sampled periodically. The device and sensor timings describe this emulator run. Accuracy on human activities and performance on a physical phone require separate recordings.

The app also replayed six labeled UCI validation examples. All six predictions matched the frozen PyTorch model, with a maximum absolute logit difference of 0.0000029. Five matched their activity labels. Both implementations predicted sitting for the standing example.

An earlier test returned to the initial screen during virtual orientation changes. The recorder now uses portrait orientation for the fixed waist placement. The repeated test completed both sessions with changes to both sensors.

[Successful emulator run](https://github.com/YaruG1022/smartphone-activity-recognition/actions/runs/47724124526) · [Raw run summaries](results.json) · [Test script](../../../mobile/tests/emulator_session.py)
