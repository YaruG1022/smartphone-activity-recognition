# Waist-pocket orientation experiment

The experimental CNN recognizes the same six activities with the same 128-sample input and Android inference code. Fine-tuning rotates accelerometer and gyroscope signals together around the screen normal. This models a change between portrait and landscape while the screen keeps facing the same way.

## Try the model

From the repository root, run `python mobile/build.py --orientation --replay` to check the six validation fixtures against the Java classifier. Run `python mobile/build.py --orientation` with the Android SDK and JDK configured to build `mobile/build/harss-orientation.apk`. The experimental app appears as **HARSS Orientation** with its own package and recordings. To install the signed APK on a connected test device, run `adb install -r mobile/build/harss-orientation.apk`.

## Reproduce the experiment

Install the supervised dependencies and prepare UCI HAR following the ML guide. Then run:

```sh
python ml/scripts/orientation.py fit
python ml/scripts/orientation.py evaluate
```

The fit starts from the bundled full-label pretrained CNN. It samples one angle uniformly from −180° to +180° per training window and applies it at every time step before standardization. The loss combines classification on rotated and original windows with a distillation term on the original windows. Training uses seed 573 and 24 epochs. The checkpoint score gives equal weight to original validation macro-F1 and the mean macro-F1 for 90°, 180° and 270° rotations. Epoch 23 had the highest score.

The evaluation command prints six-class accuracy, macro-F1 and confusion matrices for each angle on the same 2,947 official test windows. The rotated views reuse those windows. They measure sensitivity to a change of axes under a fixed mounting assumption. Hand motion, changes in mounting position and screen-inward placement require separate evaluation.
