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

## Pocket experiment in app version 1.2

In HARSS Orientation, select the front pocket, phone top and screen direction before starting. The top points toward the head for **Up**, toward the feet for **Down**. **Inward** means the screen faces the leg. Use **Horizontal** for the landscape reference. Use **Unspecified** for any unknown setting. The app records these settings along with the activity. In simple mode, label each recording after stopping and export it. Experiment mode accepts the activity before recording.

The app applies the declared 180° rotations to both sensor triads before standardization. It uses top-up, screen-out as the reference. For gait, it averages the four in-plane quarter-turn logits only when all four views predict walking or stairs. Otherwise it uses the reference view. With unspecified settings it applies only the four-view gait rule. Pocket side is a recording label. A change of side can change the motion itself.

Use one phone, participant, pace and route within each comparison. Record a separate stable bout for level walking, ascending and descending stairs for every condition. Repeat each bout independently and keep the landscape run as a reference.

| Stage | Change | Hold fixed |
| --- | --- | --- |
| 1 | Top up and down | Same front pocket, screen outward |
| 2 | Screen inward and outward | Same pocket, repeat at both top directions |
| 3 | Left and right front pockets | Same phone top, screen face and activity |

Run `python ml/scripts/evaluate_pocket_pose.py` for the UCI coordinate check. On 2,947 official windows, the previous variant classified 2,667 reference, 2,245 top-down, 1,479 screen-in and 1,038 combined rotations correctly. With matching settings, the four versions each yielded 2,673 correct windows. These transformations reuse the same waist recordings.

For a new app export, unpack the ZIP and run `python ml/scripts/demo.py --purpose quick_check --session DIR`. Repeat `--session` for additional recordings. Each session reports placement, activity, baseline and updated accuracy, and agreement with on-device predictions. Compare left and right only within the same participant, activity and orientation. For the university's paired pocket recordings, run `python ml/scripts/evaluate_pocket_sides.py DATASET --output paired-pockets.csv`. The script uses the original left and right sensor streams with unspecified pose and reports level walking and each stair direction separately. See the [University of Twente sensor dataset](https://www.utwente.nl/en/eemcs/ps/research/dataset/) and Shoaib et al., *Fusion of Smartphone Motion Sensors for Physical Activity Recognition* (2014).
