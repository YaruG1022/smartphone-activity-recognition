import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from demo import ASSETS, replay, score_sessions


class SubmissionDemoTests(unittest.TestCase):
    def test_six_exported_windows_match_frozen_logits(self):
        rows = replay()
        self.assertEqual(len(rows), 6)
        self.assertLess(max(row["max_logit_error"] for row in rows), 1e-4)

    def test_recording_round_trip_and_purpose_guard(self):
        # A synthetic export with the same asynchronous delivery pattern as the recorder.
        sample = np.loadtxt(ASSETS / "replay.csv", delimiter=",")[0]
        values = sample[8:].reshape(128, 6)
        origin = 2_000_000_000
        meta = {"schema_version": "sensor-record-v1", "session_id": "fixture", "participant_id": "test",
                "placement": "waist", "orientation": "portrait", "device_model": "fixture",
                "os_version": "fixture", "activity_id": 1, "purpose": "final_test",
                "accelerometer_unit": "m/s^2", "gyroscope_unit": "rad/s", "requested_sampling_hz": 50,
                "stable_start_ns": origin, "stable_end_ns": origin + 127 * 20_000_000}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "metadata.json").write_text(json.dumps(meta))
            with (path / "events.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["timestamp_ns", "sensor", "x", "y", "z", "accuracy"])
                for i, row in enumerate(values):
                    for name, xyz in (("accelerometer", row[:3]), ("gyroscope", row[3:])):
                        writer.writerow([origin + i * 20_000_000, name, *xyz, 3])
            (path / "predictions.csv").write_text(
                f"window_start_ns,predicted_activity_id,inference_ms\n{origin},{sample[2:8].argmax()+1},1\n")
            with self.assertRaises(ValueError):
                score_sessions([path], "development")
            scored = score_sessions([path], "final_test")
            self.assertEqual(scored["sessions"][0]["matching_predictions"], 1)
            self.assertEqual(scored["pooled_window_metrics"]["accuracy"], 1)

            meta.update(purpose="quick_check", activity_id=None)
            (path / "metadata.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                score_sessions([path], "final_test")
            quick = score_sessions([path], "quick_check")
            self.assertIsNone(quick["pooled_window_metrics"])
            self.assertEqual(quick["sessions"][0]["matching_predictions"], 1)
            meta["activity_id"] = 1
            (path / "metadata.json").write_text(json.dumps(meta))
            self.assertEqual(score_sessions([path], "quick_check")["sessions"][0]["accuracy"], 1)
