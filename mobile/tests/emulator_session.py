"""Exercise an installed HARSS APK on an Android emulator and validate the exported session."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "ml/scripts"), str(ROOT / "ml/src")]
from demo import DemoCNN, score_sessions


def adb(*args):
    return subprocess.check_output(["adb", "-e", *map(str, args)], timeout=30)


def screen():
    report = adb("shell", "uiautomator", "dump", "/sdcard/harss-test-ui.xml")
    if b"dumped to:" not in report:
        raise RuntimeError("Could not capture current Android UI: " + report.decode())
    return ET.fromstring(adb("exec-out", "cat", "/sdcard/harss-test-ui.xml"))


def find(match):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        root = screen()
        for node in root.iter("node"):
            if match(node.attrib):
                return node.attrib
        time.sleep(0.4)
    raise RuntimeError("UI element missing. Visible text: " +
                       str([e.get("text") for e in root.iter("node") if e.get("text")]))


def tap(node):
    left, top, right, bottom = map(int, re.findall(r"\d+", node["bounds"]))
    x, y = (left + right) // 2, (top + bottom) // 2
    print(f"Touch {node['text']!r} at {x}, {y}", flush=True)
    adb("shell", "input", "touchscreen", "swipe", x, y, x, y, 120)


def tap_text(label):
    tap(find(lambda n: n["text"].casefold() == label.casefold() and n["enabled"] == "true"))


def tap_until(label, arrived):
    # Re-read the layout after each gesture. Retry only while the original
    # control is still visible, so a delayed transition cannot tap the next screen.
    for _ in range(4):
        nodes = [node.attrib for node in screen().iter("node")]
        if any(arrived(node) for node in nodes):
            return
        source = next((n for n in nodes if n["text"].casefold() == label.casefold() and n["enabled"] == "true"), None)
        if source:
            tap(source)
        time.sleep(0.5)
    find(arrived)


def set_sensor(name, value):
    response = adb("emu", "sensor", "set", name, value).decode().strip()
    if "KO" in response or "OK" not in response:
        raise RuntimeError(f"Emulator sensor {name}: {response}")


def run(seconds, output):
    session = "emu-" + str(int(time.time()))
    adb("shell", "am", "start", "-S", "-W", "-n", "edu.wsu.harss/.MainActivity")
    tap_until("Replay demo", lambda n: n["text"].count("max error") == 6)
    replay = find(lambda n: n["text"].count("max error") == 6)["text"]
    print(replay, flush=True)
    (output / "replay.png").write_bytes(adb("exec-out", "screencap", "-p"))

    set_sensor("acceleration", "0:0:9.81")
    set_sensor("gyroscope", "0:0:0")
    tap_until("Start recognition", lambda n: n["text"].casefold() == "stop")
    find(lambda n: n["text"] in {"Walking", "Walking upstairs", "Walking downstairs", "Standing", "Sitting", "Lying down"})
    tap_text("Stop")
    find(lambda n: n["text"] == "Actual activity: Unlabeled")
    tap_text("Label activity (optional)")
    tap_text("Standing")
    find(lambda n: n["text"] == "Actual activity: Standing")
    tap_text("Done")
    tap_text("Experiment mode")

    tap(find(lambda n: n["class"] == "android.widget.EditText" and n["text"] == ""))
    adb("shell", "input", "text", session)
    adb("shell", "input", "keyevent", "KEYCODE_BACK")
    set_sensor("acceleration", "0:0:9.81")
    set_sensor("gyroscope", "0:0:0")
    tap_text("Start recording")
    started = time.monotonic()
    classes = set(DemoCNN().manifest["classes"])
    find(lambda n: n["class"] == "android.widget.TextView" and n["text"] in classes
         and n["resource-id"] != "android:id/text1" and n.get("clickable") == "false")
    for step in range(1, 5):
        # Different virtual sensor readings let us verify they reach the exported event stream.
        time.sleep(max(0, started + seconds * step / 5 - time.monotonic()))
        set_sensor("acceleration", ("9.81:0:0", "0:9.81:0")[step % 2])
        set_sensor("gyroscope", ("0.4:0:0", "0:0.6:0")[step % 2])
        print(f"Recording virtual sensor data ({time.monotonic()-started:.0f} s)", flush=True)
    time.sleep(max(0, started + seconds - time.monotonic()))
    (output / "live.png").write_bytes(adb("exec-out", "screencap", "-p"))
    tap_text("Stop and save")
    find(lambda n: n["text"].startswith("Session saved."))
    tap_text("Export a saved session")
    tap_text(session)
    tap(find(lambda n: n["enabled"] == "true" and
             (n["text"].casefold() == "save" or n["resource-id"].endswith(":id/button_save"))))
    find(lambda n: n["text"] == "Exported " + session)
    matches = adb("shell", "find", "/storage/emulated/0", "-name", session + ".zip",
                  "2>/dev/null", "||", "true").decode().splitlines()
    if len(matches) != 1:
        raise RuntimeError(f"Expected one exported archive, found {matches}")
    archive = output / (session + ".zip")
    adb("pull", matches[0].strip(), archive)
    with ZipFile(archive) as bundle:
        for name in ("metadata.json", "events.csv", "predictions.csv"):
            (output / name).write_bytes(bundle.read(name))
    meta = json.loads((output / "metadata.json").read_text())
    result = score_sessions([output], "development")["sessions"][0]
    with (output / "events.csv").open(newline="") as stream:
        peaks = {sensor: 0. for sensor in ("accelerometer", "gyroscope")}
        for row in csv.DictReader(stream):
            peaks[row["sensor"]] = max(peaks[row["sensor"]], abs(float(row["x"])), abs(float(row["y"])))
    n = meta["windows"]
    duration = (meta["stable_end_ns"] - meta["stable_start_ns"]) / 1e9
    if duration < seconds - 2 or n < 3 or peaks["gyroscope"] < .3 or peaks["accelerometer"] < 8:
        raise RuntimeError(f"Short or unchanged recording: {duration=}, {n=}, {peaks=}")
    for key in ("live_windows", "complete_windows", "matched_windows", "matching_predictions"):
        if result[key] != n:
            raise RuntimeError(f"{key}={result[key]}, expected {n}")
    summary = {"input": "virtual accelerometer and gyroscope", "android_api":
               adb("shell", "getprop", "ro.build.version.sdk").decode().strip(),
               "build_sha": os.environ.get("GITHUB_SHA"), "recorded_seconds": duration,
               "replay": replay, "offline_matching_windows": n, "sensor_axis_peaks": peaks,
               "timing": result["timing"], "session_metadata": meta}
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print("EMULATOR_RESULT " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=35)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.seconds < 15:
        parser.error("Use at least 15 seconds to allow multiple full windows")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        run(args.seconds, args.output)
    except Exception:
        (args.output / "failure.png").write_bytes(adb("exec-out", "screencap", "-p"))
        (args.output / "failure-logcat.txt").write_bytes(adb("logcat", "-d", "-t", "400"))
        raise
