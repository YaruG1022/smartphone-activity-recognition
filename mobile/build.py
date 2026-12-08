"""Build the demo with a JDK and the standard Android SDK command-line tools."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "app/src/main"
SRC = MAIN / "java/edu/wsu/harss"
BUILD = ROOT / "build"
WINDOWS = os.name == "nt"


def run(*args):
    subprocess.run([str(x) for x in args], check=True)


def jdk(name):
    home = os.environ.get("JAVA_HOME")
    path = Path(home, "bin", name + (".exe" if WINDOWS else "")) if home else shutil.which(name)
    if not path or not Path(path).is_file():
        raise SystemExit(f"Set JAVA_HOME to a JDK (missing {name}).")
    return path


def classes_jar(stage, sources, platform=None):
    classes = stage / "classes"
    classes.mkdir()
    options = ["--release", "11"] if platform is None else ["--release", "11", "-classpath", platform]
    run(jdk("javac"), "-encoding", "UTF-8", *options, "-d", classes, *sources)
    jar = stage / "classes.jar"
    with ZipFile(jar, "w") as bundle:
        for path in sorted(classes.rglob("*.class")):
            bundle.write(path, path.relative_to(classes).as_posix())
    return jar


def build(stage, assets, orientation):
    home = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    if not home:
        raise SystemExit("Set ANDROID_HOME to the Android SDK directory.")
    sdk = Path(home)
    tools = sdk / "build-tools/35.0.0"
    platform = sdk / "platforms/android-35/android.jar"
    exe = ".exe" if WINDOWS else ""
    manifest = MAIN / "AndroidManifest.xml"
    package_options = []
    if orientation:
        android = "{http://schemas.android.com/apk/res/android}"
        tree = ET.parse(manifest)
        tree.getroot().set(android + "versionCode", "3")
        tree.getroot().set(android + "versionName", "1.2")
        tree.find("application").set(android + "label", "HARSS Orientation")
        manifest = stage / "AndroidManifest.xml"
        tree.write(manifest, encoding="utf-8", xml_declaration=True)
        package_options = ["--rename-manifest-package", "edu.wsu.harss.orientation"]
    run(tools / ("aapt2" + exe), "link", "-I", platform, "--manifest", manifest,
        *package_options, "-A", assets, "-o", stage / "resources.apk")
    jar = classes_jar(stage, sorted(SRC.glob("*.java")), platform)
    run(jdk("java"), "-cp", tools / "lib/d8.jar", "com.android.tools.r8.D8",
        "--lib", platform, "--min-api", "26", "--output", stage, jar)
    with ZipFile(stage / "resources.apk", "a") as apk:
        apk.write(stage / "classes.dex", "classes.dex")
    run(tools / ("zipalign" + exe), "-f", "4", stage / "resources.apk", stage / "aligned.apk")
    key = BUILD / "demo.p12"
    if not key.exists():
        run(jdk("keytool"), "-genkeypair", "-keystore", stage / "demo.p12", "-storetype", "PKCS12",
            "-storepass", "android", "-alias", "demo", "-keyalg", "RSA", "-keysize", "2048",
            "-validity", "3650", "-dname", "CN=HARSS Local Demo")
        shutil.copyfile(stage / "demo.p12", key)
    signer = tools / "lib/apksigner.jar"
    signed = stage / ("harss-orientation.apk" if orientation else "harss-demo.apk")
    run(jdk("java"), "-jar", signer, "sign", "--ks", key, "--ks-pass", "pass:android",
        "--out", signed, stage / "aligned.apk")
    run(jdk("java"), "-jar", signer, "verify", "--verbose", signed)
    signed.replace(BUILD / signed.name)
    print(BUILD / signed.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Run the Android inference code on a desktop JDK")
    parser.add_argument("--orientation", action="store_true", help="Use the experimental waist-pocket CNN")
    args = parser.parse_args()
    assets = ROOT / "variants/orientation" if args.orientation else MAIN / "assets"
    BUILD.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BUILD) as temp:
        stage = Path(temp)
        if args.replay:
            sources = [SRC / (name + ".java") for name in ("Classifier", "WindowStream", "Replay")]
            jar = classes_jar(stage, sources + [ROOT / "tests/StreamCheck.java"])
            run(jdk("java"), "-cp", jar, "edu.wsu.harss.StreamCheck")
            run(jdk("java"), "-cp", jar, "edu.wsu.harss.Replay", assets)
        else:
            build(stage, assets, args.orientation)


if __name__ == "__main__":
    main()
