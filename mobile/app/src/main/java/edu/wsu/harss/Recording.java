package edu.wsu.harss;

import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.os.Build;
import android.os.Debug;
import android.os.SystemClock;

import org.json.JSONObject;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

/** Files stay private until the user exports a completed session. */
final class Recording implements Closeable {
    private final File dir;
    private final BufferedWriter events, predictions;
    private final JSONObject metadata = new JSONObject();
    private final WindowStream stream;
    private final long[] first = {-1, -1}, last = {-1, -1}, count = new long[2], gaps = new long[2];
    private final ArrayList<Double> latency = new ArrayList<>();
    private long peakPssKb;
    String prediction = "Waiting for a complete window";
    final boolean blind;
    final int[] predictionCounts = new int[Classifier.LABELS.length];
    int latestClass = -1;

    Recording(File dir, String participant, String purpose, int activity, Classifier model,
              String pocketSide, String phoneTop, String screenFace) throws Exception {
        if (!dir.mkdir()) throw new IOException("Session ID already exists or storage is unavailable");
        this.dir = dir;
        blind = purpose.equals("final_test");
        metadata.put("schema_version", "sensor-record-v1").put("session_id", dir.getName())
            .put("participant_id", participant).put("purpose", purpose)
            .put("activity_id", activity == 0 ? JSONObject.NULL : activity)
            .put("device_model", Build.MANUFACTURER + " " + Build.MODEL).put("os_version", Build.VERSION.RELEASE)
            .put("placement", "waist").put("orientation", "portrait, top toward head, screen outward")
            .put("accelerometer_unit", "m/s^2").put("gyroscope_unit", "rad/s").put("requested_sampling_hz", 50);
        boolean pocketMode = pocketSide != null;
        if (pocketMode) {
            metadata.put("placement", "unspecified".equals(pocketSide) ? "unspecified" : pocketSide + "_front_pocket")
                .put("orientation", "top " + phoneTop + ", screen " + screenFace)
                .put("phone_top", phoneTop).put("screen_face", screenFace).put("inference_mode", "pocket-v2");
        }
        events = writer("events.csv");
        predictions = writer("predictions.csv");
        events.write("timestamp_ns,sensor,x,y,z,accuracy\n");
        predictions.write("window_start_ns,predicted_activity_id,inference_ms\n");
        stream = new WindowStream((start, window) -> {
            long before = SystemClock.elapsedRealtimeNanos();
            int index = Classifier.top(pocketMode
                ? model.predictPocket(window, "down".equals(phoneTop), "inward".equals(screenFace))
                : model.predict(window));
            double ms = (SystemClock.elapsedRealtimeNanos() - before) / 1e6;
            latency.add(ms);
            latestClass = index;
            predictionCounts[index]++;
            try {
                predictions.write(start + "," + (index + 1) + "," + ms + "\n");
            } catch (IOException error) { throw new UncheckedIOException(error); }
            if (latency.size() == 1 || latency.size() % 10 == 0)
                peakPssKb = Math.max(peakPssKb, Debug.getPss());
            prediction = blind ? "Recording final-test session" : Classifier.LABELS[index];
        });
    }

    private BufferedWriter writer(String name) throws IOException {
        return Files.newBufferedWriter(new File(dir, name).toPath(), StandardCharsets.UTF_8);
    }

    void accept(SensorEvent e) throws IOException {
        int s = e.sensor.getType() == Sensor.TYPE_ACCELEROMETER ? 0 : 1;
        double[] xyz = {e.values[0], e.values[1], e.values[2]};
        if (e.timestamp <= last[s] || !Double.isFinite(xyz[0]) || !Double.isFinite(xyz[1])
                || !Double.isFinite(xyz[2])) throw new IOException("Invalid sensor reading");
        if (count[s]++ == 0) first[s] = e.timestamp;
        else if (e.timestamp - last[s] > 100_000_000L) gaps[s]++;
        last[s] = e.timestamp;
        String sensor = s == 0 ? "accelerometer" : "gyroscope";
        events.write(e.timestamp + "," + sensor + "," + xyz[0] + "," + xyz[1] + "," + xyz[2] + "," + e.accuracy + "\n");
        stream.add(s == 0, e.timestamp, xyz);
    }

    void finish() throws Exception {
        close();
        if (latency.isEmpty()) throw new IOException("No complete window. Record a longer session with both sensors.");
        // Include the original first reading from each sensor for offline interpolation.
        metadata.put("stable_start_ns", Math.min(first[0], first[1])).put("stable_end_ns", Math.max(last[0], last[1]));
        for (int i = 0; i < 2; i++) {
            String sensor = i == 0 ? "accelerometer" : "gyroscope";
            metadata.put(sensor + "_mean_hz", (count[i] - 1) * 1e9 / (last[i] - first[i]))
                .put(sensor + "_gaps_over_100ms", gaps[i]);
        }
        int windows = latency.size();
        // Exclude the first inference from warm timing when additional windows exist.
        if (windows > 1) latency.remove(0);
        Collections.sort(latency);
        metadata.put("windows", windows).put("timed_windows", latency.size())
            .put("inference_ms_median", (latency.get((latency.size()-1)/2) + latency.get(latency.size()/2))/2)
            .put("inference_ms_p95", latency.get((int)Math.ceil(.95 * latency.size())-1))
            .put("sampled_peak_pss_kb", peakPssKb);
        if ("quick_check".equals(metadata.getString("purpose"))) {
            metadata.put("prediction_counts", new org.json.JSONArray(predictionCounts));
        }
        writeMetadata(dir, metadata);
    }

    static JSONObject readMetadata(File dir) throws Exception {
        byte[] bytes = Files.readAllBytes(new File(dir, "metadata.json").toPath());
        return new JSONObject(new String(bytes, StandardCharsets.UTF_8));
    }

    static void labelQuickCheck(File dir, int activity) throws Exception {
        JSONObject saved = readMetadata(dir);
        if (!"quick_check".equals(saved.getString("purpose")) || activity < 0 || activity > Classifier.LABELS.length)
            throw new IOException("Invalid quick-check label");
        saved.put("activity_id", activity == 0 ? JSONObject.NULL : activity);
        writeMetadata(dir, saved);
    }

    private static void writeMetadata(File dir, JSONObject value) throws Exception {
        File temp = new File(dir, "metadata.tmp");
        Files.write(temp.toPath(), value.toString(2).getBytes(StandardCharsets.UTF_8));
        Files.move(temp.toPath(), new File(dir, "metadata.json").toPath(),
                   StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
    }

    @Override public void close() throws IOException {
        try { events.close(); } finally { predictions.close(); }
    }

    static void export(File dir, OutputStream destination) throws IOException {
        try (ZipOutputStream zip = new ZipOutputStream(destination)) {
            for (String name : new String[]{"metadata.json", "events.csv", "predictions.csv"}) {
                zip.putNextEntry(new ZipEntry(name));
                Files.copy(new File(dir, name).toPath(), zip);
                zip.closeEntry();
            }
        }
    }
}
