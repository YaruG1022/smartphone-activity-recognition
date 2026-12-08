package edu.wsu.harss;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.Locale;

public final class Replay {
    public static String run(Classifier model, InputStream source) throws IOException {
        StringBuilder report = new StringBuilder();
        int count = 0;
        try (BufferedReader in = new BufferedReader(new InputStreamReader(source, StandardCharsets.UTF_8))) {
            String line;
            while ((line = in.readLine()) != null) {
                String[] fields = line.split(",");
                if (fields.length != 776) throw new IOException("Incomplete replay row");
                final int label = Integer.parseInt(fields[0]);
                if (label != count++) throw new IOException("Unexpected class order");
                float[] expected = new float[6];
                for (int c = 0; c < 6; c++) expected[c] = Float.parseFloat(fields[2 + c]);
                int[] emitted = {0};
                WindowStream stream = new WindowStream((start, raw) -> {
                    emitted[0]++;
                    float[] got = model.predict(raw);
                    double maxError = 0;
                    for (int c = 0; c < 6; c++) {
                        double error = Math.abs(got[c] - expected[c]);
                        maxError = Math.max(maxError, error);
                        if (!(error <= 1e-4 + 1e-3 * Math.abs(expected[c])))
                            throw new IllegalStateException("Replay logits differ from PyTorch");
                    }
                    if (Classifier.top(got) != Classifier.top(expected))
                        throw new IllegalStateException("Replay prediction differs");
                    report.append(String.format(Locale.US, "%s → %s  (max error %.2g)%n",
                        Classifier.LABELS[label], Classifier.LABELS[Classifier.top(got)], maxError));
                });
                for (int t = 0; t < 128; t++) {
                    for (int s = 0; s < 2; s++) {
                        double[] xyz = new double[3];
                        for (int i = 0; i < 3; i++)
                            xyz[i] = Double.parseDouble(fields[8 + 6*t + 3*s + i]);
                        stream.add(s == 0, 20_000_000L * t, xyz);
                    }
                }
                if (emitted[0] != 1) throw new IOException("Incomplete replay window");
            }
        }
        if (count != 6) throw new IOException("Expected six validation windows");
        return report.toString();
    }

    public static void main(String[] args) throws IOException {
        File assets = new File(args[0]);
        Classifier model = new Classifier(new FileInputStream(new File(assets, "cnn.bin")));
        System.out.print(run(model, new FileInputStream(new File(assets, "replay.csv"))));
    }
}
