package edu.wsu.harss;

import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;

/** Frozen 1D CNN. Convolution weights include the evaluation-time batch normalization. */
public final class Classifier {
    public static final String[] LABELS = {"WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
                                           "SITTING", "STANDING", "LAYING"};
    private final double[] mean = new double[6], scale = new double[6];
    private final float[] conv1, bias1, conv2, bias2, head, biasHead;

    public Classifier(InputStream source) throws IOException {
        try (DataInputStream in = new DataInputStream(new BufferedInputStream(source))) {
            if (in.readInt() != 0x48415231) throw new IOException("Expected HAR1 model");
            for (int i = 0; i < 6; i++) mean[i] = in.readDouble();
            for (int i = 0; i < 6; i++) scale[i] = in.readDouble();
            conv1 = read(in, 32 * 6 * 5);
            bias1 = read(in, 32);
            conv2 = read(in, 64 * 32 * 5);
            bias2 = read(in, 64);
            head = read(in, 6 * 128);
            biasHead = read(in, 6);
            if (in.read() != -1) throw new IOException("Unexpected model length");
        }
    }

    private static float[] read(DataInputStream in, int count) throws IOException {
        float[] result = new float[count];
        for (int i = 0; i < count; i++) result[i] = in.readFloat();
        return result;
    }

    // Cross-correlation, zero padding, ReLU and stride-two maximum pooling.
    private static float[][] block(float[][] x, float[] kernel, float[] bias) {
        int steps = x[0].length;
        float[][] out = new float[bias.length][steps / 2];
        for (int c = 0; c < bias.length; c++) {
            for (int t = 0; t < steps; t++) {
                float sum = bias[c];
                for (int k = 0; k < x.length; k++) {
                    int offset = (c * x.length + k) * 5;
                    for (int j = Math.max(0, 2 - t); j < Math.min(5, steps + 2 - t); j++)
                        sum += kernel[offset + j] * x[k][t + j - 2];
                }
                out[c][t / 2] = Math.max(out[c][t / 2], sum);
            }
        }
        return out;
    }

    /** Raw phone units in time-major order, with accelerometer before gyroscope. */
    public float[] predict(double[][] window) {
        float[][] x = new float[6][128];
        for (int t = 0; t < 128; t++)
            for (int c = 0; c < 6; c++) {
                double value = c < 3 ? window[t][c] / 9.80665 : window[t][c];
                x[c][t] = (float)((value - mean[c]) / scale[c]);
            }
        float[][] features = block(block(x, conv1, bias1), conv2, bias2);
        float[] pooled = new float[128];
        for (int c = 0; c < features.length; c++) {
            for (float v : features[c]) {
                pooled[c] += v;
                pooled[64 + c] = Math.max(pooled[64 + c], v);
            }
            pooled[c] /= features[c].length;
        }
        float[] logits = biasHead.clone();
        for (int c = 0; c < logits.length; c++)
            for (int i = 0; i < pooled.length; i++) logits[c] += head[c * 128 + i] * pooled[i];
        return logits;
    }

    /** Map a declared pocket pose to top-up, screen-out axes, then score gait views. */
    public float[] predictPocket(double[][] raw, boolean topDown, boolean screenIn) {
        double[][] view = new double[128][6];
        int topSign = topDown ? -1 : 1;
        int faceSign = screenIn ? -1 : 1;
        for (int t = 0; t < 128; t++) {
            for (int c = 0; c < 6; c += 3) {
                view[t][c] = raw[t][c] * topSign * faceSign;
                view[t][c + 1] = raw[t][c + 1] * topSign;
                view[t][c + 2] = raw[t][c + 2] * faceSign;
            }
        }
        float[] first = predict(view);
        if (top(first) >= 3) return first;
        float[] sum = first.clone();
        for (int turn = 1; turn < 4; turn++) {
            for (double[] row : view) {
                for (int c = 0; c < 6; c += 3) {
                    double x = row[c];
                    row[c] = -row[c + 1];
                    row[c + 1] = x;
                }
            }
            float[] scores = predict(view);
            if (top(scores) >= 3) return first;
            for (int i = 0; i < sum.length; i++) sum[i] += scores[i];
        }
        for (int i = 0; i < sum.length; i++) sum[i] /= 4;
        return sum;
    }

    public static int top(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
}
