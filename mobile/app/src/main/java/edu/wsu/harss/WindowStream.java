package edu.wsu.harss;

import java.util.ArrayDeque;

/** Align two asynchronous sensors to one 50 Hz grid and emit overlapping windows. */
final class WindowStream {
    interface Listener { void window(long startNs, double[][] raw); }
    private static final long PERIOD = 20_000_000L, MAX_GAP = 100_000_000L;
    private static final class Sample {
        final long time;
        final double[] value;
        Sample(long time, double[] value) { this.time = time; this.value = value; }
    }
    private final ArrayDeque<Sample> accel = new ArrayDeque<>(), gyro = new ArrayDeque<>();
    private final Listener listener;
    private final double[][] window = new double[128][];
    private long grid = -1;
    private int size = 0;
    WindowStream(Listener listener) { this.listener = listener; }

    void add(boolean acceleration, long time, double[] xyz) {
        ArrayDeque<Sample> queue = acceleration ? accel : gyro;
        if (!queue.isEmpty() && time <= queue.getLast().time)
            throw new IllegalArgumentException("Nonmonotonic sensor clock");
        queue.addLast(new Sample(time, xyz));
        if (queue.size() > 4096) throw new IllegalStateException("Sensor stream stalled");
        if (accel.isEmpty() || gyro.isEmpty()) return;
        if (grid < 0) grid = Math.max(accel.getFirst().time, gyro.getFirst().time);
        long end = Math.min(accel.getLast().time, gyro.getLast().time);
        while (grid <= end) {
            double[] row = new double[6];
            if (sample(accel, grid, row, 0) && sample(gyro, grid, row, 3)) {
                window[size++] = row;
                if (size == 128) {
                    listener.window(grid - 127 * PERIOD, window);
                    System.arraycopy(window, 64, window, 0, 64);
                    size = 64;
                }
            } else size = 0;
            grid += PERIOD;
        }
    }

    private static boolean sample(ArrayDeque<Sample> q, long time, double[] row, int offset) {
        Sample left = q.getFirst();
        while (q.size() > 1) {
            q.removeFirst();
            Sample right = q.getFirst();
            if (right.time > time) {
                q.addFirst(left);
                if (time != left.time && right.time - left.time > MAX_GAP) return false;
                double f = (double)(time - left.time) / (right.time - left.time);
                for (int i = 0; i < 3; i++)
                    row[offset + i] = left.value[i] + f * (right.value[i] - left.value[i]);
                return true;
            }
            left = right;
        }
        System.arraycopy(left.value, 0, row, offset, 3);
        return left.time == time;
    }
}
