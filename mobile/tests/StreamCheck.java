package edu.wsu.harss;

import java.util.ArrayList;
import java.util.List;

/** Independent check of asynchronous interpolation, stride, gap reset and large clocks. */
public final class StreamCheck {
    public static void main(String[] args) {
        long origin = 8_900_000_000_000_001L;
        long period = 20_000_000L;
        List<Long> starts = new ArrayList<>();
        WindowStream stream = new WindowStream((start, samples) -> {
            starts.add(start);
            for (int i = 0; i < samples.length; i++) {
                double expected = (double)(start - origin + i * period) / period;
                for (int c = 0; c < 6; c++)
                    if (Math.abs(samples[i][c] - (expected + c)) > 1e-9)
                        throw new AssertionError("Interpolation error at " + i);
            }
        });
        for (int i = 0; i < 400; i++) {
            if (i < 200 || i >= 208)
                stream.add(true, origin + i * period, new double[]{i, i + 1, i + 2});
            stream.add(false, origin + i * period + period / 4,
                       new double[]{i + 3.25, i + 4.25, i + 5.25});
        }
        long grid = origin + period / 4;
        if (!starts.equals(java.util.Arrays.asList(grid, grid + 64*period, grid + 208*period)))
            throw new AssertionError("Incorrect window boundaries: " + starts);
        System.out.println("Asynchronous streams: interpolation, stride and gap checks passed.");
    }
}
