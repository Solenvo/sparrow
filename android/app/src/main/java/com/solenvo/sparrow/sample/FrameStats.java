package com.solenvo.sparrow.sample;

import java.util.Arrays;

/** Match analysis frames to actual capture starts, without assuming a camera frame rate. */
final class FrameStats {
    private final long[] captures = new long[1024];
    private final long[] stamps = new long[120];
    private final long[] durations = new long[stamps.length];
    private int captured, analyzed;
    private long lastNumber;

    synchronized void capture(long ns, long number) {
        if (captured > 0 && (number != lastNumber + 1 || ns <= captures[(captured - 1) % captures.length])) {
            captured = 0;
        }
        captures[captured++ % captures.length] = ns;
        lastNumber = number;
    }

    synchronized void record(long ns, long duration) {
        if (analyzed > 0) {
            long gap = ns - stamps[(analyzed - 1) % stamps.length];
            if (gap <= 0 || gap > 2_000_000_000L) analyzed = 0;
        }
        int i = analyzed++ % stamps.length;
        stamps[i] = ns;
        durations[i] = duration;
    }

    synchronized int count() {
        return Math.min(analyzed, stamps.length);
    }

    synchronized double fps() {
        if (count() < 2) return 0;
        long first = stamps[(analyzed - count()) % stamps.length];
        long last = stamps[(analyzed - 1) % stamps.length];
        return (count() - 1) * 1e9 / (last - first);
    }

    synchronized double percentileMs(int percentile) {
        long[] times = Arrays.copyOf(durations, count());
        Arrays.sort(times);
        return times[(times.length * percentile - 1) / 100] / 1e6;
    }

    // Hide the count if a device uses different timestamp sources or a callback was missed.
    synchronized int captureCount() {
        int start = -1;
        int next = analyzed - count();
        for (int i = Math.max(0, captured - captures.length); i < captured && next < analyzed; i++) {
            if (captures[i % captures.length] != stamps[next % stamps.length]) continue;
            if (start < 0) start = i;
            if (++next == analyzed) return i - start + 1;
        }
        return -1;
    }
}
