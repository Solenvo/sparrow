package com.solenvo.sparrow;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.List;

/** Reject a partial or inaccurate accelerator before accepting a speed improvement. */
final class Verification {
    private static final String[] PHOTOS = {
            "skate.jpg", "scene_avenue_raw.jpg", "scene_sparrow_raw.jpg", "scene_nook_raw.jpg"};
    static boolean preferGpu(Context app, LiteSession cpu, LiteSession gpu) throws IOException {
        Verification all = new Verification();
        long cpuTime = 0, gpuTime = 0;
        for (int i = 0; i < PHOTOS.length; i++) {
            try (InputStream stream = app.getAssets().open("sparrow/" + PHOTOS[i])) {
                Bitmap photo = BitmapFactory.decodeStream(stream);
                if (photo == null)
                    throw new IOException("Unreadable sample");
                try {
                    List<Detection> expected = cpu.predict(photo, 0, .45f, true);
                    List<Detection> actual = gpu.predict(photo, 0, .45f, true);
                    if (expected.isEmpty() || actual.size() != expected.size())
                        return false;
                    all.add(expected, actual);
                    if (all.hits != all.targets || !(all.maxScore <= .03))
                        return false;
                    if (i == 0) {
                        cpuTime = elapsed(cpu, photo);
                        gpuTime = elapsed(gpu, photo);
                    }
                } finally {
                    photo.recycle();
                }
            }
        }
        return all.targets == 38 && all.passes() && gpuTime * 10 < cpuTime * 9;
    }
    static long elapsed(LiteSession engine, Bitmap photo) {
        long[] times = new long[5];
        for (int i = -1; i < times.length; i++) {
            long t = System.nanoTime();
            engine.predict(photo, 0, .45f, true);
            if (i >= 0)
                times[i] = System.nanoTime() - t;
        }
        Arrays.sort(times);
        return times[2];
    }

    int targets, predictions, hits, masks;
    double iou, maskSum, maxScore;
    double box(Detection a, Detection b) {
        float s = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left))
                * Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
        return s
                / ((b.right - b.left) * (b.bottom - b.top) + (a.right - a.left) * (a.bottom - a.top)
                        - s);
    }
    boolean foreground(Detection d, float x, float y) {
        return x >= d.left && x < d.right && y >= d.top && y < d.bottom
                && d.mask.probabilityAt(x, y) >= .47f;
    }
    void compareMask(Detection a, Detection b) {
        int in = 0, all = 0;
        // Evaluate in the same source pixels, including differences along the box boundary.
        for (float y = (int) Math.min(a.top, b.top) + .5f; y < Math.max(a.bottom, b.bottom);
                y += 1.f) {
            for (float x = (int) Math.min(a.left, b.left) + .5f; x < Math.max(a.right, b.right);
                    x += 1.f) {
                boolean l = foreground(a, x, y), r = foreground(b, x, y);
                if (l || r)
                    all++;
                if (l && r)
                    in++;
            }
        }
        if (all > 0) {
            masks++;
            maskSum += in / (double) all;
        }
    }
    void add(List<Detection> base, List<Detection> got) {
        targets += base.size();
        predictions += got.size();
        boolean[] used = new boolean[got.size()];
        for (Detection d : base) {
            double best = 0;
            int index = -1;
            for (int k = 0; k < got.size(); k++) {
                Detection c = got.get(k);
                if (used[k] || d.classIndex != c.classIndex)
                    continue;
                double z = box(d, c);
                if (z > best) {
                    best = z;
                    index = k;
                }
            }
            if (best < .5)
                continue;
            used[index] = true;
            hits++;
            iou += best;
            Detection c = got.get(index);
            maxScore = Math.max(maxScore, Math.abs(c.score - d.score));
            if (c.mask == null || d.mask == null)
                throw new IllegalStateException("Missing mask");
            compareMask(c, d);
        }
    }
    boolean passes() {
        return hits > 0 && targets == hits && predictions == hits && iou / hits >= .98
                && maxScore <= .03 && masks > 0 && maskSum / masks >= .97;
    }
}
