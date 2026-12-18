package com.solenvo.sparrow;

import android.graphics.Matrix;
import android.graphics.RectF;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Matches the camera pipeline's letterbox rounding, score order and 0.65 IoU cutoff. */
final class Decoder {
    static Matrix upright(int w, int h, int angle) {
        if (angle < 0 || angle >= 360 || angle % 90 != 0) {
            throw new IllegalArgumentException("Rotation must be 0, 90, 180 or 270");
        }
        Matrix m = new Matrix();
        m.setRotate(angle);
        RectF frame = new RectF(0, 0, w, h);
        m.mapRect(frame);
        m.postTranslate(-frame.left, -frame.top);
        return m;
    }

    static final class Layout {
        final int width, height, scaledWidth, scaledHeight, left, top;
        final float sx, sy;

        Layout(int width, int height, int inputWidth, int inputHeight) {
            this.width = width;
            this.height = height;
            double scale = Math.min((double) inputWidth / width, (double) inputHeight / height);
            scaledWidth = Math.max(1, (int) Math.rint(width * scale));
            scaledHeight = Math.max(1, (int) Math.rint(height * scale));
            left = (inputWidth - scaledWidth) / 2;
            top = (inputHeight - scaledHeight) / 2;
            sx = (float) scaledWidth / width;
            sy = (float) scaledHeight / height;
        }

        float x(float v) { return (v - left) / sx; }
        float y(float v) { return (v - top) / sy; }
    }

    private static final class Candidate {
        final int index, category;
        final float score;

        Candidate(int index, int category, float score) {
            this.index = index;
            this.category = category;
            this.score = score;
        }
    }

    private final String[] labels;
    private final float[] scores;
    private final int gridWidth, gridHeight;
    private final float[] prototypes;
    private final int channels;

    Decoder(String[] labels, int count, int width, int height, int channels) {
        this.labels = labels;
        scores = new float[count * labels.length];
        gridWidth = width / 4;
        gridHeight = height / 4;
        this.channels = channels;
        prototypes = new float[channels * gridWidth * gridHeight];
    }

    List<Detection> decode(Layout image, float threshold, FloatBuffer coords, FloatBuffer values,
                           FloatBuffer coeff, FloatBuffer proto) {
        // One bulk read is cheaper than a direct-buffer call for each of the 80 classes.
        values.rewind();
        values.get(scores);
        List<Candidate> candidates = new ArrayList<>();
        for (int base = 0; base < scores.length; base += labels.length) {
            int best = -1;
            float peak = -1;
            for (int i = 0; i < labels.length; i++) {
                float score = scores[base + i];
                if (score > peak && score <= 1) {
                    best = i;
                    peak = score;
                }
            }
            if (peak >= threshold) candidates.add(new Candidate(base / labels.length, best, peak));
        }
        // List.sort is stable, so ties retain the original anchor order.
        candidates.sort((a, b) -> Float.compare(b.score, a.score));
        List<Detection> kept = new ArrayList<>();
        if (proto != null && !candidates.isEmpty()) {
            proto.rewind();
            proto.get(prototypes);
        }
        next: for (int i = 0; i < Math.min(candidates.size(), 640); i++) {
            Candidate c = candidates.get(i);
            int k = c.index * 4;
            float x1 = image.x(coords.get(k)), y1 = image.y(coords.get(k + 1));
            float x2 = image.x(coords.get(k + 2)), y2 = image.y(coords.get(k + 3));
            if (!Float.isFinite(x1) || !Float.isFinite(x2)
                    || !Float.isFinite(y1) || !Float.isFinite(y2)) continue;
            x1 = Math.max(0, x1);
            y1 = Math.max(0, y1);
            x2 = Math.min(x2, image.width);
            y2 = Math.min(y2, image.height);
            if (x2 <= x1 || y2 <= y1) continue;
            for (Detection b : kept) {
                if (c.category != b.classIndex) continue;
                float w = Math.min(x2, b.right) - Math.max(x1, b.left);
                float h = Math.min(y2, b.bottom) - Math.max(y1, b.top);
                if (w <= 0 || h <= 0) continue;
                float union = (x2 - x1) * (y2 - y1) + (b.right - b.left) * (b.bottom - b.top) - w * h;
                if (w * h > 0.65f * union) continue next;
            }
            Detection.Mask mask = proto == null ? null : mask(image, coeff, c.index, x1, y1, x2, y2);
            kept.add(new Detection(labels[c.category], c.category, c.score, x1, y1, x2, y2, mask));
            if (kept.size() == 100) break;
        }
        return Collections.unmodifiableList(kept);
    }

    private Detection.Mask mask(Layout l, FloatBuffer weights, int anchor,
                                float x1, float y1, float x2, float y2) {
        // Restrict work to the visible crop. Don't allocate an image-sized mask per instance.
        int left = Math.max(0, (int) ((x1 * l.sx + l.left) / 4) - 1);
        int top = Math.max(0, (int) ((y1 * l.sy + l.top) / 4) - 1);
        int right = Math.min(gridWidth, (int) Math.ceil((x2 * l.sx + l.left) / 4) + 1);
        int bottom = Math.min(gridHeight, (int) Math.ceil((y2 * l.sy + l.top) / 4) + 1);
        float[] p = new float[(right - left) * (bottom - top)];
        for (int c = 0; c < channels; c++) {
            float weight = weights.get(anchor * channels + c);
            int dest = 0;
            for (int y = top; y < bottom; y++) {
                int offset = (c * gridHeight + y) * gridWidth;
                for (int x = left; x < right; x++) p[dest++] += weight * prototypes[offset + x];
            }
        }
        for (int i = 0; i < p.length; i++) p[i] = (float) (1 / (1 + Math.exp(-p[i])));
        return new Detection.Mask(right - left, bottom - top, l.x(left * 4), l.y(top * 4),
                l.x(right * 4), l.y(bottom * 4), p);
    }
}
