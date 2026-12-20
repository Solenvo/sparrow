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
        float left, top, right, bottom;

        Candidate(int index, int category, float score) {
            this.index = index;
            this.category = category;
            this.score = score;
        }

        boolean locate(Layout image, FloatBuffer coords, int stride) {
            int k = index * stride;
            float x = image.x(coords.get(k)), y = image.y(coords.get(k + 1));
            float r = image.x(coords.get(k + 2)), b = image.y(coords.get(k + 3));
            if (!Float.isFinite(x) || !Float.isFinite(y)
                    || !Float.isFinite(r) || !Float.isFinite(b)) return false;
            left = Math.max(0, x);
            top = Math.max(0, y);
            right = Math.min(image.width, r);
            bottom = Math.min(image.height, b);
            return right > left && bottom > top;
        }

        boolean overlaps(Candidate other, float cutoff) {
            if (category != other.category) return false;
            float w = Math.min(right, other.right) - Math.max(left, other.left);
            float h = Math.min(bottom, other.bottom) - Math.max(top, other.top);
            if (w <= 0 || h <= 0) return false;
            float union = (right - left) * (bottom - top)
                    + (other.right - other.left) * (other.bottom - other.top) - w * h;
            return w * h > cutoff * union;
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
        return finish(image, candidates, coords, coeff, proto, false);
    }

    // The refined graph has already shortlisted [x1, y1, x2, y2, score, class] rows.
    List<Detection> decodeRefined(Layout image, float threshold, FloatBuffer rows,
                                  FloatBuffer coeff, FloatBuffer proto) {
        List<Candidate> candidates = new ArrayList<>();
        for (int k = 0; k < rows.limit(); k += 6) {
            float score = rows.get(k + 4), label = rows.get(k + 5);
            if (score >= threshold && score <= 1 && label >= 0
                    && label < labels.length && label == (int) label) {
                candidates.add(new Candidate(k / 6, (int) label, score));
            }
        }
        return finish(image, candidates, rows, coeff, proto, true);
    }

    private List<Detection> finish(Layout image, List<Candidate> candidates, FloatBuffer coords,
                                   FloatBuffer coeff, FloatBuffer proto, boolean refined) {
        // List.sort is stable, so ties retain the original anchor order.
        candidates.sort((a, b) -> Float.compare(b.score, a.score));
        if (candidates.size() > 640) candidates = candidates.subList(0, 640);
        candidates.removeIf(c -> !c.locate(image, coords, refined ? 6 : 4));
        List<Candidate> winners = new ArrayList<>();
        List<Detection> kept = new ArrayList<>();
        if (proto != null && !candidates.isEmpty()) {
            proto.rewind();
            proto.get(prototypes);
        }
        next: for (Candidate c : candidates) {
            for (Candidate b : winners) {
                if (c.overlaps(b, .65f)) continue next;
                // Multiple labels can point at exactly the same refined box.
                if (refined && c.left == b.left && c.top == b.top
                        && c.right == b.right && c.bottom == b.bottom) continue next;
            }
            winners.add(c);
            Detection.Mask mask = proto == null ? null : mask(image, coeff, c, candidates, refined);
            kept.add(new Detection(labels[c.category], c.category, c.score,
                    c.left, c.top, c.right, c.bottom, mask));
            if (kept.size() == 100) break;
        }
        return Collections.unmodifiableList(kept);
    }

    private Detection.Mask mask(Layout l, FloatBuffer weights, Candidate best,
                                List<Candidate> candidates, boolean refined) {
        // Pool coefficients before rasterizing. This keeps one mask decode per instance
        // and leaves the winning score and box alone. Refined rows use the SDK's tighter vote.
        float[] mixed = new float[channels];
        float total = 0;
        for (Candidate c : candidates) {
            if (c != best && !best.overlaps(c, refined ? .75f : .70f)) continue;
            float weight = c == best ? 1 : best.score > 0 ? c.score / best.score : 0;
            weight *= weight;
            if (refined) weight = weight * weight * weight;
            total += weight;
            for (int j = 0; j < channels; j++) mixed[j] += weight * weights.get(c.index * channels + j);
        }
        float x1 = best.left, y1 = best.top, x2 = best.right, y2 = best.bottom;
        // Restrict work to the visible crop. Don't allocate an image-sized mask per instance.
        int left = Math.max(0, (int) ((x1 * l.sx + l.left) / 4) - 1);
        int top = Math.max(0, (int) ((y1 * l.sy + l.top) / 4) - 1);
        int right = Math.min(gridWidth, (int) Math.ceil((x2 * l.sx + l.left) / 4) + 1);
        int bottom = Math.min(gridHeight, (int) Math.ceil((y2 * l.sy + l.top) / 4) + 1);
        float[] p = new float[(right - left) * (bottom - top)];
        for (int c = 0; c < channels; c++) {
            float weight = mixed[c] / total;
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
