package com.solenvo.sparrow;

/** One instance in upright image pixels, independent of subsequent inference calls. */
public final class Detection {
    public final String label;
    /** Zero-based index in this model's label list. */
    public final int classIndex;
    public final float score;
    public final float left, top, right, bottom;
    /** Optional soft mask. Null when masks were disabled or the model only returns boxes. */
    public final Mask mask;

    Detection(String label, int classIndex, float score, float left, float top,
              float right, float bottom, Mask mask) {
        this.label = label;
        this.classIndex = classIndex;
        this.score = score;
        this.left = left;
        this.top = top;
        this.right = right;
        this.bottom = bottom;
        this.mask = mask;
    }

    /** Row-major probabilities cropped to the box plus a one-cell interpolation margin.
     * Map the grid to these pixel bounds and clip to the enclosing detection when drawing. */
    public static final class Mask {
        public final int width, height;
        public final float left, top, right, bottom;
        public final float[] probabilities;

        Mask(int width, int height, float left, float top, float right, float bottom, float[] values) {
            this.width = width;
            this.height = height;
            this.left = left;
            this.top = top;
            this.right = right;
            this.bottom = bottom;
            this.probabilities = values;
        }

        /** Bilinear probability at an upright pixel coordinate. The first pixel center is (0.5, 0.5). */
        public float probabilityAt(float x, float y) {
            if (!(x >= left && x < right && y >= top && y < bottom)) return 0;
            float u = Math.max(0, (x - left) * width / (right - left) - .5f);
            float v = Math.max(0, (y - top) * height / (bottom - top) - .5f);
            int x0 = (int) u, x1 = Math.min(x0 + 1, width - 1);
            int y0 = (int) v, y1 = Math.min(y0 + 1, height - 1);
            float t = u - x0;
            float a = probabilities[y0 * width + x0] * (1 - t) + probabilities[y0 * width + x1] * t;
            float b = probabilities[y1 * width + x0] * (1 - t) + probabilities[y1 * width + x1] * t;
            return a + (v - y0) * (b - a);
        }
    }
}
