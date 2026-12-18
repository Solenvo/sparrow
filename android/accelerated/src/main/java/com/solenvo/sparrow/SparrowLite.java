package com.solenvo.sparrow;

import android.content.Context;
import android.graphics.Bitmap;
import java.io.IOException;
import java.util.List;

/**
 * Bundled 416 × 416 Sparrow model. Open once on a dedicated worker and use that same
 * thread for prediction and close. A session never retains its caller's camera frames.
 */
public final class SparrowLite implements Detector {
    private final Thread owner = Thread.currentThread();
    private final Context app;
    private LiteSession model;
    private volatile boolean gpu;

    /** Benchmark the device on bundled photos, retaining the faster verified engine. */
    public static SparrowLite open(Context context) throws IOException {
        return new SparrowLite(context, true);
    }

    /** Skip the device check and use four CPU threads. */
    public static SparrowLite openCpu(Context context) throws IOException {
        return new SparrowLite(context, false);
    }

    private SparrowLite(Context context, boolean checkGpu) throws IOException {
        app = context.getApplicationContext();
        try {
            model = new LiteSession(app, null);
        } catch (Exception | LinkageError error) {
            throw new IOException("Unable to initialize the Sparrow CPU model", error);
        }
        if (!checkGpu) return;
        LiteSession candidate = null;
        try {
            candidate = LiteSession.gpu(app);
            if (Verification.preferGpu(app, model, candidate)) {
                LiteSession cpu = model;
                model = candidate;
                candidate = null;
                gpu = true;
                release(cpu);
            }
        } catch (Exception | LinkageError failure) {
            android.util.Log.i("Sparrow", "GPU unavailable, using CPU", failure);
        } finally {
            if (candidate != null) release(candidate);
        }
    }

    @Override public String engine() { return gpu ? "GPU" : "CPU"; }
    @Override public boolean supportsMasks() { return true; }

    @Override public List<Detection> detect(Bitmap image) {
        return detect(image, 0, .45f, true);
    }

    @Override public List<Detection> detect(Bitmap image, int angle, float confidence, boolean masks) {
        ensureOwner();
        if (model == null) throw new IllegalStateException("SparrowLite has been closed");
        if (!(confidence >= 0 && confidence <= 1) || angle < 0 || angle >= 360 || angle % 90 != 0
                || image == null || image.isRecycled()) {
            throw new IllegalArgumentException("Expected a bitmap, quarter turn and confidence in [0,1]");
        }
        Bitmap input = image.getConfig() == Bitmap.Config.HARDWARE
                ? image.copy(Bitmap.Config.ARGB_8888, false) : image;
        if (input == null) throw new IllegalArgumentException("Cannot read the hardware bitmap");
        try {
            try {
                return model.predict(input, angle, confidence, masks);
            } catch (RuntimeException | LinkageError failure) {
                if (!gpu) throw failure;
                // Retire the delegate permanently and retry the same frame once.
                release(model);
                model = null;
                gpu = false;
                try {
                    model = new LiteSession(app, null);
                } catch (Exception | LinkageError recovery) {
                    recovery.addSuppressed(failure);
                    throw new IllegalStateException("Sparrow CPU recovery failed", recovery);
                }
                return model.predict(input, angle, confidence, masks);
            }
        } finally {
            if (input != image) input.recycle();
        }
    }

    private static void release(LiteSession session) {
        try {
            session.close();
        } catch (RuntimeException | LinkageError failure) {
            android.util.Log.w("Sparrow", "Could not release the previous engine", failure);
        }
    }

    private void ensureOwner() {
        if (Thread.currentThread() != owner) {
            throw new IllegalStateException("Open, predict and close on the same worker thread");
        }
    }

    @Override public void close() {
        ensureOwner();
        LiteSession previous = model;
        model = null;
        if (previous != null) previous.close();
    }
}
