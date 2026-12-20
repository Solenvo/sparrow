package com.solenvo.sparrow;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.os.Build;

import org.json.JSONArray;
import org.json.JSONException;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import ai.onnxruntime.NodeInfo;
import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

/**
 * One offline CPU session per stream. Create and run off the UI thread.
 * Model input and output buffers are reused. The caller owns all returned instances.
 */
public final class SparrowDetector implements Detector {
    private final Map<String, OnnxTensor> inputs = new HashMap<>();
    private final Map<String, OnnxTensor> outputs = new HashMap<>();
    private final Paint filter = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final OrtSession session;
    private final OrtSession.SessionOptions options;
    private final int width, height;
    private final Decoder decoder;
    private final Bitmap canvasBitmap;
    private final Canvas canvas;
    private final int[] pixels;
    private final float[] rgb;
    private final FloatBuffer input, scores, boxes, prototypes, coefficients;
    private boolean closed;

    /** Open an uncompressed model in src/main/assets. Include only the model your app uses. */
    public static SparrowDetector open(Context context, String asset) throws IOException {
        try (AssetFileDescriptor fd = context.getAssets().openFd(asset);
             FileInputStream stream = fd.createInputStream()) {
            ByteBuffer data = stream.getChannel().map(
                    FileChannel.MapMode.READ_ONLY, fd.getStartOffset(), fd.getLength());
            return open(data);
        }
    }

    /** Also accepts a direct buffer, for example a model mapped from app-private storage. */
    public static SparrowDetector open(ByteBuffer data) throws IOException {
        if (!data.isDirect() || !data.hasRemaining()) {
            throw new IllegalArgumentException("Expected a nonempty direct ONNX model buffer");
        }
        try {
            return new SparrowDetector(data);
        } catch (OrtException e) {
            throw new IOException("Could not load Sparrow with ONNX Runtime", e);
        }
    }

    private SparrowDetector(ByteBuffer data) throws OrtException {
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        options = new OrtSession.SessionOptions();
        OrtSession created = null;
        try {
            options.setIntraOpNumThreads(2);
            options.addConfigEntry("session.intra_op.allow_spinning", "0");
            created = env.createSession(data, options);
            session = created;
            Map<String, String> metadata = session.getMetadata().getCustomMetadata();
            String variant = metadata.get("export_variant");
            boolean refined = "peak3x3-asymmetric".equals(variant);
            if (!refined && !"npu-pure-conv".equals(variant)) {
                throw new IllegalArgumentException("Expected Sparrow's dense or single-view refined ONNX export");
            }
            String[] labels = classNames(metadata);
            Map<String, NodeInfo> in = session.getInputInfo();
            Map<String, NodeInfo> out = session.getOutputInfo();
            boolean masks = out.containsKey("prototypes");
            int outputsExpected = (refined ? 1 : 2) + (masks ? 2 : 0);
            if (in.size() != 1 || out.size() != outputsExpected) {
                throw new IllegalArgumentException("Unexpected Sparrow model signature");
            }
            long[] shape = shape(in, "images");
            if (shape.length != 4 || shape[0] != 1 || shape[1] != 3
                    || !validSize(shape[2]) || !validSize(shape[3])) {
                throw new IllegalArgumentException("Expected a fixed 1 × 3 × height × width image");
            }
            height = (int) shape[2];
            width = (int) shape[3];
            input = bind(env, in, inputs, "images", shape);
            int count;
            if (refined) {
                long[] rows = shape(out, "detections");
                if (rows.length != 3 || rows[1] < 1 || rows[1] > 640) {
                    throw new IllegalArgumentException("Expected 1 to 640 refined detections");
                }
                count = (int) rows[1];
                boxes = bind(env, out, outputs, "detections", 1, count, 6);
                scores = null; // Score and class are stored in the last two columns.
            } else {
                count = (width / 32) * (height / 32) * (16 + 4 + 1);
                boxes = bind(env, out, outputs, "boxes", 1, count, 4);
                scores = bind(env, out, outputs, "scores", 1, count, labels.length);
            }
            coefficients = masks ? bind(env, out, outputs, "coefficients", 1, count, 32) : null;
            prototypes = masks ? bind(env, out, outputs, "prototypes", 1, 32, height / 4, width / 4) : null;
            decoder = new Decoder(labels, refined ? 0 : count, width, height, masks ? 32 : 0);
            canvasBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888);
            canvas = new Canvas(canvasBitmap);
            pixels = new int[width * height];
            rgb = new float[pixels.length * 3];
        } catch (OrtException | RuntimeException | Error failure) {
            try {
                release(created);
            } catch (OrtException e) {
                failure.addSuppressed(e);
            }
            throw failure;
        }
    }

    private static String[] classNames(Map<String, String> metadata) {
        try {
            JSONArray names = new JSONArray(metadata.getOrDefault("class_names", "[]"));
            if (names.length() == 0) throw new IllegalArgumentException("Missing Sparrow class names");
            String[] labels = new String[names.length()];
            for (int i = 0; i < labels.length; i++) {
                if (!(names.get(i) instanceof String label) || label.trim().isEmpty()) {
                    throw new IllegalArgumentException("Invalid Sparrow class name at index " + i);
                }
                labels[i] = label;
            }
            return labels;
        } catch (JSONException e) {
            throw new IllegalArgumentException("Invalid Sparrow class names", e);
        }
    }

    private static boolean validSize(long value) {
        return value >= 32 && value <= 1280 && value % 32 == 0;
    }

    private static long[] shape(Map<String, NodeInfo> nodes, String key) {
        NodeInfo node = nodes.get(key);
        if (node == null || !(node.getInfo() instanceof TensorInfo info)
                || info.type != OnnxJavaType.FLOAT) {
            throw new IllegalArgumentException("Expected a float tensor named " + key);
        }
        return info.getShape();
    }

    private static FloatBuffer bind(OrtEnvironment env, Map<String, NodeInfo> nodes,
                                    Map<String, OnnxTensor> bound, String key, long... shape) throws OrtException {
        if (!Arrays.equals(shape(nodes, key), shape)) {
            throw new IllegalArgumentException("Unexpected shape for " + key);
        }
        int bytes = Float.BYTES;
        for (long n : shape) bytes = Math.multiplyExact(bytes, (int) n);
        FloatBuffer buffer = ByteBuffer.allocateDirect(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        bound.put(key, OnnxTensor.createTensor(env, buffer.duplicate(), shape));
        return buffer;
    }

    public boolean supportsMasks() { return prototypes != null; }

    /** Detect upright objects at 0.45 confidence, with per-instance masks when available. */
    public List<Detection> detect(Bitmap image) {
        return detect(image, 0, 0.45f, true);
    }

    /** Rotation is clockwise. Results refer to the upright image, before any preview mirroring. */
    public synchronized List<Detection> detect(Bitmap image, int rotationDegrees,
                                                float confidence, boolean masks) {
        if (closed) throw new IllegalStateException("SparrowDetector has been closed");
        if (!(confidence >= 0 && confidence <= 1)) {
            throw new IllegalArgumentException("Confidence must be in [0, 1]");
        }
        if (image.isRecycled()) throw new IllegalArgumentException("Recycled bitmap");
        if (Build.VERSION.SDK_INT >= 26 && image.getConfig() == Bitmap.Config.HARDWARE) {
            image = image.copy(Bitmap.Config.ARGB_8888, false);
        }
        int w = image.getWidth(), h = image.getHeight();
        Matrix transform = Decoder.upright(w, h, rotationDegrees);
        boolean swap = rotationDegrees == 90 || rotationDegrees == 270;
        Decoder.Layout layout = new Decoder.Layout(swap ? h : w, swap ? w : h, width, height);
        transform.postScale(layout.sx, layout.sy);
        transform.postTranslate(layout.left, layout.top);
        canvas.drawColor(Color.rgb(114, 114, 114));
        canvas.drawBitmap(image, transform, filter);
        canvasBitmap.getPixels(pixels, 0, width, 0, 0, width, height);
        for (int i = 0, n = pixels.length; i < n; i++) {
            int p = pixels[i];
            rgb[i] = ((p >>> 16) & 255) / 255f;
            rgb[i + n] = ((p >>> 8) & 255) / 255f;
            rgb[i + 2 * n] = (p & 255) / 255f;
        }
        input.rewind();
        input.put(rgb);
        try (OrtSession.Result ignored = session.run(inputs, outputs)) {
            FloatBuffer proto = masks ? prototypes : null;
            if (scores == null) return decoder.decodeRefined(layout, confidence, boxes, coefficients, proto);
            return decoder.decode(layout, confidence, boxes, scores, coefficients, proto);
        } catch (OrtException e) {
            throw new IllegalStateException("Sparrow prediction failed", e);
        }
    }

    @Override public String engine() { return "CPU"; }

    private void release(OrtSession current) throws OrtException {
        for (OnnxTensor value : outputs.values()) value.close();
        for (OnnxTensor value : inputs.values()) value.close();
        try {
            if (current != null) current.close();
        } finally {
            options.close();
        }
    }

    @Override public synchronized void close() {
        if (closed) return;
        closed = true;
        canvasBitmap.recycle();
        try {
            release(session);
        } catch (OrtException e) {
            throw new IllegalStateException("Could not close the ONNX session", e);
        }
    }
}
