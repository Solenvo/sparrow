package com.solenvo.sparrow;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.*;
import java.io.*;
import java.nio.*;
import java.nio.channels.FileChannel;
import java.util.*;
import org.json.JSONArray;
import org.tensorflow.lite.*;
import org.tensorflow.lite.gpu.GpuDelegate;
import org.tensorflow.lite.gpu.GpuDelegateFactory;

final class LiteSession implements AutoCloseable {
    static {
        System.loadLibrary("sparrow_lite");
    }
    private static native long newInspector();
    private static native void closeInspector(long pointer);
    private static native int[] readInspector(long pointer);
    private static native void pixels(Bitmap bitmap, ByteBuffer out);
    private static native int selectInstances(ByteBuffer coords, ByteBuffer scores, int count,
            int classes, int l, int t, float sx, float sy, int iw, int ih, float threshold,
            float[] out, ByteBuffer coeff, ByteBuffer pooled);
    private static native float[] mask(ByteBuffer coeff, ByteBuffer proto, int anchor, int width,
            int height, int l, int t, int r, int b);
    private static final class Inspector implements Delegate {
        private long handle = newInspector();
        public long getNativeHandle() {
            return handle;
        }
        public void close() {
            closeInspector(handle);
            handle = 0;
        }
    }
    private final Paint paint = new Paint(Paint.FILTER_BITMAP_FLAG);
    private final Matrix transform = new Matrix();
    private final Object[] inputs = new Object[1];
    private final float[] detections = new float[700];
    private ByteBuffer pooled;
    private final int h, w, count;
    private final ByteBuffer input, flat;
    private final Bitmap scaled;
    private final Canvas canvas;
    private final String[] classes;
    private Interpreter model;
    private Delegate driver;
    private Inspector inspect;
    private static final String ASSET = "sparrow/Sparrow416.sp";
    private static final int MODEL_BYTES = 13_340_996;
    private static final String DIGEST =
            "d9715f05eb411104d9a42e549d0045933170b681346445d241c225c406c59406";

    private static ByteBuffer map(Context app) throws IOException {
        try (AssetFileDescriptor fd = app.getAssets().openFd(ASSET);
                FileInputStream stream = fd.createInputStream()) {
            return stream.getChannel()
                    .map(FileChannel.MapMode.READ_ONLY, fd.getStartOffset(), fd.getDeclaredLength())
                    .order(ByteOrder.nativeOrder());
        } catch (FileNotFoundException compressed) {
            // An embedding app may have omitted noCompress for .sp files.
            try (InputStream stream = app.getAssets().open(ASSET)) {
                ByteBuffer packed = ByteBuffer.allocateDirect(stream.available());
                byte[] chunk = new byte[32768];
                for (int n; (n = stream.read(chunk)) != -1;) packed.put(chunk, 0, n);
                if (packed.hasRemaining())
                    throw new IOException("Incomplete Sparrow asset");
                packed.rewind();
                return packed;
            }
        }
    }

    private static native boolean unpack(ByteBuffer source, ByteBuffer out);
    private static java.lang.ref.WeakReference<ByteBuffer> last =
            new java.lang.ref.WeakReference<>(null);

    private static synchronized ByteBuffer loadAsset(Context context) throws Exception {
        ByteBuffer found = last.get();
        if (found != null)
            return found;
        ByteBuffer model = ByteBuffer.allocateDirect(MODEL_BYTES).order(ByteOrder.nativeOrder());
        if (!unpack(map(context), model))
            throw new IOException("Incomplete or corrupt Sparrow model");
        java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
        md.update(model.asReadOnlyBuffer());
        byte[] expected = new byte[32];
        for (int i = 0; i < 32; i++)
            expected[i] = (byte) Integer.parseInt(DIGEST.substring(i * 2, i * 2 + 2), 16);
        if (!java.security.MessageDigest.isEqual(md.digest(), expected))
            throw new IOException("Wrong model");
        ByteBuffer view = model.asReadOnlyBuffer().order(ByteOrder.nativeOrder());
        last = new java.lang.ref.WeakReference<>(view);
        return view;
    }

    static LiteSession gpu(Context app) throws Exception {
        GpuDelegateFactory.Options options =
                new GpuDelegateFactory.Options()
                        .setPrecisionLossAllowed(false)
                        .setInferencePreference(
                                GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED);
        return new LiteSession(app, new GpuDelegate(options));
    }

    // Own the delegate for the entire interpreter lifetime, including failed construction.
    LiteSession(Context app, Delegate delegate) throws Exception {
        driver = delegate;
        try {
            flat = loadAsset(app);
            Interpreter.Options opts =
                    new Interpreter.Options().setNumThreads(driver == null ? 4 : 2);
            if (driver != null) {
                inspect = new Inspector();
                // Inspect before XNNPACK can claim remaining work.
                opts.addDelegate(driver).addDelegate(inspect);
            }
            opts.setUseXNNPACK(true);
            model = new Interpreter(flat.duplicate().order(ByteOrder.nativeOrder()), opts);
            model.allocateTensors();
            if (inspect != null) {
                int[] trace = readInspector(inspect.getNativeHandle());
                if (trace[1] != 1 || trace[2] != 0 || trace[3] != 0)
                    throw new UnsupportedOperationException("Partial hardware coverage");
            }
            int[] shape = model.getInputTensor(0).shape();
            if (!Arrays.equals(shape, new int[] {1, 416, 416, 3})
                    || model.getInputTensor(0).dataType() != DataType.FLOAT32)
                throw new IllegalArgumentException("Expected 416 x 416 RGB input");
            h = shape[1];
            w = shape[2];
            count = w / 32 * (h / 32) * 21;
            input = ByteBuffer.allocateDirect(h * w * 12).order(ByteOrder.nativeOrder());
            inputs[0] = input;
            try (BufferedReader r = new BufferedReader(
                         new InputStreamReader(app.getAssets().open("sparrow/classes.json")))) {
                JSONArray labels = new JSONArray(r.readLine());
                if (labels.length() != 80)
                    throw new IOException("Expected 80 COCO labels");
                classes = new String[labels.length()];
                for (int i = 0; i < classes.length; i++) classes[i] = labels.getString(i);
            }
            check(0, "boxes", 1, count, 4);
            check(1, "scores", 1, count, classes.length);
            check(2, "coefficients", 1, count, 32);
            check(3, "prototypes", 1, h / 4, w / 4, 32);
            scaled = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            canvas = new Canvas(scaled);
        } catch (Exception | Error failure) {
            close();
            throw failure;
        }
    }
    private void check(int index, String name, int... shape) {
        Tensor t = model.getOutputTensor(index);
        if (!name.equals(t.name()) || t.dataType() != DataType.FLOAT32
                || !Arrays.equals(shape, t.shape()))
            throw new IllegalArgumentException("Invalid " + name + " tensor");
    }
    private ByteBuffer output(int i) {
        return model.getOutputTensor(i).asReadOnlyBuffer();
    }
    List<Detection> predict(Bitmap image, int angle, float conf, boolean withMasks) {
        int iw = image.getWidth(), ih = image.getHeight();
        boolean swap = angle == 90 || angle == 270;
        Decoder.Layout l = new Decoder.Layout(swap ? ih : iw, swap ? iw : ih, w, h);
        transform.set(Decoder.upright(iw, ih, angle));
        transform.postScale(l.sx, l.sy);
        transform.postTranslate(l.left, l.top);
        if (image.hasAlpha() || w != l.scaledWidth || h != l.scaledHeight)
            canvas.drawColor(Color.rgb(114, 114, 114));
        canvas.drawBitmap(image, transform, paint);
        input.rewind();
        pixels(scaled, input);
        model.runForMultipleInputsOutputs(inputs, Collections.emptyMap());
        ByteBuffer boxes = output(0), scores = output(1);
        ByteBuffer coeff = null, proto = null;
        if (withMasks) {
            if (pooled == null) pooled = ByteBuffer.allocateDirect(100 * 32 * Float.BYTES);
            coeff = output(2);
            proto = output(3);
        }
        int n = selectInstances(boxes, scores, count, classes.length, l.left, l.top, l.sx, l.sy,
                l.width, l.height, conf, detections, coeff, withMasks ? pooled : null);
        List<Detection> result = new ArrayList<>(n);
        for (int j = 0; j < n; j++) {
            int k = j * 7, label = (int) detections[k + 5];
            float x = detections[k], y = detections[k + 1], r = detections[k + 2],
                  d = detections[k + 3];
            Detection.Mask m = null;
            if (proto != null) {
                int x0 = Math.max(0, (int) ((x * l.sx + l.left) / 4) - 1),
                    y0 = Math.max(0, (int) ((y * l.sy + l.top) / 4) - 1);
                int x1 = Math.min(w / 4, (int) Math.ceil((r * l.sx + l.left) / 4) + 1);
                int y1 = Math.min(h / 4, (int) Math.ceil((d * l.sy + l.top) / 4) + 1);
                float[] probs =
                        mask(pooled, proto, j, w / 4, h / 4, x0, y0, x1, y1);
                m = new Detection.Mask(x1 - x0, y1 - y0, l.x(x0 * 4), l.y(y0 * 4), l.x(x1 * 4),
                        l.y(y1 * 4), probs);
            }
            result.add(new Detection(classes[label], label, detections[k + 4], x, y, r, d, m));
        }
        return result;
    }
    @Override
    public void close() {
        try {
            if (model != null)
                model.close();
        } finally {
            if (inspect != null)
                inspect.close();
            try {
                if (driver != null)
                    driver.close();
            } finally {
                if (scaled != null)
                    scaled.recycle();
            }
        }
    }
}
