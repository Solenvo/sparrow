package com.solenvo.sparrow;

import android.graphics.Bitmap;
import android.graphics.Matrix;
import android.graphics.PixelFormat;

import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;

import java.nio.ByteBuffer;
import java.util.List;
import java.util.concurrent.Executor;

/** CameraX adapter. Bind the returned use case to a lifecycle alongside Preview. */
public final class SparrowCamera {
    private SparrowCamera() {}

    public interface Listener {
        /** Called on the analysis executor, after the camera buffer has been released. */
        void onFrame(Frame frame);
        void onError(RuntimeException failure);
    }

    /** Source pixels are upright and unmirrored. Use toPreview for a cropped or mirrored view. */
    public static final class Frame {
        public final long timestampNs;
        /** Time from analyzer entry through pixel copy, prediction and decoding, before UI delivery. */
        public final long analysisNs;
        public final List<Detection> detections;
        public final int width, height;
        private final Matrix uprightToSensor = new Matrix();

        Frame(ImageProxy image, List<Detection> detections, long startedNs) {
            timestampNs = image.getImageInfo().getTimestamp();
            this.detections = detections;
            int angle = image.getImageInfo().getRotationDegrees();
            boolean swap = angle == 90 || angle == 270;
            width = swap ? image.getHeight() : image.getWidth();
            height = swap ? image.getWidth() : image.getHeight();
            Matrix map = new Matrix(image.getImageInfo().getSensorToBufferTransformMatrix());
            map.postConcat(Decoder.upright(image.getWidth(), image.getHeight(), angle));
            if (!map.invert(uprightToSensor)) throw new IllegalStateException("Invalid sensor transform");
            analysisNs = System.nanoTime() - startedNs;
        }

        /** Pass PreviewView.getSensorToViewTransform() from the UI thread once preview is ready. */
        public Matrix toPreview(Matrix sensorToView) {
            Matrix result = new Matrix();
            result.setConcat(sensorToView, uprightToSensor);
            return result;
        }
    }

    /** Supply a background executor. CameraX drops stale frames rather than queueing inference. */
    public static ImageAnalysis analysis(Detector detector, Executor executor, float confidence,
                                         boolean masks, Listener listener) {
        ImageAnalysis analysis = new ImageAnalysis.Builder()
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build();
        analysis.setAnalyzer(executor, new ImageAnalysis.Analyzer() {
            private Bitmap bitmap;
            private ByteBuffer packed;

            @Override public void analyze(ImageProxy image) {
                long startedNs = System.nanoTime();
                Frame frame;
                try (image) {
                    int w = image.getWidth(), h = image.getHeight();
                    if (image.getFormat() != PixelFormat.RGBA_8888 || image.getPlanes()[0].getPixelStride() != 4) {
                        throw new IllegalArgumentException("Expected a CameraX RGBA frame");
                    }
                    if (bitmap == null || bitmap.getWidth() != w || bitmap.getHeight() != h) {
                        bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
                    }
                    ImageProxy.PlaneProxy plane = image.getPlanes()[0];
                    ByteBuffer source = plane.getBuffer().duplicate();
                    source.rewind();
                    if (plane.getRowStride() != 4 * w) {
                        if (packed == null || packed.capacity() < 4 * w * h) {
                            packed = ByteBuffer.allocateDirect(4 * w * h);
                        }
                        copyRows(source, packed, 4 * w, h, plane.getRowStride());
                        source = packed;
                    }
                    bitmap.copyPixelsFromBuffer(source);
                    frame = new Frame(image, detector.detect(bitmap,
                            image.getImageInfo().getRotationDegrees(), confidence, masks), startedNs);
                } catch (RuntimeException error) {
                    listener.onError(error);
                    return;
                }
                listener.onFrame(frame);
            }
        });
        return analysis;
    }

    // Some devices pad each row. The last row need not include its padding bytes.
    static void copyRows(ByteBuffer source, ByteBuffer out, int bytes, int rows, int stride) {
        out.clear();
        for (int y = 0; y < rows; y++) {
            source.limit(y * stride + bytes);
            source.position(y * stride);
            out.put(source);
        }
        out.flip();
    }
}
