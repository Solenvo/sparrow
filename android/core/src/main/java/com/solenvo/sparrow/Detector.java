package com.solenvo.sparrow;

import android.graphics.Bitmap;
import java.util.List;

/** A photo and CameraX detector. Use the same worker to open, run and close it. */
public interface Detector extends AutoCloseable {
    /** Hardware used for the most recent prediction. */
    String engine();
    boolean supportsMasks();
    List<Detection> detect(Bitmap image);
    /** Clockwise rotation. Boxes and masks refer to the upright image, before preview mirroring. */
    List<Detection> detect(Bitmap image, int rotationDegrees, float confidence, boolean masks);
    @Override void close();
}
