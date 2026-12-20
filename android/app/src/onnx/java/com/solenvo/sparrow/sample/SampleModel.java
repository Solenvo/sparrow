package com.solenvo.sparrow.sample;

import android.content.Context;
import com.solenvo.sparrow.Detector;
import com.solenvo.sparrow.SparrowDetector;
import java.io.IOException;
import java.util.Arrays;

final class SampleModel {
    static Detector open(Context context) throws IOException {
        return SparrowDetector.open(context, "Sparrow416.onnx");
    }

    static Detector forPhotos(Context context, Detector camera) throws IOException {
        String[] assets = context.getAssets().list("photos");
        if (assets == null || !Arrays.asList(assets).contains("sparrow.onnx")) return camera;
        return SparrowDetector.open(context, "photos/sparrow.onnx");
    }
}
