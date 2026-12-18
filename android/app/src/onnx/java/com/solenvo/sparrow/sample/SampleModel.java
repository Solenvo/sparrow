package com.solenvo.sparrow.sample;

import android.content.Context;
import com.solenvo.sparrow.Detector;
import com.solenvo.sparrow.SparrowDetector;
import java.io.IOException;

final class SampleModel {
    static Detector open(Context context) throws IOException {
        return SparrowDetector.open(context, "Sparrow416.onnx");
    }
}
