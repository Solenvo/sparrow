package com.solenvo.sparrow.sample;

import android.content.Context;
import com.solenvo.sparrow.Detector;
import com.solenvo.sparrow.SparrowLite;
import java.io.IOException;

final class SampleModel {
    static Detector open(Context context) throws IOException {
        return SparrowLite.open(context);
    }
}
