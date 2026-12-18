package com.solenvo.sparrow.sample;

import static org.junit.Assert.*;

import android.content.Context;
import android.graphics.Bitmap;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.solenvo.sparrow.Detection;
import com.solenvo.sparrow.SparrowDetector;

import org.junit.Test;
import org.junit.runner.RunWith;

import java.nio.ByteBuffer;
import java.util.List;

@RunWith(AndroidJUnit4.class)
public final class OnnxTest {
    private final Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();

    private Detection find(List<Detection> items, String label) {
        for (Detection d : items) if (label.equals(d.label)) return d;
        throw new AssertionError("Missing " + label);
    }

    @Test public void boxesOnlyAndClose() throws Exception {
        Bitmap image = Photo.load(app, null);
        Context tests = InstrumentationRegistry.getInstrumentation().getContext();
        SparrowDetector detector = SparrowDetector.open(tests, "PersonWide512.onnx");
        try (detector) {
            assertFalse(detector.supportsMasks());
            Detection p = find(detector.detect(image), "person");
            assertEquals(.96f, p.score, .05f);
            assertNull(p.mask);
        }
        detector.close();
        assertThrows(IllegalStateException.class, () -> detector.detect(image));
        assertThrows(IllegalArgumentException.class, () -> SparrowDetector.open(ByteBuffer.allocate(16)));
    }
}
