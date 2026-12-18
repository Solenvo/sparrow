package com.solenvo.sparrow.sample;

import static org.junit.Assert.*;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Matrix;

import androidx.test.ext.junit.runners.AndroidJUnit4;
import androidx.test.platform.app.InstrumentationRegistry;

import com.solenvo.sparrow.Detection;

import org.junit.Test;
import org.junit.runner.RunWith;

import java.util.List;

@RunWith(AndroidJUnit4.class)
public final class DetectorTest {
    private final Context app = InstrumentationRegistry.getInstrumentation().getTargetContext();

    private Detection find(List<Detection> items, String label) {
        for (Detection d : items) if (label.equals(d.label)) return d;
        throw new AssertionError("Missing " + label);
    }

    @Test public void segmentationAndRotation() throws Exception {
        Bitmap image = Photo.load(app, null);
        var detector = SampleModel.open(app);
        try (detector) {
            assertTrue(detector.supportsMasks());
            var items = detector.detect(image);
            assertEquals(16, items.size());
            Detection person = find(items, "person");
            assertEquals(0.936f, person.score, .06f);
            assertEquals(243f, person.left, 22);
            assertEquals(578f, person.bottom, 25);
            assertEquals(.825f, find(items, "skateboard").score, .08f);
            assertNotNull(person.mask);
            int positive = 0;
            for (float p : person.mask.probabilities) {
                assertTrue(p >= 0 && p <= 1);
                if (p > .5f) positive++;
            }
            assertTrue(positive > 200 && positive < person.mask.probabilities.length * .9);
            for (int angle : new int[]{90, 180, 270}) {
                Matrix matrix = new Matrix();
                matrix.setRotate(-angle);
                Bitmap rotated = Bitmap.createBitmap(image, 0, 0, image.getWidth(), image.getHeight(), matrix, false);
                var b = find(detector.detect(rotated, angle, .5f, false), "person");
                assertEquals(person.score, b.score, .03f);
                assertEquals(person.left, b.left, 10);
                assertNull(b.mask);
            }
            assertTrue(detector.detect(image, 0, 1, true).isEmpty());
            assertThrows(IllegalArgumentException.class, () -> detector.detect(image, 5, .5f, false));
            assertThrows(IllegalArgumentException.class, () -> detector.detect(image, 0, Float.NaN, false));
        }
        detector.close();
        assertThrows(IllegalStateException.class, () -> detector.detect(image));
    }

    @Test public void noNetworkOrStoragePermission() {
        for (String p : new String[]{Manifest.permission.INTERNET, Manifest.permission.READ_EXTERNAL_STORAGE,
                Manifest.permission.WRITE_EXTERNAL_STORAGE, Manifest.permission.READ_MEDIA_IMAGES}) {
            assertEquals(PackageManager.PERMISSION_DENIED, app.checkSelfPermission(p));
        }
    }
}
