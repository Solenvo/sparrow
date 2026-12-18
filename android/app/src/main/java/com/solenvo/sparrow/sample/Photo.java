package com.solenvo.sparrow.sample;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.net.Uri;

import androidx.exifinterface.media.ExifInterface;

import java.io.IOException;
import java.io.InputStream;

/** Read an upright, bounded-size preview without asking for access to the whole library. */
final class Photo {
    static Bitmap load(Context context, Uri uri) throws IOException {
        if (uri == null) {
            try (InputStream stream = context.getAssets().open(context.getString(R.string.sample_asset))) {
                return BitmapFactory.decodeStream(stream);
            }
        }
        var resolver = context.getContentResolver();
        var options = new BitmapFactory.Options();
        options.inJustDecodeBounds = true;
        try (InputStream stream = resolver.openInputStream(uri)) {
            BitmapFactory.decodeStream(stream, null, options);
        }
        if (options.outWidth < 1 || options.outHeight < 1) throw new IOException("Unsupported image");
        options.inJustDecodeBounds = false;
        options.inSampleSize = 1;
        while (Math.max(options.outWidth, options.outHeight) / options.inSampleSize > 2048) {
            options.inSampleSize *= 2;
        }
        Bitmap b;
        try (InputStream stream = resolver.openInputStream(uri)) {
            b = BitmapFactory.decodeStream(stream, null, options);
        }
        if (b == null) throw new IOException("Could not decode image");
        Matrix transform = new Matrix();
        try (InputStream stream = resolver.openInputStream(uri)) {
            if (stream == null) return b;
            ExifInterface exif = new ExifInterface(stream);
            if (exif.isFlipped()) transform.postScale(-1, 1);
            transform.postRotate(exif.getRotationDegrees());
        } catch (IOException ignored) {
            // Some providers can decode the pixels but supply no EXIF data.
            return b;
        }
        return Bitmap.createBitmap(b, 0, 0, b.getWidth(), b.getHeight(), transform, true);
    }
}
