package com.solenvo.sparrow.sample;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.RectF;
import android.view.View;

import com.solenvo.sparrow.Detection;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Paint in view coordinates so lines and labels stay legible at any zoom. */
final class SceneView extends View {
    private static final int[] COLORS = {0xff71D6F0, 0xffffb699, 0xffc7afff, 0xff96dfc5};
    private final Paint brush = new Paint(Paint.ANTI_ALIAS_FLAG | Paint.FILTER_BITMAP_FLAG);
    private final Paint text = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final float dp;
    private final Matrix transform = new Matrix();
    private final RectF rect = new RectF(), src = new RectF(), dst = new RectF();
    private final RectF[] labels = new RectF[10];
    private int selected;
    private final List<Bitmap> masks = new ArrayList<>();
    private List<Detection> items = Collections.emptyList();
    private Bitmap photo;
    private boolean original;
    private int detailHeight;

    SceneView(Context context) {
        super(context);
        dp = getResources().getDisplayMetrics().density;
        for (int i = 0; i < labels.length; i++) labels[i] = new RectF();
        text.setTextSize(12 * getResources().getDisplayMetrics().scaledDensity);
        text.setColor(0xff101c2a);
        text.setFakeBoldText(true);
    }

    void still(Bitmap bitmap, List<Detection> detections) {
        photo = bitmap;
        selected = 0;
        masks.clear();
        for (int i = 0; i < detections.size(); i++) {
            Detection.Mask m = detections.get(i).mask;
            if (m == null) {
                masks.add(null);
                continue;
            }
            int[] tint = new int[m.probabilities.length];
            for (int j = 0; j < tint.length; j++) {
                int alpha = Math.round(115 * m.probabilities[j]);
                tint[j] = (COLORS[i % COLORS.length] & 0x00ffffff) | (alpha << 24);
            }
            masks.add(Bitmap.createBitmap(tint, m.width, m.height, Bitmap.Config.ARGB_8888));
        }
        show(detections);
    }

    void live(Matrix toView, List<Detection> detections) {
        photo = null;
        masks.clear();
        transform.set(toView);
        show(detections);
    }

    void original(boolean value) {
        original = value;
        invalidate();
    }

    void select(int index) {
        selected = index;
        invalidate();
    }

    void detailHeight(int pixels) {
        detailHeight = pixels;
        invalidate();
    }

    private void show(List<Detection> detections) {
        items = detections;
        setContentDescription(null);
        StringBuilder labels = new StringBuilder();
        for (Detection item : items) {
            if (labels.length() > 0) labels.append(", ");
            labels.append(item.label);
        }
        if (labels.length() > 0) setContentDescription(labels);
        invalidate();
    }

    @Override protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        brush.setStyle(Paint.Style.FILL);
        brush.setColor(Color.WHITE);
        if (photo != null) {
            src.set(0, 0, photo.getWidth(), photo.getHeight());
            dst.set(0, 0, getWidth(), getHeight() - detailHeight);
            transform.setRectToRect(src, dst, Matrix.ScaleToFit.CENTER);
            canvas.drawBitmap(photo, transform, brush);
        }
        if (original) return;
        for (int i = 0; i < masks.size(); i++) {
            if (i != selected || masks.get(i) == null) continue;
            Detection d = items.get(i);
            Detection.Mask m = d.mask;
            canvas.save();
            canvas.concat(transform);
            canvas.clipRect(d.left, d.top, d.right, d.bottom);
            rect.set(m.left, m.top, m.right, m.bottom);
            canvas.drawBitmap(masks.get(i), null, rect, brush);
            canvas.restore();
        }
        int used = 0;
        for (int i = 0; i < items.size(); i++) {
            if (photo != null && i != selected) continue;
            Detection d = items.get(i);
            rect.set(d.left, d.top, d.right, d.bottom);
            transform.mapRect(rect);
            if (!rect.intersects(0, 0, getWidth(), getHeight())) continue;
            brush.setColor(photo == null ? COLORS[0] : 0xff1751a3);
            brush.setStyle(Paint.Style.STROKE);
            brush.setStrokeWidth(1.7f * dp);
            canvas.drawRect(rect, brush);
            if (photo != null && detailHeight > 0) continue;
            if (used == labels.length) continue;
            String label = d.label + "  " + Math.round(100 * d.score) + "%";
            float w = text.measureText(label) + 12 * dp;
            float h = text.getTextSize() + 9 * dp;
            float x = Math.max(0, Math.min(rect.left, getWidth() - w));
            float y = Math.max(0, Math.min(getHeight() - h, rect.top < h ? rect.top : rect.top - h));
            labels[used].set(x, y, x + w, y + h);
            boolean overlaps = false;
            for (int j = 0; j < used; j++) overlaps |= RectF.intersects(labels[j], labels[used]);
            if (overlaps) continue;
            used++;
            brush.setStyle(Paint.Style.FILL);
            text.setColor(photo == null ? 0xff101c2a : Color.WHITE);
            canvas.drawRoundRect(x, y, x + w, y + h, 3 * dp, 3 * dp, brush);
            canvas.drawText(label, x + 6 * dp, y + (h - text.ascent() - text.descent()) / 2, text);
        }
    }
}
