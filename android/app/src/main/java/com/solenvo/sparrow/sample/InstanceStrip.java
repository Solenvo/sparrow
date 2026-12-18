package com.solenvo.sparrow.sample;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.View;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import com.solenvo.sparrow.Detection;

import java.util.List;
import java.util.function.IntConsumer;

/** A row of cutouts derived from the same model call as the overlay. */
final class InstanceStrip extends HorizontalScrollView {
    private final LinearLayout row;
    private View selected;

    InstanceStrip(Context context) {
        super(context);
        setHorizontalScrollBarEnabled(false);
        row = new LinearLayout(context);
        row.setPadding(px(14), 0, px(14), 0);
        addView(row);
    }

    private int px(int dp) {
        return Math.round(dp * getResources().getDisplayMetrics().density);
    }

    void clear() {
        row.removeAllViews();
        selected = null;
        scrollTo(0, 0);
        setVisibility(GONE);
    }

    void display(Bitmap image, List<Detection> items, IntConsumer select) {
        clear();
        if (items.isEmpty()) return;
        setVisibility(VISIBLE);
        for (int i = 0; i < items.size(); ++i) {
            var d = items.get(i);
            var card = new LinearLayout(getContext());
            card.setOrientation(LinearLayout.VERTICAL);
            card.setGravity(Gravity.CENTER_HORIZONTAL);
            card.setPadding(px(4), px(6), px(4), px(6));
            var thumbnail = new ImageView(getContext());
            thumbnail.setImageBitmap(cutout(image, d, 160));
            card.addView(thumbnail, px(68), px(60));
            var label = new TextView(getContext());
            label.setSingleLine();
            label.setGravity(Gravity.CENTER);
            label.setTextSize(13);
            label.setTextColor(0xff263c54);
            label.setText(d.label);
            card.addView(label);
            card.setContentDescription(d.label + ", " + Math.round(100 * d.score) + "%");
            style(card, i == 0);
            if (i == 0) selected = card;
            final int index = i;
            card.setOnClickListener(v -> {
                style(selected, false);
                selected = v;
                style(v, true);
                select.accept(index);
            });
            var params = new LinearLayout.LayoutParams(px(92), LayoutParams.WRAP_CONTENT);
            params.setMargins(px(4), 0, px(4), 0);
            row.addView(card, params);
        }
    }

    private void style(View card, boolean active) {
        card.setSelected(active);
        var bg = new GradientDrawable();
        bg.setColor(active ? 0xffedf4ff : 0xfff3f5f7);
        bg.setCornerRadius(px(10));
        if (active) bg.setStroke(px(1), 0xff215cbe);
        card.setBackground(bg);
    }

    static Bitmap cutout(Bitmap image, Detection d, int side) {
        float scale = side / Math.max(d.right - d.left, d.bottom - d.top);
        Bitmap tile = Bitmap.createBitmap(side, side, Bitmap.Config.ARGB_8888);
        var target = new Canvas(tile);
        target.translate(side / 2f, side / 2f);
        target.scale(scale, scale);
        target.translate(-(d.left + d.right) / 2, -(d.top + d.bottom) / 2);
        target.clipRect(d.left, d.top, d.right, d.bottom);
        var paint = new Paint(Paint.FILTER_BITMAP_FLAG);
        target.drawBitmap(image, 0, 0, paint);
        Detection.Mask m = d.mask;
        if (m != null) {
            // Interpolate probabilities first, then soften the boundary on the display grid.
            int[] pixels = new int[side * side];
            tile.getPixels(pixels, 0, side, 0, 0, side, side);
            float cx = (d.left + d.right) / 2, cy = (d.top + d.bottom) / 2;
            for (int y = 0; y < side; y++) {
                float sy = cy + (y + .5f - side / 2f) / scale;
                for (int x = 0; x < side; x++) {
                    if ((pixels[y * side + x] >>> 24) == 0) continue;
                    float sx = cx + (x + .5f - side / 2f) / scale;
                    float p = m.probabilityAt(sx, sy);
                    float t = Math.max(0, Math.min(1, (p - .35f) / .30f));
                    int alpha = Math.round(t * t * (3 - 2 * t) * 255);
                    pixels[y * side + x] = (pixels[y * side + x] & 0x00ffffff) | (alpha << 24);
                }
            }
            tile.setPixels(pixels, 0, side, 0, 0, side, side);
        }
        return tile;
    }
}
