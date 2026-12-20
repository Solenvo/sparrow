package com.solenvo.sparrow.sample;

import android.Manifest;
import android.app.AlertDialog;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.Color;
import android.graphics.Matrix;
import android.graphics.Typeface;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CaptureRequest;
import android.net.Uri;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.ComponentActivity;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.camera.camera2.interop.Camera2Interop;
import androidx.camera.camera2.interop.ExperimentalCamera2Interop;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;

import com.solenvo.sparrow.SparrowCamera;
import com.solenvo.sparrow.Detector;
import com.solenvo.sparrow.Detection;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import static android.view.ViewGroup.LayoutParams.MATCH_PARENT;
import static android.view.ViewGroup.LayoutParams.WRAP_CONTENT;

public final class MainActivity extends ComponentActivity {
    private static final int INK = 0xff142236;
    private static final int BLUE = 0xff215cbe;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private ProcessCameraProvider provider;
    private ImageAnalysis analysis;
    private Detector detector, photoDetector;
    private PreviewView preview;
    private SceneView scene;
    private InstanceStrip strip;
    private FrameLayout stage;
    private LinearLayout details;
    private ImageView cutout;
    private TextView className, score, size;
    private TextView title, status;
    private Button camera, compare, photo;
    private FrameStats liveStats;
    private boolean original, live, resumeCamera;
    private int generation;
    private Uri selected;

    private final ActivityResultLauncher<String> picker =
            registerForActivityResult(new ActivityResultContracts.GetContent(), uri -> {
                if (uri != null) showPhoto(uri);
            });
    private final ActivityResultLauncher<String> permission =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), allowed -> {
                if (allowed) startCamera();
                else Toast.makeText(this, R.string.camera_denied, Toast.LENGTH_LONG).show();
            });

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        createLayout();
        camera.setOnClickListener(v -> {
            if (live) showPhoto(selected);
            else if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                startCamera();
            } else permission.launch(Manifest.permission.CAMERA);
        });
        photo.setOnClickListener(v -> picker.launch("image/*"));
        compare.setOnClickListener(v -> {
            if (live) {
                showStats();
                return;
            }
            original = !original;
            scene.original(original);
            compare.setText(original ? R.string.show_masks : R.string.show_original);
        });
        String saved = state == null ? null : state.getString("photo");
        resumeCamera = state != null && state.getBoolean("live")
                && checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
        showPhoto(saved == null ? null : Uri.parse(saved));
    }

    private void showPhoto(Uri uri) {
        stopCamera();
        int request = ++generation;
        original = false;
        scene.original(false);
        camera.setText(R.string.camera);
        compare.setText(R.string.show_original);
        compare.setVisibility(View.INVISIBLE);
        strip.clear();
        details.setVisibility(View.GONE);
        scene.detailHeight(0);
        stage.setBackgroundColor(Color.WHITE);
        title.setText(uri == null ? R.string.sample : R.string.selected_photo);
        preview.setVisibility(View.GONE);
        camera.setEnabled(false);
        photo.setEnabled(false);
        status.setText(detector == null ? R.string.waiting : R.string.reading);
        worker.execute(() -> {
            try {
                if (detector == null) detector = SampleModel.open(this);
                if (photoDetector == null) photoDetector = SampleModel.forPhotos(this, detector);
                var image = Photo.load(this, uri);
                long start = SystemClock.elapsedRealtime();
                var detections = photoDetector.detect(image);
                long ms = SystemClock.elapsedRealtime() - start;
                String engine = photoDetector.engine();
                runOnUiThread(() -> {
                    if (generation != request) return;
                    selected = uri;
                    scene.still(image, detections);
                    if (!detections.isEmpty()) inspect(image, detections.get(0));
                    strip.display(image, detections, index -> {
                        scene.select(index);
                        inspect(image, detections.get(index));
                        if (original) compare.performClick();
                    });
                    String text = getString(R.string.detail, count(detections.size()), ms, engine);
                    status.setText(photoDetector == detector ? text : getString(R.string.refined, text));
                    compare.setVisibility(detections.isEmpty() ? View.INVISIBLE : View.VISIBLE);
                    camera.setEnabled(true);
                    photo.setEnabled(true);
                    if (resumeCamera) {
                        resumeCamera = false;
                        startCamera();
                    }
                });
            } catch (Exception failure) {
                Log.e("Sparrow", "Photo analysis failed", failure);
                runOnUiThread(() -> {
                    if (generation != request) return;
                    if (photoDetector == null) status.setText(R.string.model_error);
                    else if (uri != null) {
                        Toast.makeText(this, R.string.photo_error, Toast.LENGTH_LONG).show();
                        showPhoto(null);
                    } else status.setText(R.string.photo_error);
                });
            }
        });
    }

    private void inspect(Bitmap image, Detection d) {
        // Use the spare height under a landscape photograph for an isolated mask.
        stage.post(() -> {
            if (live || isDestroyed()) return;
            int space = stage.getHeight() - stage.getWidth() * image.getHeight() / image.getWidth();
            if (space < px(144) || d.mask == null) return;
            int h = Math.min(px(194), space - px(16));
            scene.detailHeight(h);
            details.getLayoutParams().height = h;
            details.setVisibility(View.VISIBLE);
            details.requestLayout();
            cutout.setImageBitmap(InstanceStrip.cutout(image, d, 416));
            className.setText(d.label);
            score.setText(getString(R.string.confidence, Math.round(d.score * 100)));
            size.setText(getString(R.string.size, Math.round(d.right - d.left), Math.round(d.bottom - d.top)));
        });
    }

    private String count(int n) {
        if (n == 0) return getString(R.string.no_objects);
        return getResources().getQuantityString(R.plurals.objects, n, n);
    }

    private void showStats() {
        int n = liveStats.count();
        if (n < 2) return;
        int total = liveStats.captureCount();
        String coverage = total < 0 ? getString(R.string.no_count)
                : getString(R.string.coverage, n, total, total - n);
        String text = getString(R.string.timings, n, liveStats.fps(),
                liveStats.percentileMs(50), liveStats.percentileMs(95));
        new AlertDialog.Builder(this).setTitle(R.string.analysis)
                .setMessage(text + "\n\n" + coverage + "\n\n" + getString(R.string.stats_note))
                .setPositiveButton(android.R.string.ok, null).show();
    }

    @androidx.annotation.OptIn(markerClass = ExperimentalCamera2Interop.class)
    private void startCamera() {
        int request = ++generation;
        live = true;
        FrameStats stats = new FrameStats();
        liveStats = stats;
        strip.clear();
        details.setVisibility(View.GONE);
        cutout.setImageDrawable(null);
        stage.setBackgroundColor(INK);
        preview.setVisibility(View.VISIBLE);
        compare.setText(R.string.stats);
        compare.setVisibility(View.INVISIBLE);
        scene.original(false);
        scene.live(new Matrix(), java.util.Collections.emptyList());
        title.setText(R.string.live);
        status.setText(R.string.camera_starting);
        camera.setText(R.string.stop);
        var future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            if (generation != request) return;
            try {
                provider = future.get();
                var selector = provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
                        ? CameraSelector.DEFAULT_BACK_CAMERA : CameraSelector.DEFAULT_FRONT_CAMERA;
                Preview.Builder builder = new Preview.Builder();
                new Camera2Interop.Extender<>(builder).setSessionCaptureCallback(
                        new CameraCaptureSession.CaptureCallback() {
                            @Override public void onCaptureStarted(CameraCaptureSession session,
                                    CaptureRequest request, long timestamp, long frameNumber) {
                                stats.capture(timestamp, frameNumber);
                            }
                        });
                Preview feed = builder.build();
                feed.setSurfaceProvider(preview.getSurfaceProvider());
                analysis = SparrowCamera.analysis(detector, worker, 0.45f, false, new SparrowCamera.Listener() {
                    private long lastUpdate;

                    @Override public void onFrame(SparrowCamera.Frame frame) {
                        runOnUiThread(() -> {
                            if (generation != request) return;
                            stats.record(frame.timestampNs, frame.analysisNs);
                            Matrix transform = preview.getSensorToViewTransform();
                            if (transform == null) return;
                            scene.live(frame.toPreview(transform), frame.detections);
                            if (stats.count() >= 2 && frame.timestampNs - lastUpdate >= 1_000_000_000L) {
                                lastUpdate = frame.timestampNs;
                                compare.setVisibility(View.VISIBLE);
                                status.setText(getString(R.string.live_rate, count(frame.detections.size()), stats.fps(), detector.engine()));
                            }
                        });
                    }

                    @Override public void onError(RuntimeException failure) {
                        runOnUiThread(() -> cameraFailed(request, failure));
                    }
                });
                provider.bindToLifecycle(this, selector, feed, analysis);
            } catch (Exception failure) {
                cameraFailed(request, failure);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void cameraFailed(int request, Exception error) {
        if (generation != request) return;
        Log.w("Sparrow", "Camera unavailable", error);
        Toast.makeText(this, R.string.camera_error, Toast.LENGTH_LONG).show();
        showPhoto(selected);
    }

    private void stopCamera() {
        live = false;
        if (analysis != null) analysis.clearAnalyzer();
        if (provider != null) provider.unbindAll();
    }

    @Override protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        state.putBoolean("live", live);
        if (selected != null) state.putString("photo", selected.toString());
    }

    @Override protected void onDestroy() {
        generation++;
        stopCamera();
        worker.execute(() -> {
            try {
                if (photoDetector != null && photoDetector != detector) photoDetector.close();
            } finally {
                if (detector != null) detector.close();
            }
        });
        worker.shutdown();
        super.onDestroy();
    }

    private int px(int dp) {
        return Math.round(dp * getResources().getDisplayMetrics().density);
    }

    private TextView text(int size, int color, boolean bold) {
        var label = new TextView(this);
        label.setTextSize(size);
        label.setTextColor(color);
        label.setTypeface(Typeface.create(bold ? "sans-serif-medium" : "sans-serif", Typeface.NORMAL));
        return label;
    }

    private Button button(int label, boolean primary) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextSize(15);
        b.setLetterSpacing(0);
        b.setTextColor(primary ? Color.WHITE : BLUE);
        b.setBackgroundTintList(android.content.res.ColorStateList.valueOf(primary ? BLUE : 0xffedf2fa));
        b.setStateListAnimator(null);
        return b;
    }

    private void createLayout() {
        boolean wide = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        var root = new LinearLayout(this);
        root.setOrientation(wide ? LinearLayout.HORIZONTAL : LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.WHITE);
        setContentView(root);
        ViewCompat.setOnApplyWindowInsetsListener(root, (v, insets) -> {
            var bars = insets.getInsets(WindowInsetsCompat.Type.systemBars() | WindowInsetsCompat.Type.displayCutout());
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
            return insets;
        });
        var header = new LinearLayout(this);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(px(19), px(12), px(19), px(12));
        ImageView mark = new ImageView(this);
        mark.setImageResource(R.drawable.sparrow);
        header.addView(mark, px(32), px(32));
        TextView name = text(21, INK, true);
        name.setText(R.string.app_name);
        name.setPadding(px(10), 0, 0, 0);
        header.addView(name);
        if (!wide) root.addView(header, MATCH_PARENT, WRAP_CONTENT);

        stage = new FrameLayout(this);
        preview = new PreviewView(this);
        preview.setImplementationMode(PreviewView.ImplementationMode.COMPATIBLE);
        scene = new SceneView(this);
        stage.addView(preview, MATCH_PARENT, MATCH_PARENT);
        stage.addView(scene, MATCH_PARENT, MATCH_PARENT);
        details = new LinearLayout(this);
        details.setGravity(Gravity.CENTER);
        cutout = new ImageView(this);
        details.addView(cutout, px(140), MATCH_PARENT);
        var stats = new LinearLayout(this);
        stats.setPadding(px(20), 0, 0, 0);
        stats.setOrientation(LinearLayout.VERTICAL);
        className = text(21, INK, true);
        score = text(14, 0xff4c5c71, false);
        score.setPadding(0, px(6), 0, px(3));
        size = text(14, 0xff4c5c71, false);
        stats.addView(className);
        stats.addView(score);
        stats.addView(size);
        details.addView(stats);
        stage.addView(details, new FrameLayout.LayoutParams(MATCH_PARENT, px(150), Gravity.BOTTOM));
        root.addView(stage, new LinearLayout.LayoutParams(wide ? 0 : MATCH_PARENT, wide ? MATCH_PARENT : 0, 1));
        var controls = new LinearLayout(this);
        controls.setOrientation(LinearLayout.VERTICAL);
        controls.setGravity(Gravity.CENTER_VERTICAL);
        if (wide) controls.addView(header);
        var caption = new LinearLayout(this);
        caption.setGravity(Gravity.CENTER_VERTICAL);
        caption.setPadding(px(20), px(14), px(12), px(4));
        var lines = new LinearLayout(this);
        lines.setOrientation(LinearLayout.VERTICAL);
        title = text(20, INK, true);
        status = text(14, 0xff4c5c71, false);
        lines.addView(title);
        lines.addView(status);
        caption.addView(lines, new LinearLayout.LayoutParams(0, WRAP_CONTENT, 1));
        compare = button(R.string.show_original, false);
        compare.setBackgroundColor(Color.TRANSPARENT);
        caption.addView(compare);
        controls.addView(caption);
        strip = new InstanceStrip(this);
        controls.addView(strip, MATCH_PARENT, WRAP_CONTENT);
        camera = button(R.string.camera, true);
        photo = button(R.string.photo, false);
        var buttons = new LinearLayout(this);
        buttons.setPadding(px(14), px(8), px(14), px(8));
        buttons.addView(camera, new LinearLayout.LayoutParams(0, px(58), 1));
        buttons.addView(photo, new LinearLayout.LayoutParams(0, px(58), 1));
        controls.addView(buttons);
        var privacy = text(13, 0xff4c5c71, false);
        privacy.setPadding(px(16), 0, px(16), px(18));
        privacy.setGravity(Gravity.CENTER);
        privacy.setText(R.string.on_device);
        controls.addView(privacy);
        var scroll = new android.widget.ScrollView(this);
        scroll.setFillViewport(true);
        scroll.addView(controls);
        root.addView(scroll, wide ? px(328) : MATCH_PARENT, wide ? MATCH_PARENT : WRAP_CONTENT);
    }
}
