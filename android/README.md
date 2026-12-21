# Sparrow for Android

Open **app** in Android Studio and run it on a phone. Tap the skateboard to see its mask, choose a photo or start the camera. The app works offline and asks for camera access only when you tap **Use camera**.

| Build variant | Best for | Model | Requires |
| --- | --- | --- | --- |
| `acceleratedDebug` | Ready-to-use detection and masks | Bundled Sparrow416 · GPU with CPU fallback | Android 8+, arm64 or x86-64 |
| `onnxDebug` | Detailed photo cutouts, custom classes, older devices | Dense or refined ONNX · CPU | Android 7+ |

Both variants show boxes on live video and soft masks on photos. Sparrow416 recognizes 80 COCO classes at 416 × 416. The kit also includes a 512 × 288 person detector for landscape video. These models use the dense head. Desktop refinement benchmarks describe a different inference path.

## Run the sample

Unzip **Sparrow-Android.zip** and open the folder containing `settings.gradle`. Use JDK 17 and Android SDK 35. Let Gradle sync, choose the build variant and run **app**. The first build downloads dependencies. The ZIP already contains the models and native libraries.

Tap **Use camera** and then **Stats** to inspect the latest 120 results. Analysis fps counts completed predictions. A smooth 30 fps preview can still show only ten new predictions per second. The app checks capture timestamps before reporting skipped frames. If they cannot be matched reliably, it displays “unknown”.

### Photo or camera?

The 1.2 Android Studio project includes two ONNX models. In **onnxDebug**, the app uses Refined 640 for still photos. Tap **Use camera** to switch to Dense 416 and **Stop camera** to return to the photo. The accelerated variant uses its bundled model throughout. Camera permission is optional.

## Add Sparrow to your app

For a first result, use the same skatepark photo and Refined 640 model as the sample. This path runs on the CPU on Android 7 or later. Use JDK 17 and compile SDK 35.

1. Extract the [Android Maven ZIP](https://github.com/Solenvo/sparrow/releases/download/v1.2.1/Sparrow-Android-Maven-1.2.1.zip) beside `settings.gradle.kts`. You should see `repository/com/`.
2. Copy [sparrow.onnx](https://github.com/Solenvo/sparrow/releases/download/v1.2.1/sparrow.onnx) and the [skatepark photo](https://raw.githubusercontent.com/Solenvo/sparrow/v1.2.1/docs/media/scene_skate_raw.jpg) into `app/src/main/assets/`. Name the photo `skate.jpg`.
3. Inside `dependencyResolutionManagement.repositories` in `settings.gradle.kts`, keep `google()` and `mavenCentral()` and add the following.

```kotlin
maven {
    url = uri("repository")
    content { includeGroup("com.solenvo.sparrow") }
}
```

Add the following to `app/build.gradle.kts` and sync Gradle.

```kotlin
android { androidResources { noCompress += "onnx" } }
dependencies { implementation("com.solenvo.sparrow:camera:1.2.1") }
```

Run this once from your activity, after `super.onCreate`. Put the imports at the top of the file.

```kotlin
import android.graphics.BitmapFactory
import android.util.Log
import com.solenvo.sparrow.SparrowDetector

// Inside onCreate
val context = applicationContext
Thread {
    val photo = context.assets.open("skate.jpg").use { BitmapFactory.decodeStream(it) }
    SparrowDetector.open(context, "sparrow.onnx").use { detector ->
        for (item in detector.detect(requireNotNull(photo))) {
            Log.i("Sparrow", "${item.label} ${item.score}")
        }
    }
}.start()
```

Filter Logcat for `Sparrow`. Look for `person` and `skateboard`. A detection includes its box and an optional soft mask. For video, reuse a single session on one worker and close it when the stream ends.

For automatic GPU selection, use `com.solenvo.sparrow:accelerated:1.2.1`, set `noCompress += "sp"` and follow the device requirements below. This library includes the model. The two sections below also show how to integrate using local AARs. Choose either Maven or AARs to avoid duplicate classes.

## GPU and CPU with LiteRT

Copy `sparrow-core.aar` and `sparrow-accelerated.aar` from `library/` to `app/libs/`. The second file contains the model, native code and four reference photos. Add these settings to your app’s `build.gradle.kts` with Google’s Maven repository and Maven Central enabled.

```kotlin
android {
    defaultConfig {
        minSdk = 26
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
    }
    androidResources { noCompress += "sp" }
}

dependencies {
    implementation(files("libs/sparrow-core.aar", "libs/sparrow-accelerated.aar"))
    implementation("androidx.camera:camera-core:1.4.2")
    implementation("com.google.ai.edge.litert:litert:1.4.2")
    implementation("com.google.ai.edge.litert:litert-gpu:1.4.2")
}
```

Open the detector once on a dedicated worker. Use that same thread for predictions and cleanup. This example runs one photo on the worker.

```kotlin
import com.solenvo.sparrow.SparrowLite

val objects = SparrowLite.open(context).use { detector ->
    val detections = detector.detect(photo)
    android.util.Log.i("Sparrow", "${detections.size} objects on ${detector.engine()}")
    detections
}
```

For live video keep the detector open and pass it to the [CameraX example](#live-camerax-preview). Use `Executors.newSingleThreadExecutor()` for the worker. A general coroutine dispatcher can move work between threads.

At startup Sparrow compares the GPU with the CPU on four bundled photos. This can take several seconds. The GPU must handle the convolutions and attention in one partition, reproduce all 38 detections with no extras and take at least 10% less time on the sample. Mean box IoU must reach 0.98, mean mask IoU 0.97 and the largest confidence change must stay within 0.03. This checks runtime agreement on those examples. Test your own scenes before choosing a confidence threshold.

If the GPU check fails, the detector stays on CPU. A recoverable GPU failure during use retries that frame once on CPU and keeps subsequent frames there. Use `SparrowLite.openCpu(context)` to skip the startup comparison.

## CPU and custom models with ONNX Runtime

For ONNX Runtime, copy `sparrow-core.aar` and `sparrow-camera.aar` into `app/libs/` and your chosen model into `app/src/main/assets/`. In the Android Studio ZIP, both libraries are in `library/` and the sample model is in `app/src/main/assets/`. Add the following to your app's `build.gradle.kts` using Google's Maven repository and Maven Central.

```kotlin
android {
    defaultConfig { minSdk = 24 }
    androidResources { noCompress += "onnx" }
}

dependencies {
    implementation(files("libs/sparrow-core.aar", "libs/sparrow-camera.aar"))
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.24.3")
    implementation("androidx.camera:camera-core:1.4.2")
}
```

If you prefer the source module, copy `core/` and `camera/` into your project, add `include(":core", ":camera")` to `settings.gradle.kts` and use `implementation(project(":camera"))` in place of the three dependencies. Keep the uncompressed asset setting so Android can map the model directly.

### Bring your own model

The library reads class names from fixed-size Dense and single-view Refined ONNX exports. Export your own checkpoint with `sparrow-vision[export]` installed.

```sh
sparrow export --model best.pt --format onnx-npu --imgsz 416 --output custom.onnx
```

For one class and boxes only, add `--no-masks --onnx-class car`, replacing `car` with a label from your checkpoint. Copy the file to your assets and pass its filename to `SparrowDetector.open`. Class indices refer to the exported model, so a single class always has index 0. Check the threshold on your own footage.

### One photo

Run this on a worker thread. For a stream, open the detector once and close it after the last frame. A session owns its tensor buffers and can be reused across successive photos.

```kotlin
import android.content.Context
import android.graphics.Bitmap
import com.solenvo.sparrow.Detection
import com.solenvo.sparrow.SparrowDetector

fun analyze(context: Context, photo: Bitmap): List<Detection> =
    SparrowDetector.open(context, "Sparrow416.onnx").use { detector ->
        detector.detect(photo)
    }
```

Each detection has a label, score, `left`, `top`, `right` and `bottom` in upright image pixels. If the bitmap still needs rotation, call `detector.detect(photo, 90, 0.45f, true)` for a 90° clockwise turn. Front camera preview mirroring is separate. The optional `mask` stays valid after the next prediction and after closing the session. Inside the box, use `mask.probabilityAt(x + 0.5f, y + 0.5f)` to sample a pixel center.

### Live CameraX preview

Use CameraX camera2, lifecycle and view 1.4.2 as in the sample. Request `android.permission.CAMERA` at runtime. Once permission is granted, bind the preview and analysis use cases to the same camera. Here `executor` is a single background executor, `detector` is already open and `previewView` is a CameraX PreviewView.

```kotlin
import androidx.camera.core.CameraSelector
import androidx.camera.core.Preview
import com.solenvo.sparrow.SparrowCamera

val preview = Preview.Builder().build()
preview.setSurfaceProvider(previewView.surfaceProvider)
val analysis = SparrowCamera.analysis(detector, executor, 0.45f, false,
    object : SparrowCamera.Listener {
        override fun onFrame(frame: SparrowCamera.Frame) {
            previewView.post {
                val sensor = previewView.sensorToViewTransform ?: return@post
                val toView = frame.toPreview(sensor)
                // Apply toView to the box corners before drawing on the preview.
                // frame.timestampNs identifies the camera frame.
                // frame.analysisNs / 1e6 gives analysis time in milliseconds.
            }
        }
        override fun onError(failure: RuntimeException) {
            android.util.Log.e("Camera", "Frame analysis failed", failure)
        }
    })
provider.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
```

The adapter owns and closes each frame, handles padded rows and drops stale frames when inference falls behind. Pass `true` for the fourth argument to decode masks with Sparrow416. On teardown, clear the analyzer, unbind your use cases and queue `detector.close()` on the same executor before shutting it down. The sample also handles permission denial and devices with only a front camera.

Timing starts when the analyzer receives the RGBA image and includes the pixel copy, preprocessing, inference and decoding. Camera capture, CameraX conversion, queueing and drawing are outside that interval.

## Build from a source checkout

Skip this section if you downloaded the ZIP. To build just the ONNX sample, install Sparrow with `python -m pip install -e '.[export]'`, run `python android/tools/export_models.py` from the repository root and select `onnxDebug`. The exporter compares the outputs against PyTorch. For Refined photos, save the standard `sparrow.onnx` as `app/src/main/assets/photos/sparrow.onnx` under `android/`. Without it the app uses Sparrow416 for photos too. The person model goes into the ONNX test assets.

To build the accelerated variant too, use the reference COCO checkpoint and Android NDK 27.1.12297006. After exporting the ONNX assets, run the following from the repository root.

```sh
python -m pip install ai-edge-litert==2.1.5 flatbuffers==25.12.19 onnx==1.21.0
python android/tools/export_lite.py
python android/tools/build_native.py --ndk "$ANDROID_HOME/ndk/27.1.12297006"
```

The converter checks the exact FP32 graph and a lossless compression round trip. The native build downloads four checksum-pinned TensorFlow headers and builds both 64-bit libraries.

## Verify the build

Use `gradlew.bat` on Windows. The first command builds and checks both variants. The second runs the rotation, mask, lifecycle and permissions checks on a connected device or emulator.

```sh
./gradlew :camera:testDebugUnitTest :app:assembleDebug :app:lintAcceleratedDebug :app:lintOnnxDebug
./gradlew :app:connectedAcceleratedDebugAndroidTest :app:connectedOnnxDebugAndroidTest
```

For timing, test a release build on a physical phone with your camera, resolution and recording settings.
