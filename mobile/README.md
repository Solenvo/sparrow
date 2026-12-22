# Sparrow on mobile

Choose the result your app needs. The examples process images locally and use the same public Sparrow checkpoint. Their input sizes and decoding steps differ.

| Platform | Start here | Input | Result |
| --- | --- | --- | --- |
| Android 7.0+ | [Android Studio and Kotlin](../android/README.md) | Bitmap or CameraX frame | 80 COCO classes with optional masks, or person boxes |
| iOS 16+ | [Swift and Core ML](../apple/README.md) | CGImage or CVPixelBuffer | 80 COCO classes with optional masks, custom labels or person boxes |
| Mobile browser | [JavaScript example](web/README.md) | Image, canvas or video frame | 80 COCO classes or [your own labels](web/README.md#use-your-own-model), with cutouts for segmentation |

For a landscape sports feed start with a 512 × 288 person detector. For photos, all three sample apps open on the same skatepark image so you can check your setup without sharing a personal photo. All three examples return detections per frame. Tracking identities and moving a camera are separate application decisions.

## Choose the graph

**640 describes the size of the input.** Dense and Refined can use exactly the same photo at 640 × 640. Dense returns candidates from every grid location. Refined takes another look at the edges of selected boxes and adjusts the mask coefficients. Choose Refined for detailed cutouts. Try Dense if latency matters more or the device cannot run TopK or GridSample. [Compare COCO accuracy](../README.md#coco-val2017).

### One photo on iPhone 16 Pro

We ran ten warmups and 100 predictions per model on the same photo with the original 1.1 Core ML packages. Median time includes resizing, inference and decoding people boxes. These results exclude masks. [Download the timings](https://sparrow.solenvo.com/docs/iphone/data/photo.csv).

| Input | Dense | Refined |
| --- | ---: | ---: |
| 416 × 416 | 4.52 ms | 14.14 ms |
| 512 × 512 | 8.40 ms | 14.58 ms |
| 640 × 640 | 11.29 ms | 14.63 ms |
| 512 × 288 | 1.76 ms | 17.27 ms |

At 640 the faster graph saved 3.34 ms. In a separate [test of 429 sports photos](../apple/README.md#sports-scenes-on-core-ml), Refined found 343 of 598 small people and Dense found 305. For camera framing, check the most distant player at your intended threshold. These phone timings predate the Dense geometry correction in this checkout.

## OnePlus 15 camera run

We ran the 1.1 Android app at 416 × 416 on the GPU with Android 16 and confidence 0.45. After one second of warmup, it analyzed 9,003 of 9,003 frames in five minutes. Median time from receiving a camera buffer to returning boxes was 25.68 ms, with a p95 of 28.65 ms. Android reported moderate thermal pressure in the last minute. [Minute-by-minute data](https://sparrow.solenvo.com/docs/mobile/oneplus-15.csv)

## Try a prepared example

Choose one ZIP from the [Sparrow 1.3.0 release](https://github.com/Solenvo/sparrow/releases/tag/v1.3.0). Each includes the models it needs.

- **[Sparrow-Android.zip](https://github.com/Solenvo/sparrow/releases/download/v1.3.0/Sparrow-Android.zip)**. Open the folder in Android Studio and run **app**. Tap the skateboard to see its mask. Choose `onnxDebug` for detailed photos or `acceleratedDebug` for automatic GPU selection on 64-bit Android 8+. See [integration instructions](../android/README.md).
- **[Sparrow-Xcode.zip](https://github.com/Solenvo/sparrow/releases/download/v1.3.0/Sparrow-Xcode.zip)**. Run **SparrowPhoto** in the simulator for cutouts. For live person detection, choose **SparrowField**, select your team and bundle identifier and run on your phone. See [measurements on iPhone 16 Pro](https://sparrow.solenvo.com/docs/iphone/).
- **[Sparrow-Web.zip](https://github.com/Solenvo/sparrow/releases/latest/download/Sparrow-Web.zip)**. Serve the contents as static files or [install Sparrow from npm](web/README.md#use-typescript-or-a-bundler). [Try a photo](https://sparrow.solenvo.com/examples/web/).

Initialize the detector once, keep inference off the UI thread and avoid queuing frames. Check the preview crop, orientation and mirroring before drawing boxes. Use a physical phone for timing. Desktop and emulator results cannot predict sustained speed on a handset.

## Add Sparrow to an existing app

Follow the [Kotlin](../android/README.md#add-sparrow-to-your-app), [Swift](../apple/README.md#add-detection-to-your-app) or [TypeScript](web/README.md#use-typescript-or-a-bundler) guide. For a smaller download, use the [Swift photo kit](https://github.com/Solenvo/sparrow/releases/download/v1.3.0/Swift-Objects640.zip) with its [short example](Photo.md).

## Build the local archives

From the repository root, `python mobile/build.py` builds the CPU example in `build/mobile/web` using only the files in the checkout. For WebGPU with automatic CPU fallback, use the same runtime as [Sparrow Offline](../offline/README.md).

```sh
python -m pip install onnx==1.21.0
mkdir -p build/runtime
(cd build/runtime && npm pack onnxruntime-web@1.22.0 --ignore-scripts --silent && tar -xzf onnxruntime-web-1.22.0.tgz package/dist)
python mobile/build.py --ort-dist build/runtime/package/dist --npm
```

`--npm` looks for this runtime in `build/runtime/package/dist` by default. To check a phone-sized viewport and the PNG download, install Playwright and its Chromium browser, then run `python mobile/verify_web.py build/mobile/web`.

To include Android, [prepare the models and native libraries](../android/README.md#build-from-a-source-checkout) first. Use JDK 17 and Android SDK 35. On Windows run the equivalent Gradle commands with `gradlew.bat`.

```sh
(cd android && ./gradlew :camera:testDebugUnitTest :core:assembleRelease :camera:assembleRelease :accelerated:assembleRelease :app:assembleDebug)
python mobile/build.py --android
```

Add `--xcode /path/to/Sparrow-Field-Xcode.zip` to include the Swift examples, eight camera packages and the photo model. Use a matching [camera build](../.github/workflows/coreml.yml) from the same Swift source. The packager checks the library sources and Core ML manifests and only includes the app project, models, library code, instructions and notices. No signing material is needed for packaging.

For a release, use the [standard ONNX export](../DEPLOYMENT.md#run-without-pytorch) and Node.js 18 or later. Generate the Android artifacts in the local Gradle repository, build all three projects together and check the archives.

```sh
(cd android && ./gradlew :core:publishReleasePublicationToStarterRepository :camera:publishReleasePublicationToStarterRepository :accelerated:publishReleasePublicationToStarterRepository)
python mobile/build.py --android --xcode /path/to/Sparrow-Field-Xcode.zip \
  --photo-onnx build/onnx/sparrow.onnx --maven-version 1.3.0 --npm --individual
(cd build/mobile && sha256sum -c MOBILE-SHA256SUMS.txt)
```

Attach every file listed in `MOBILE-SHA256SUMS.txt` and the manifest itself to the same GitHub release as the Python package. The build script writes local files only.
