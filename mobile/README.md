# Sparrow on mobile

Choose the result your app needs. The examples process images locally and use the same public Sparrow checkpoint. Their input sizes and decoding steps differ.

| Platform | Start here | Input | Result |
| --- | --- | --- | --- |
| Android 7.0+ | [Android Studio and Kotlin](../android/README.md) | Bitmap or CameraX frame | 80 COCO classes with optional masks, or person boxes |
| iOS 16+ | [Swift and AVFoundation](../apple/README.md#add-to-a-streaming-app) | CVPixelBuffer | Person boxes and frame timings |
| Mobile browser | [JavaScript example](web/README.md) | Image, canvas or video frame | 80 COCO classes with soft masks and cutouts |

For a landscape sports feed start with a 512 × 288 person detector. For photos use the Android or browser example. Both open on the same skatepark image so you can check your setup without sharing a personal photo. All three examples return detections per frame. Tracking identities and moving a camera are separate application decisions.

## Try a prepared example

Choose one ZIP from the [Sparrow 1.1 release](https://github.com/Solenvo/sparrow/releases/tag/v1.1.0). Each includes the models it needs.

- **[Sparrow-Android.zip](https://github.com/Solenvo/sparrow/releases/download/v1.1.0/Sparrow-Android.zip)**. Open the folder in Android Studio and run **app**. Tap the skateboard to see its mask. Choose `acceleratedDebug` for automatic GPU selection on 64-bit Android 8+ or `onnxDebug` for a custom model. See [integration instructions](../android/README.md).
- **[Sparrow-Xcode.zip](https://github.com/Solenvo/sparrow/releases/download/v1.1.0/Sparrow-Xcode.zip)**. Open the Xcode project, choose your team and bundle identifier, then run on your phone. For an existing app, link `SparrowCamera` and add one model from `apple/Models/`. See [measurements on iPhone 16 Pro](https://sparrow.solenvo.com/docs/iphone/).
- **[Sparrow-Web.zip](https://github.com/Solenvo/sparrow/releases/download/v1.1.0/Sparrow-Web.zip)**. Serve the contents as static files. Import `Sparrow` from `sparrow.js`. For a hosted example, [try a photo](https://sparrow.solenvo.com/#inspection).

Initialize the detector once, keep inference off the UI thread and avoid queuing frames. Check the preview crop, orientation and mirroring before drawing boxes. Use a physical phone for timing. Desktop and emulator results cannot predict sustained speed on a handset.

## Build the local archives

From the repository root, `python mobile/build.py` prepares the browser example under `build/mobile/web`. It reuses the site's model, runtime, preprocessing and mask decoder. To check a phone-sized viewport and the PNG download, install Playwright and its Chromium browser, then run `python mobile/verify_web.py build/mobile/web`.

To include Android, [prepare the models and native libraries](../android/README.md#build-from-a-source-checkout) first. Use JDK 17 and Android SDK 35. On Windows run the equivalent Gradle commands with `gradlew.bat`.

```sh
(cd android && ./gradlew :camera:testDebugUnitTest :core:assembleRelease :camera:assembleRelease :accelerated:assembleRelease :app:assembleDebug)
python mobile/build.py --android
```

Add `--xcode /path/to/Sparrow-Field-Xcode.zip` to include Apple's eight builds. Use a matching [camera build](../.github/workflows/coreml.yml) from the same Swift source. The packager checks the library sources and Core ML manifests and only includes the app project, models, library code, instructions and notices. No signing material is needed for packaging.

For a release, build all three projects together and check the archives.

```sh
python mobile/build.py --android --xcode /path/to/Sparrow-Field-Xcode.zip
(cd build/mobile && sha256sum -c MOBILE-SHA256SUMS.txt)
```

Attach the three `Sparrow-*.zip` files and `MOBILE-SHA256SUMS.txt` to the same GitHub release as the Python package. The build script writes local files only. Add `--individual` for smaller single-model integration kits.
