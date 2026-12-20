# Sparrow for iPhone

Start with a still photo if you need labels or masks. For live person detection, go to [the camera example](#run-on-your-iphone-ios-16-or-later). Both apps run on the device.

## Your first photo

Download the [Xcode project](https://github.com/Solenvo/sparrow/releases/download/v1.2.0/Sparrow-Xcode.zip) and open `apple/SparrowField.xcodeproj`. Choose the **SparrowPhoto** scheme, pick an iPhone simulator with iOS 16 or later and press **Run**. Tap **Skateboard** in the list. A yellow overlay should follow the board. The photo and model are bundled. This sample needs no camera access or signing on the simulator.

### Add detection to your app

1. In Xcode choose **File → Add Package Dependencies → Add Local**. Select the project's `apple/` directory and link **SparrowCamera** to your app. For Swift Package Manager, use `https://github.com/Solenvo/sparrow.git` and version **1.2.0**.
2. Drag `apple/PhotoModels/Objects640.mlpackage` and `apple/Resources/scene_skate_raw.jpg` into your app. Enable **Copy items if needed** and check your app's target. Keep the model package intact.
3. Add this function in a Swift file. Call it with `try await inspectSample()` from a task. Xcode compiles the package to `mlmodelc` during the build.

```swift
import UIKit
import SparrowCamera

func inspectSample() async throws -> [DetectedObject] {
    guard let url = Bundle.main.url(forResource: "Objects640", withExtension: "mlmodelc"),
          let photo = UIImage(named: "scene_skate_raw.jpg")?.cgImage
    else { throw CameraError.incompatibleModel }
    let detector = try ObjectDetector(compiledModelAt: url)
    let result = try detector.detect(photo, masks: true)
    for item in result.objects { print(item.label, item.score, item.rect) }
    return result.objects
}
```

Look for `person` and `skateboard` in the Xcode console. Replace the sample with an upright CGImage. Keep the detector on one background queue for repeated use. The [complete SwiftUI app](Photo/SparrowPhoto.swift) shows how to place a mask over the photo. The eight camera models below return boxes only.

## Camera framing

Find people in a live camera feed with `PersonDetector.detect(_:confidence:)`. Pass a `CVPixelBuffer` from AVFoundation and get boxes in the original frame's coordinates. The Swift package handles resizing, padding and duplicate suppression. Each Core ML model accepts an 8-bit image and applies normalization once.

## Run on your iPhone (iOS 16 or later)

Download **[Sparrow-Xcode.zip](https://github.com/Solenvo/sparrow/releases/download/v1.2.0/Sparrow-Xcode.zip)** on your Mac. The archive includes the Swift source and eight FP16 Core ML models in `apple/Models`. You can skip the Python export step.

1. Open `apple/SparrowField.xcodeproj` and select **SparrowField** for the camera.
2. Select your team under **Signing & Capabilities** and set a unique bundle identifier.
3. [Run the app on your connected iPhone](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices).

Developers who sign their own IPA can also find an unsigned app in the [camera builds](https://github.com/Solenvo/sparrow/actions/workflows/coreml.yml). These temporary build artifacts require a GitHub login.

Hold the phone in landscape. Start with **Sample → Refined → 512 → Auto**. Tap **Run 100 frames** to analyze the same skater repeatedly. The first ten warmup frames are excluded. Compare Dense with Refined on the same input before trying the rear camera. The two versions use the same checkpoint.

In **Camera**, press **Start camera** and allow access. Leave the phone pointed at the same scene for several minutes. **Stop** ends the run. The share button saves a JSON report. Switching settings clears the previous result, so save it first. Camera frames stay in memory and the report contains no images.

The screen shows p50 and p95 for the last 120 measured frames. The finished report covers the whole run and ten-second intervals. Total latency runs from a camera buffer through preparation, prediction, box decoding and suppression. It excludes camera acquisition, drawing and video encoding. **Drops** counts capture buffers discarded during analysis. Test alongside your own encoder to measure the effect on a stream.

## Add to a streaming app

In Xcode, use **File → Add Package Dependencies** and enter `https://github.com/Solenvo/sparrow.git` (version 1.1.0 or later). For a local copy, choose **Add Local** and select the `apple/` directory from the [Xcode project](#run-on-your-iphone-ios-16-or-later). Link **SparrowCamera** and add just one `.mlpackage` to your app target. The library itself contains no model weights.

For a 16:9 stream, try `RefinedWide512.mlpackage`. Xcode compiles it into `RefinedWide512.mlmodelc`. Look it up with `Bundle.main.url(forResource: "RefinedWide512", withExtension: "mlmodelc")` and pass the URL to the initializer below. Build the detector once, off the main thread. The example uses an upright, unmirrored rear camera frame.

```swift
import AVFoundation
import SparrowCamera

final class Analysis: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    private let detector: PersonDetector
    private let receive: (FrameResult, CMTime) -> Void

    init(model: URL, receive: @escaping (FrameResult, CMTime) -> Void) throws {
        detector = try PersonDetector(compiledModelAt: model, units: .all)
        self.receive = receive
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let buffer = CMSampleBufferGetImageBuffer(sample) else { return }
        do {
            let frame = try detector.detect(buffer, confidence: 0.45)
            receive(frame, CMSampleBufferGetPresentationTimeStamp(sample))
        } catch {
            print(error.localizedDescription)
        }
    }
}
```

Pass the compiled model URL from `Bundle.main.url(forResource: "Refined512", withExtension: "mlmodelc")`. Keep the delegate alive and use a dedicated serial analysis queue with `alwaysDiscardsLateVideoFrames = true`. If the encoder shares your capture callback, hand off at most one frame to a separate analysis queue and keep encoding. [Apple’s frame drop guide](https://developer.apple.com/library/archive/technotes/tn2445/_index.html) explains how to distinguish late frames from capture interruptions.

Discard stale results using the presentation timestamp before steering the camera. The sample app displays the entire frame with `.resizeAspect`. If your preview uses `.resizeAspectFill`, account for the preview crop when drawing boxes. Keep the steering calculation in frame coordinates.

Core ML can choose among CPU, GPU and Neural Engine. Selecting CPU + NE still allows CPU fallback. On iOS 18 and later, after timing ends, the app requests a compute plan. When available, the results and JSON report show how many operations prefer each device. These counts say nothing about the time spent on each chip. To inspect placement, use [Xcode’s Core ML performance report](https://developer.apple.com/documentation/coreml/analyzing-a-core-ml-model-s-performance-in-xcode) on the target device.

## Custom labels and masks

Use `ObjectDetector` for your own labels or the full 80-class model. Existing `PersonDetector` calls still work for camera framing.

Export a custom detector with image input. Replace `last.pt` with the weights from your training run.

```sh
sparrow export --model last.pt --format coreml --coreml-input image --npu \
  --imgsz 192 --no-masks --half --output Raccoon.mlpackage
```

Add the package to your app target. Xcode compiles it into an `mlmodelc` resource. Create the detector once, then call it on a serial background queue with upright frames.

```swift
import CoreVideo
import SparrowCamera

let detector = try ObjectDetector(compiledModelAt: modelURL)

func analyze(_ frame: CVPixelBuffer) throws {
    let result = try detector.detect(frame, confidence: 0.45, masks: false)
    for object in result.objects {
        print(object.label, object.score, object.rect)
    }
}
```

Here `modelURL` is the URL returned by `Bundle.main.url(forResource: "Raccoon", withExtension: "mlmodelc")` after checking it exists. Labels come from the model. The same code handles an 80-class export.

To extract masks, export segmentation weights using `--model sparrow --imgsz 416` and omit `--no-masks`. Check `detector.hasMasks` before requesting `masks: true`. Each `object.mask` is a crop whose `x` and `y` locate its upper-left corner in the original frame. The `pixels` array stores one byte per pixel in row order, with 255 for foreground. Request masks only on frames where the app needs them. The timings below cover people detection.

## Export a model

Use Python 3.12 on macOS or Linux. Camera export requires Sparrow 1.1 or later. From a source checkout, use `python -m pip install -e '.[coreml]'` in place of the first command.

```sh
python -m pip install 'sparrow-vision[coreml]>=1.1'
sparrow export --model sparrow --format coreml --coreml-input image \
  --imgsz 512 --no-masks --half --npu --coreml-class person \
  --output Person512.mlpackage
```

For the refined model, omit `--npu --coreml-class person`. For all eight combinations run `python apple/tools/export_models.py`. Add `--verify` on macOS to compare Core ML and PyTorch on four photographs. Use the same input dimensions and frame for each comparison.

| Model | Output | Postprocessing |
| --- | --- | --- |
| Dense (`Person` files) | `boxes [1,N,4]` and `scores [1,N,1]` | One score per location. Apply a confidence threshold and NMS. |
| Refined | `detections [1,K,6]` | Read x1, y1, x2, y2, score and class. Keep class 0 for people and apply NMS. |

Both paths omit mask outputs. The dense Person graph removes unused class projections, TopK and grid sampling. Refined keeps Sparrow’s edge and score refinement. The `npu` flag selects the graph. Core ML decides where each operation runs.

Read the row count and strides from each output array. For example, Refined 416 returns 514 rows and Refined Wide returns 438. The 512 and 640 squares both return 640. These are candidates before filtering.

Square inputs are 416, 512 and 640. Wide512 is 512 × 288 for a landscape 16:9 camera. It preserves the scale of a player in a 512 × 512 letterboxed frame while processing 44% fewer pixels. Padding and context change, so measure both on the same game.

Feed the `images` input a BGRA pixel buffer at the chosen dimensions. Preserve aspect ratio, round each scaled dimension to the nearest integer (ties to even) and center the image on RGB (114, 114, 114). Divide any odd padding with the extra pixel at the right or bottom. Boxes use a top-left origin. Subtract the padding, undo each axis scale and clip to the original frame.

## Choosing an input size

For automatic framing, start with **Refined 512**. Try **Dense 640** if you miss players at the far end of the field. In the sports subset, Dense 640 found 50 more small people but produced 113 more false detections. If the phone has the headroom, **Refined 640** found the most small people.

### Live camera on iPhone 16 Pro

We timed person detection from a 720p camera buffer to the final boxes. Each run averaged 30 fps. The app analyzed 7,655 frames and reported no drops.

| Model | Scene | Duration | Frames | p50 | p95 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Refined Wide (512 × 288) | Match | 53.1 s | 1,594 | 18.54 ms | 19.82 ms |
| Refined 640 | Match | 56.7 s | 1,702 | 29.54 ms | 40.48 ms |
| Dense 640 | Quiet scene | 118.8 s | 3,565 | 14.63 ms | 15.55 ms |
| Refined 512 | Initial check | 26.5 s | 794 | 27.94 ms | 31.19 ms |

The phone was charging over USB. All 27 iOS thermal readings were nominal. The longest run lasted just under two minutes with video encoding off. Sustained streaming remains untested.

[Inspect the intervals](https://sparrow.solenvo.com/docs/iphone/#thermal) · [Compare all eight models](https://sparrow.solenvo.com/docs/iphone/#compare)

### Sports scenes on Core ML

We ran the eight FP16 packages on a Mac using 429 COCO val2017 photos with sports equipment. The 1,989 person annotations include spectators. AP averages box IoU thresholds 0.50 through 0.95. Counts and precision use confidence 0.45 and IoU 0.50. The 598 small people each have an annotated area below 32² pixels in the original image.

| Input | Graph | Person AP | Small people found | Precision | False detections |
| --- | --- | ---: | ---: | ---: | ---: |
| 416 | Dense | 52.11 | 188 / 598 | 83.4% | 283 |
| 416 | Refined | 58.31 | 203 / 598 | 86.4% | 229 |
| 512 | Dense | 55.53 | 223 / 598 | 83.2% | 301 |
| 512 | Refined | 62.21 | 255 / 598 | 85.7% | 258 |
| 640 | Dense | 58.49 | 305 / 598 | 81.1% | 371 |
| 640 | Refined | 64.61 | 343 / 598 | 81.6% | 368 |
| 512 × 288 | Dense | 50.24 | 160 / 598 | 80.3% | 335 |
| 512 × 288 | Refined | 55.83 | 174 / 598 | 87.4% | 198 |

In the [Mac evaluation](https://github.com/Solenvo/sparrow/actions/runs/50042206276), the largest person AP difference between [Core ML](benchmarks/sports-people-coreml.json) and the [FP32 source models](benchmarks/sports-people-fp32.json) was 0.17 points. This test uses the same resized photographs for both runtimes. Camera color conversion and resizing can change a prediction.

### All 5,000 COCO val2017 images

The [full evaluation](benchmarks/coco-people-fp32.json) uses the PyTorch FP32 source models. Recall uses the same confidence and IoU settings as above.

| Input | Graph | Person AP | Small AP | Small recall |
| --- | --- | ---: | ---: | ---: |
| 416 | Dense | 41.18 | 14.41 | 27.1% |
| 416 | Refined | 47.52 | 21.95 | 32.1% |
| 512 | Dense | 45.17 | 19.05 | 35.6% |
| 512 | Refined | 51.89 | 28.24 | 41.7% |
| 640 | Dense | 48.37 | 24.03 | 44.3% |
| 640 | Refined | 54.95 | 32.79 | 49.1% |
| 512 × 288 | Dense | 39.45 | 13.16 | 23.5% |
| 512 × 288 | Refined | 45.20 | 19.33 | 27.7% |

Wide inputs keep the whole photograph, so tall photos receive more padding. **For a 16:9 camera**, compare Wide and square 512 on the same feed. In [125 COCO photos close to 16:9](benchmarks/landscape-people-fp32.json), Refined Wide found 68 of 147 small people and Refined 512 found 64. Overall person AP favored the square input, 47.92 to 45.44. Only seven of those photos belong to the sports subset.

## Reproduce the person evaluation

Install `pycocotools` alongside Sparrow and supply the official COCO val2017 images and instance annotations.

```sh
python apple/tools/evaluate_people.py --images /path/to/val2017 \
  --annotations /path/to/annotations/instances_val2017.json
```

The default measures the FP32 source graphs with person-only NMS at 0.65 IoU. Add `--packages apple/Models` on macOS to evaluate converted models. Add `--sports` to select the 429 images with a sports ball, baseball bat, baseball glove, tennis racket or frisbee. The evaluation counts every non-crowd person.

For the landscape check, keep images satisfying `abs(width / height - 16 / 9) < 0.05` and their corresponding annotations. Run the default evaluation with that JSON. Evaluating distant players and occlusions requires labeled game footage.

## Build and test from source

On a Mac with Xcode and XcodeGen, run these commands from the repository root after installing the Python dependencies.

```sh
python apple/tools/export_models.py --verify
sparrow export --model sparrow --format coreml --coreml-input image --half \
  --imgsz 640 --output apple/PhotoModels/Objects640.mlpackage
bash apple/tools/prepare.sh
cd apple
swift test -c release
swift run -c release sparrow-bench Models ../docs/media/scene_skate_raw.jpg ../docs/media/scene_sparrow_raw.jpg timings.json
```

The Mac benchmark starts with a decoded pixel buffer and uses the same Swift code as the app. It measures the Mac running it. Only a physical phone can tell you how that phone behaves under sustained load.
