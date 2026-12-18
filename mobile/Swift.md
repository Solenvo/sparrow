# Detect people with MODEL_NAME

This folder contains a local Swift package and one FP16 Core ML model. Xcode compiles the model when building your app. It requires no network calls, Python setup or account with Solenvo.

1. In Xcode use **File → Add Package Dependencies → Add Local**. Select the folder containing this README and `Package.swift`, then link **SparrowCamera** to your app.
2. Drag **MODEL_NAME.mlpackage** into Xcode as one package and select your app target. Leave the JSON file out of the target.
3. Build for iOS 16 or later. Initialize the detector once on a serial background queue.

```swift
import CoreVideo
import Foundation
import SparrowCamera

func cameraDetector() throws -> PersonDetector {
    guard let model = Bundle.main.url(forResource: "MODEL_NAME", withExtension: "mlmodelc") else {
        throw CocoaError(.fileNoSuchFile)
    }
    return try PersonDetector(compiledModelAt: model)
}

func people(in buffer: CVPixelBuffer, using detector: PersonDetector) throws -> [PersonBox] {
    try detector.detect(buffer, confidence: 0.45).people
}
```

Pass upright, unmirrored frames. The returned rectangles use the original frame's pixel coordinates, starting at the top left. The result is a list of people in the current frame. The library does not assign identities across frames.

For live capture add a camera usage description, request camera access and set `alwaysDiscardsLateVideoFrames` on your AVFoundation output. See the [complete capture delegate](https://github.com/Solenvo/sparrow/tree/main/apple#add-to-a-streaming-app) and [iPhone measurements](https://sparrow.solenvo.com/docs/iphone/).
