# A first photo in Swift

This kit includes the SparrowCamera package, the 80-class Refined 640 model and one skatepark photo. Use Xcode and an iOS 16 or later target.

1. Choose **File → Add Package Dependencies → Add Local**, select this folder and link **SparrowCamera**.
2. Drag `Objects640.mlpackage` and `scene_skate_raw.jpg` into your app target. Enable **Copy items if needed**. Keep the model package intact.
3. Add this function to a Swift file. In a SwiftUI view, try `.task { do { _ = try await inspectSample() } catch { print(error) } }`.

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

Look for `person` and `skateboard` in the Xcode console. Replace the sample with an upright CGImage. Keep the detector on one background queue for repeated use.
