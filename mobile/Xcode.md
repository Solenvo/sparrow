# Sparrow for iPhone

Open `apple/SparrowField.xcodeproj` in Xcode. Select a scheme beside the Run button.

**SparrowPhoto** runs on an iPhone simulator with iOS 16 or later. Press Run and select **Skateboard** in the list. The yellow overlay follows the board. The app uses one bundled image and the 80-class `PhotoModels/Objects640.mlpackage`. See `apple/Photo/SparrowPhoto.swift` for the whole example.

**SparrowField** measures people detection on sample frames or a live camera. For a physical iPhone, choose a development team under Signing & Capabilities and enter a unique bundle identifier. Try Sample → Refined → Wide → Auto, then Run 100 frames. Camera access is optional. Only timings and counts appear in the report.

To add Sparrow to an existing app, add the `apple/` directory as a local Swift package and link **SparrowCamera**. Add one model package to your target. Use `PhotoModels/Objects640.mlpackage` for photos or `Models/RefinedWide512.mlpackage` for people in landscape video. [Swift guide](https://sparrow.solenvo.com/docs/mobile/ios/)
