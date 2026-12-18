# Sparrow Field

Open `apple/SparrowField.xcodeproj` on a Mac with Xcode. Select your development team, enter a unique bundle identifier and run the app on an iPhone with iOS 16 or later. The sample photo and all eight FP16 models are included.

Start with the photo. For a live test choose **Camera**, select a model, start the camera and allow access. Stop ends the measurement. The report contains timings and counts. Camera frames remain in memory.

For a 16:9 stream try Refined Wide first. For a square crop start with Refined 512. The Person variants prioritize a smaller, dense detection graph. Compare the number of people detected at the distances that matter to your app. See [measurements and limitations](https://sparrow.solenvo.com/docs/iphone/).

If you already have an app, add the `apple/` directory as a local Swift package and link **SparrowCamera**. Add just the `.mlpackage` you want from `apple/Models/` to your app target. See the [AVFoundation example](https://github.com/Solenvo/sparrow/tree/main/apple#add-to-a-streaming-app).
