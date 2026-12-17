import CoreImage
import CoreML
import CoreVideo
import Foundation
import SparrowCamera

// Decode outside the measured interval. The Swift path starts with an existing
// pixel buffer, like an AVCaptureVideoDataOutput delegate in the iPhone app.
func frame(_ url: URL) throws -> CVPixelBuffer {
    guard let image = CIImage(contentsOf: url) else { throw CameraError.invalidBuffer }
    var pixelBuffer: CVPixelBuffer?
    let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]] as CFDictionary
    let code = CVPixelBufferCreate(kCFAllocatorDefault, Int(image.extent.width), Int(image.extent.height),
                                   kCVPixelFormatType_32BGRA, attrs, &pixelBuffer)
    guard code == kCVReturnSuccess, let pixelBuffer else { throw CameraError.invalidBuffer }
    CIContext().render(image, to: pixelBuffer)
    return pixelBuffer
}

struct Report: Encodable {
    let sourceWidth: Int
    let sourceHeight: Int
    let warmup: Int
    let confidence: Float
    let runtime: String
    var measurements: [String: TimingSummary]
}

func run() throws {
    let args = CommandLine.arguments
    guard args.count == 5 else {
        print("Usage: sparrow-bench Models scene_skate_raw.jpg scene_sparrow_raw.jpg timings.json")
        exit(2)
    }
    let models = URL(fileURLWithPath: args[1])
    let skate = try frame(URL(fileURLWithPath: args[2]))
    let bird = try frame(URL(fileURLWithPath: args[3]))
    let packages = try FileManager.default.contentsOfDirectory(at: models, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "mlpackage" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard !packages.isEmpty else { throw CameraError.incompatibleModel }
    var report = Report(sourceWidth: CVPixelBufferGetWidth(skate), sourceHeight: CVPixelBufferGetHeight(skate),
                        warmup: 10, confidence: 0.45, runtime: ProcessInfo.processInfo.operatingSystemVersionString,
                        measurements: [:])
    print("Model | Frames | p50 ms | p95 ms | Core ML p50 ms")
    for package in packages {
        try autoreleasepool {
            let name = package.deletingPathExtension().lastPathComponent
            let url = try MLModel.compileModel(at: package)
            defer { try? FileManager.default.removeItem(at: url) }
            let detector = try PersonDetector(compiledModelAt: url)
            let first = try detector.detect(skate)
            let second = try detector.detect(bird)
            guard let player = first.people.first, player.score > 0.60,
                  (second.people.first?.score ?? 0) < player.score else {
                throw CameraError.unexpectedOutput
            }
            for _ in 0..<report.warmup { _ = try detector.detect(skate) }
            var samples: [FrameTiming] = []
            for _ in 0..<100 {
                let frame = try detector.detect(skate, confidence: report.confidence)
                guard let person = frame.people.first, person.rect.intersects(player.rect) else {
                    throw CameraError.unexpectedOutput
                }
                samples.append(frame.timing)
            }
            let summary = TimingSummary(samples)
            report.measurements[name] = summary
            if let total = summary.totalMS, let prediction = summary.predictionMS {
                print("\(name) | \(summary.frames) | \(total.p50) | \(total.p95) | \(prediction.p50)")
            }
        }
    }
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    try encoder.encode(report).write(to: URL(fileURLWithPath: args[4]), options: .atomic)
}

do {
    try run()
} catch {
    print("Camera benchmark failed. \(error)")
    exit(1)
}
