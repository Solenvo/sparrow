import CoreImage
import CoreML
import CoreVideo
import Foundation

public struct FrameTiming: Codable {
    public let prepareMS: Double
    public let predictionMS: Double
    public let decodeMS: Double
    public var totalMS: Double { prepareMS + predictionMS + decodeMS }

    public init(prepareMS: Double, predictionMS: Double, decodeMS: Double) {
        self.prepareMS = prepareMS
        self.predictionMS = predictionMS
        self.decodeMS = decodeMS
    }
}

public struct FrameResult {
    public let people: [PersonBox]
    public let timing: FrameTiming
    public let frameSize: CGSize
}

/// Create once per stream, then call detect synchronously on a serial analysis queue.
/// Concurrent submissions return CameraError.busy instead of accumulating stale frames.
public final class PersonDetector {
    public let inputSize: CGSize
    private let model: MLModel
    private let refined: Bool
    private let lock = NSLock()
    private let context = CIContext(options: [.cacheIntermediates: false, .workingColorSpace: NSNull()])
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private let buffer: CVPixelBuffer
    private let padding: CIImage
    private let features: MLDictionaryFeatureProvider

    public init(compiledModelAt url: URL, units: MLComputeUnits = .all) throws {
        let config = MLModelConfiguration()
        config.computeUnits = units
        let loaded = try MLModel(contentsOf: url, configuration: config)
        let description = loaded.modelDescription
        guard let image = description.inputDescriptionsByName["images"]?.imageConstraint,
              image.pixelFormatType == kCVPixelFormatType_32BGRA,
              let info = description.metadata[.creatorDefinedKey] as? [String: String],
              let json = info["sparrow"]?.data(using: .utf8),
              let metadata = try JSONSerialization.jsonObject(with: json) as? [String: Any],
              (metadata["class_names"] as? [String])?.first == "person",
              metadata["task"] as? String == "detect" else { throw CameraError.incompatibleModel }
        let outputs = Set(description.outputDescriptionsByName.keys)
        guard outputs == ["detections"] || (outputs == ["boxes", "scores"] && metadata["num_classes"] as? Int == 1)
        else { throw CameraError.incompatibleModel }
        model = loaded
        refined = outputs.contains("detections")
        inputSize = CGSize(width: image.pixelsWide, height: image.pixelsHigh)
        var storage: CVPixelBuffer?
        let options: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any],
                                         kCVPixelBufferMetalCompatibilityKey: true]
        let code = CVPixelBufferCreate(kCFAllocatorDefault, image.pixelsWide, image.pixelsHigh,
                                       kCVPixelFormatType_32BGRA, options as CFDictionary, &storage)
        guard code == kCVReturnSuccess, let storage else { throw CameraError.invalidBuffer }
        buffer = storage
        features = try MLDictionaryFeatureProvider(dictionary: ["images": MLFeatureValue(pixelBuffer: storage)])
        let gray = CGFloat(114) / 255
        padding = CIImage(color: CIColor(red: gray, green: gray, blue: gray))
            .cropped(to: CGRect(origin: .zero, size: inputSize))
    }

    /// Pass an upright camera buffer in YUV or BGRA. Results use its original dimensions.
    public func detect(_ frame: CVPixelBuffer, confidence: Float = 0.45) throws -> FrameResult {
        guard lock.try() else { throw CameraError.busy }
        defer { lock.unlock() }
        return try autoreleasepool {
            let start = DispatchTime.now().uptimeNanoseconds
            let source = CGSize(width: CVPixelBufferGetWidth(frame), height: CVPixelBufferGetHeight(frame))
            let geometry = Letterbox(source: source, size: inputSize)
            let scaled = CIImage(cvPixelBuffer: frame)
                .transformed(by: CGAffineTransform(scaleX: geometry.scaleX, y: geometry.scaleY),
                             highQualityDownsample: true)
                // Core Image has a bottom-left origin. Box coordinates use top-left.
                .transformed(by: CGAffineTransform(translationX: geometry.left, y: geometry.bottom))
            context.render(scaled.composited(over: padding), to: buffer,
                           bounds: padding.extent, colorSpace: colorSpace)
            let ready = DispatchTime.now().uptimeNanoseconds
            let outputs = try model.prediction(from: features)
            let predicted = DispatchTime.now().uptimeNanoseconds
            let people = try Decoder.decode(
                boxes: outputs.featureValue(for: refined ? "detections" : "boxes")?.multiArrayValue,
                scores: refined ? nil : outputs.featureValue(for: "scores")?.multiArrayValue,
                refined: refined, geometry: geometry, confidence: confidence
            )
            let done = DispatchTime.now().uptimeNanoseconds
            let timing = FrameTiming(prepareMS: Double(ready - start) / 1e6,
                                     predictionMS: Double(predicted - ready) / 1e6,
                                     decodeMS: Double(done - predicted) / 1e6)
            return FrameResult(people: people, timing: timing, frameSize: source)
        }
    }
}
