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

/// Retain one session per camera. A busy session rejects new frames instead of queuing them.
final class FrameSession {
    let inputSize: CGSize
    let labels: [String]
    let hasMasks: Bool
    private let model: MLModel
    let refined: Bool
    private let lock = NSLock()
    private let context = CIContext(options: [.cacheIntermediates: false, .workingColorSpace: NSNull()])
    private let colorSpace = CGColorSpaceCreateDeviceRGB()
    private let buffer: CVPixelBuffer
    private let padding: CIImage
    private let features: MLDictionaryFeatureProvider

    init(url: URL, units: MLComputeUnits) throws {
        let config = MLModelConfiguration()
        config.computeUnits = units
        let loaded = try MLModel(contentsOf: url, configuration: config)
        let description = loaded.modelDescription
        guard let image = description.inputDescriptionsByName["images"]?.imageConstraint,
              image.pixelFormatType == kCVPixelFormatType_32BGRA,
              let info = description.metadata[.creatorDefinedKey] as? [String: String],
              let json = info["sparrow"]?.data(using: .utf8),
              let metadata = try JSONSerialization.jsonObject(with: json) as? [String: Any],
              let names = metadata["class_names"] as? [String],
              !names.isEmpty, Set(names).count == names.count,
              let task = metadata["task"] as? String, ["detect", "segment"].contains(task)
        else { throw CameraError.incompatibleModel }
        let outputs = Set(description.outputDescriptionsByName.keys)
        let isRefined = outputs.contains("detections")
        var required: Set<String> = isRefined ? ["detections"] : ["boxes", "scores"]
        if task == "segment" { required.formUnion(["coefficients", "prototypes"]) }
        guard outputs == required else { throw CameraError.incompatibleModel }
        labels = names
        hasMasks = task == "segment"
        model = loaded
        refined = isRefined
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

    func run<T>(_ input: @autoclosure () -> CIImage, decode: (MLFeatureProvider, Letterbox) throws -> T)
        throws -> (T, FrameTiming, CGSize) {
        guard lock.try() else { throw CameraError.busy }
        defer { lock.unlock() }
        return try autoreleasepool {
            let start = DispatchTime.now().uptimeNanoseconds
            let image = input()
            let source = image.extent.size
            let geometry = Letterbox(source: source, size: inputSize)
            let scaled = image
                .transformed(by: CGAffineTransform(scaleX: geometry.scaleX, y: geometry.scaleY),
                             highQualityDownsample: true)
                // Core Image has a bottom-left origin. Box coordinates use top-left.
                .transformed(by: CGAffineTransform(translationX: geometry.left, y: geometry.bottom))
            context.render(scaled.composited(over: padding), to: buffer,
                           bounds: padding.extent, colorSpace: colorSpace)
            let ready = DispatchTime.now().uptimeNanoseconds
            let outputs = try model.prediction(from: features)
            let predicted = DispatchTime.now().uptimeNanoseconds
            let value = try decode(outputs, geometry)
            let done = DispatchTime.now().uptimeNanoseconds
            let timing = FrameTiming(prepareMS: Double(ready - start) / 1e6,
                                     predictionMS: Double(predicted - ready) / 1e6,
                                     decodeMS: Double(done - predicted) / 1e6)
            return (value, timing, source)
        }
    }
}

/// Create once per stream. Input must be an upright YUV or BGRA buffer.
public final class PersonDetector {
    private let session: FrameSession
    public var inputSize: CGSize { session.inputSize }

    public init(compiledModelAt url: URL, units: MLComputeUnits = .all) throws {
        session = try FrameSession(url: url, units: units)
        guard session.labels.first == "person", !session.hasMasks,
              session.refined || session.labels.count == 1 else { throw CameraError.incompatibleModel }
    }

    public func detect(_ frame: CVPixelBuffer, confidence: Float = 0.45) throws -> FrameResult {
        let (people, timing, size) = try session.run(CIImage(cvPixelBuffer: frame)) { out, geometry in
            try Decoder.decode(
                boxes: out.featureValue(for: session.refined ? "detections" : "boxes")?.multiArrayValue,
                scores: out.featureValue(for: "scores")?.multiArrayValue,
                refined: session.refined, geometry: geometry, confidence: confidence
            )
        }
        return FrameResult(people: people, timing: timing, frameSize: size)
    }
}
