import CoreImage
import CoreML
import CoreVideo
import Foundation

/// A cropped binary mask in original image pixels. Values are 0 or 255 in row-major order.
public struct ObjectMask {
    public let x, y, width, height: Int
    public let pixels: [UInt8]
}

public struct DetectedObject {
    public let rect: CGRect
    public let score: Float
    public let classID: Int
    public let label: String
    public let mask: ObjectMask?
}

public struct ObjectFrame {
    public let objects: [DetectedObject]
    public let timing: FrameTiming
    public let frameSize: CGSize
}

/// Supports dense and refined image-input exports with embedded class names.
public final class ObjectDetector {
    private let session: FrameSession
    public var inputSize: CGSize { session.inputSize }
    public var labels: [String] { session.labels }
    public var hasMasks: Bool { session.hasMasks }

    public init(compiledModelAt url: URL, units: MLComputeUnits = .all) throws {
        session = try FrameSession(url: url, units: units)
    }

    /// Pass an upright buffer. Request masks only for frames where you need pixel output.
    public func detect(_ frame: CVPixelBuffer, confidence: Float = 0.45, masks: Bool = false) throws -> ObjectFrame {
        try detectImage(CIImage(cvPixelBuffer: frame), confidence: confidence, masks: masks)
    }

    /// Pass an upright photo. Coordinates refer to the original CGImage in pixels.
    public func detect(_ photo: CGImage, confidence: Float = 0.45, masks: Bool = false) throws -> ObjectFrame {
        try detectImage(CIImage(cgImage: photo), confidence: confidence, masks: masks)
    }

    private func detectImage(_ image: CIImage, confidence: Float, masks: Bool) throws -> ObjectFrame {
        guard !masks || hasMasks else { throw CameraError.incompatibleModel }
        let (objects, timing, size) = try session.run(image) { out, geometry in
            try ObjectDecoder.decode(out, labels: labels, geometry: geometry, refined: session.refined,
                                     confidence: confidence, masks: masks)
        }
        return ObjectFrame(objects: objects, timing: timing, frameSize: size)
    }
}

enum ObjectDecoder {
    private struct Hit {
        let index, label: Int
        let score: Float
    }

    static func decode(_ out: MLFeatureProvider, labels: [String], geometry: Letterbox,
                       refined: Bool, confidence: Float, masks: Bool) throws -> [DetectedObject] {
        func array(_ name: String) -> MLMultiArray? { out.featureValue(for: name)?.multiArrayValue }
        guard (0...1).contains(confidence), !labels.isEmpty else { throw CameraError.unexpectedOutput }
        let boxes = try Rows(array(refined ? "detections" : "boxes"), columns: refined ? 6 : 4)
        let scores = refined ? boxes : try Rows(array("scores"), columns: labels.count)
        guard boxes.count == scores.count else { throw CameraError.unexpectedOutput }
        var hits = [Hit]()
        for i in 0..<boxes.count {
            var label = 0
            var best = refined ? boxes[i, 4] : -Float.infinity
            if refined {
                guard let id = Int(exactly: boxes[i, 5]), labels.indices.contains(id) else { continue }
                label = id
            } else {
                for j in labels.indices {
                    let s = scores[i, j]
                    if s.isFinite && s > best { label = j; best = s }
                }
            }
            if best >= confidence && best <= 1 { hits.append(Hit(index: i, label: label, score: best)) }
        }
        hits.sort { $0.score == $1.score ? $0.index < $1.index : $0.score > $1.score }
        let decoder = masks ? try MaskReader(array("prototypes"), array("coefficients"), boxes.count) : nil
        var kept = [DetectedObject]()
        for hit in hits.prefix(640) {
            let i = hit.index
            guard let box = geometry.restore(boxes[i, 0], boxes[i, 1], boxes[i, 2], boxes[i, 3]) else { continue }
            if kept.contains(where: { $0.classID == hit.label && Decoder.overlaps($0.rect, box) }) { continue }
            kept.append(DetectedObject(rect: box, score: hit.score, classID: hit.label, label: labels[hit.label],
                                       mask: decoder?.read(i, box, geometry)))
            if kept.count == 100 { break }
        }
        return kept
    }
}

// Read only the prototype region covering this box, plus bilinear support.
// Project logits before resizing. Never allocate a full-frame mask per detection.
private struct MaskReader {
    private let prototypes: MLMultiArray
    private let weights: Rows
    private let width, height, channels: Int

    init(_ p: MLMultiArray?, _ c: MLMultiArray?, _ count: Int) throws {
        guard let p, p.dataType == .float32, p.shape.count == 4, p.shape[0].intValue == 1,
              p.shape.allSatisfy({ $0.intValue > 0 }) else { throw CameraError.unexpectedOutput }
        prototypes = p
        channels = p.shape[1].intValue
        height = p.shape[2].intValue
        width = p.shape[3].intValue
        weights = try Rows(c, columns: channels)
        guard weights.count == count else { throw CameraError.unexpectedOutput }
    }

    func read(_ row: Int, _ box: CGRect, _ g: Letterbox) -> ObjectMask? {
        let x = Int(ceil(box.minX - 0.5)), y = Int(ceil(box.minY - 0.5))
        let w = Int(ceil(box.maxX - 0.5)) - x, h = Int(ceil(box.maxY - 0.5)) - y
        guard w > 0 && h > 0 else { return nil }
        func positions(_ first: Int, _ n: Int, _ scale: CGFloat, _ pad: CGFloat,
                       _ input: CGFloat, _ grid: Int) -> [CGFloat] {
            (first..<(first+n)).map { i in
                let v = ((CGFloat(i)+0.5)*scale+pad) * CGFloat(grid) / input - 0.5
                return min(CGFloat(grid-1), max(0, v))
            }
        }
        let xs = positions(x, w, g.scaleX, g.left, g.size.width, width)
        let ys = positions(y, h, g.scaleY, g.top, g.size.height, height)
        let x0 = Int(xs[0]), y0 = Int(ys[0])
        let columns = min(width, Int(xs[w-1])+2) - x0
        let rows = min(height, Int(ys[h-1])+2) - y0
        let strides = prototypes.strides.map { $0.intValue }
        let data = prototypes.dataPointer.assumingMemoryBound(to: Float.self)
        var logits = [Float](repeating: 0, count: columns * rows)
        for channel in 0..<channels {
            let c = weights[row, channel]
            for j in 0..<rows {
                let offset = channel * strides[1] + (j+y0) * strides[2] + x0 * strides[3]
                for i in 0..<columns { logits[j*columns+i] += c * data[offset+i*strides[3]] }
            }
        }
        var pixels = [UInt8](repeating: 0, count: w*h)
        let threshold = Float(log(0.47 / 0.53))
        for (j, v) in ys.enumerated() {
            let a = Int(v)-y0, b = min(a+1,rows-1), dy = Float(v-CGFloat(Int(v)))
            for (i, u) in xs.enumerated() {
                let l = Int(u)-x0, r = min(l+1,columns-1), dx = Float(u-CGFloat(Int(u)))
                let top = logits[a*columns+l]*(1-dx) + logits[a*columns+r]*dx
                let bottom = logits[b*columns+l]*(1-dx) + logits[b*columns+r]*dx
                if top*(1-dy)+bottom*dy > threshold { pixels[j*w+i] = 255 }
            }
        }
        return ObjectMask(x: x, y: y, width: w, height: h, pixels: pixels)
    }
}
