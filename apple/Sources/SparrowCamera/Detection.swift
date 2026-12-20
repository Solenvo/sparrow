import CoreGraphics
import CoreML
import Foundation

/// Coordinates are pixels of the original, upright frame. The origin is at the top left.
public struct PersonBox {
    public let rect: CGRect
    public let score: Float
}

public enum CameraError: LocalizedError {
    case incompatibleModel, invalidBuffer, unexpectedOutput, busy

    public var errorDescription: String? {
        switch self {
        case .incompatibleModel: return "Choose a compatible Sparrow model with image input and embedded labels."
        case .invalidBuffer: return "Could not prepare the video frame."
        case .unexpectedOutput: return "The model returned an unsupported detection layout."
        case .busy: return "The detector is still processing the previous frame."
        }
    }
}

struct Letterbox {
    let source: CGSize
    let size: CGSize
    let left: CGFloat
    let top: CGFloat
    let bottom: CGFloat
    let scaleX: CGFloat
    let scaleY: CGFloat

    init(source: CGSize, size: CGSize) {
        self.source = source
        self.size = size
        let ratio = min(size.width / source.width, size.height / source.height)
        let w = max(1, (source.width * ratio).rounded(.toNearestOrEven))
        let h = max(1, (source.height * ratio).rounded(.toNearestOrEven))
        left = floor((size.width - w) / 2)
        top = floor((size.height - h) / 2)
        bottom = size.height - h - top
        scaleX = w / source.width
        scaleY = h / source.height
    }

    func restore(_ x1: Float, _ y1: Float, _ x2: Float, _ y2: Float) -> CGRect? {
        guard x1.isFinite, y1.isFinite, x2.isFinite, y2.isFinite else { return nil }
        let x = max(0, (CGFloat(x1) - left) / scaleX)
        let y = max(0, (CGFloat(y1) - top) / scaleY)
        let right = min(source.width, (CGFloat(x2) - left) / scaleX)
        let last = min(source.height, (CGFloat(y2) - top) / scaleY)
        guard right > x, last > y else { return nil }
        return CGRect(x: x, y: y, width: right - x, height: last - y)
    }
}

private struct Candidate {
    let index: Int
    let score: Float
}

// Read the actual strides. Core ML may pad a row even with a fixed input shape.
struct Rows {
    private let owner: MLMultiArray
    private let pointer: UnsafeMutablePointer<Float>
    private let rowStride: Int
    private let columnStride: Int
    let count: Int

    init(_ array: MLMultiArray?, columns: Int) throws {
        guard let array, array.dataType == .float32, array.shape.count == 3,
              array.shape[0].intValue == 1, array.shape[2].intValue == columns else {
            throw CameraError.unexpectedOutput
        }
        owner = array
        pointer = array.dataPointer.assumingMemoryBound(to: Float.self)
        count = array.shape[1].intValue
        rowStride = array.strides[1].intValue
        columnStride = array.strides[2].intValue
    }

    subscript(_ row: Int, _ column: Int) -> Float {
        pointer[row * rowStride + column * columnStride]
    }
}

enum Decoder {
    static func decode(boxes: MLMultiArray?, scores: MLMultiArray?, refined: Bool,
                       geometry: Letterbox, confidence: Float) throws -> [PersonBox] {
        let coords = try Rows(boxes, columns: refined ? 6 : 4)
        let values = refined ? coords : try Rows(scores, columns: 1)
        guard coords.count == values.count else { throw CameraError.unexpectedOutput }
        var candidates: [Candidate] = []
        candidates.reserveCapacity(128)
        for i in 0..<values.count {
            let score = values[i, refined ? 4 : 0]
            guard score.isFinite, score >= confidence, score <= 1,
                  !refined || coords[i, 5] == 0 else { continue }
            candidates.append(Candidate(index: i, score: score))
        }
        candidates.sort { $0.score == $1.score ? $0.index < $1.index : $0.score > $1.score }
        var kept: [PersonBox] = []
        for candidate in candidates.prefix(640) {
            let i = candidate.index
            guard let box = geometry.restore(coords[i, 0], coords[i, 1], coords[i, 2], coords[i, 3]) else { continue }
            if kept.contains(where: { overlaps($0.rect, box) }) { continue }
            kept.append(PersonBox(rect: box, score: candidate.score))
            if kept.count == 100 { break }
        }
        return kept
    }

    static func overlaps(_ a: CGRect, _ b: CGRect) -> Bool {
        let w = min(a.maxX, b.maxX) - max(a.minX, b.minX)
        if w <= 0 { return false }
        let h = min(a.maxY, b.maxY) - max(a.minY, b.minY)
        if h <= 0 { return false }
        let intersection = w * h
        return intersection > 0.65 * (a.width * a.height + b.width * b.height - intersection)
    }
}
