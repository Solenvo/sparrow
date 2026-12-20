import CoreML
import ImageIO
import XCTest
@testable import SparrowCamera

final class CameraTests: XCTestCase {
    private let square = Letterbox(source: CGSize(width: 1920, height: 1080), size: CGSize(width: 512, height: 512))

    func testPaddingAndRoundTrip() throws {
        XCTAssertEqual(square.top, 112)
        XCTAssertNil(square.restore(0, 0, 380, 110))
        let player = try XCTUnwrap(square.restore(256, 184, 384, 440))
        XCTAssertEqual(player, CGRect(x: 960, y: 270, width: 480, height: 810))
        let odd = Letterbox(source: CGSize(width: 415, height: 201), size: CGSize(width: 416, height: 416))
        XCTAssertEqual(odd.top, 107)
        XCTAssertEqual(odd.bottom, 108)
        let frame = try XCTUnwrap(odd.restore(0, 107, 416, 308))
        XCTAssertEqual(frame.width, 415, accuracy: 1e-5)
        XCTAssertEqual(frame.height, 201, accuracy: 1e-5)
        let vertical = Letterbox(source: CGSize(width: 720, height: 1280), size: CGSize(width: 512, height: 288))
        XCTAssertEqual(vertical.left, 175)
        XCTAssertNil(vertical.restore(190, 210, 180, 215))
        XCTAssertNil(vertical.restore(0, .nan, 350, 280))
    }

    func testRefinedFiltersOtherClassesAndSuppressesDuplicates() throws {
        let rows = try MLMultiArray(shape: [1, 5, 6], dataType: .float32)
        let values: [Float] = [
            0, 120, 40, 390, 0.99, 2,
            1, 121, 41, 391, 0.9, 0,
            2, 122, 42, 392, 0.9, 0,
            80, 120, 110, 340, 0.5, 0,
            100, 120, 130, 340, 0.49, 0
        ]
        for (index, value) in values.enumerated() { rows[index] = NSNumber(value: value) }
        let boxes = try Decoder.decode(boxes: rows, scores: nil, refined: true, geometry: square, confidence: 0.5)
        XCTAssertEqual(boxes.map(\.score), [0.9, 0.5])
        XCTAssertEqual(boxes.first?.rect.minX, 3.75)
    }

    func testStridedDenseDataAndMalformedScores() throws {
        let raw = UnsafeMutablePointer<Float>.allocate(capacity: 18)
        raw.initialize(repeating: 0, count: 18)
        let rows = try MLMultiArray(dataPointer: raw, shape: [1, 2, 4], dataType: .float32,
                                    strides: [18, 9, 2], deallocator: { $0.deallocate() })
        raw[9] = 128
        raw[11] = 120
        raw[13] = 152
        raw[15] = 150
        let scores = try MLMultiArray(shape: [1, 2, 1], dataType: .float32)
        scores[0] = NSNumber(value: Float.nan)
        scores[1] = 0.8
        let boxes = try Decoder.decode(boxes: rows, scores: scores, refined: false, geometry: square, confidence: 0.4)
        XCTAssertEqual(boxes.count, 1)
        XCTAssertEqual(boxes.first?.rect.minX, 480)
        XCTAssertThrowsError(try Decoder.decode(boxes: rows, scores: nil, refined: false, geometry: square, confidence: 0.4))
    }

    func testNearestRank() {
        XCTAssertNil(Latency([]))
        let sample = Latency((1...100).reversed().map(Double.init))
        XCTAssertEqual(sample?.p50, 50)
        XCTAssertEqual(sample?.p95, 95)
        XCTAssertEqual(Latency([17])?.p95, 17)
    }
}

extension CameraTests {
    func testCustomLabelsAndCroppedMask() throws {
        func array(_ shape: [NSNumber], _ values: [Float]) throws -> MLMultiArray {
            let a = try MLMultiArray(shape: shape, dataType: .float32)
            for (i, v) in values.enumerated() { a[i] = NSNumber(value: v) }
            return a
        }
        let out = try MLDictionaryFeatureProvider(dictionary: [
            "boxes": array([1, 2, 4], [0, 0, 4, 2, 0, 0, 4, 2]),
            "scores": array([1, 2, 2], [0.2, 0.9, 0.8, 0.1]),
            "coefficients": array([1, 2, 1], [1, -1]),
            "prototypes": array([1, 1, 1, 2], [-2, 2])
        ])
        let size = CGSize(width: 4, height: 2)
        let objects = try ObjectDecoder.decode(out, labels: ["red", "blue"],
                                               geometry: Letterbox(source: size, size: size),
                                               refined: false, confidence: 0.5, masks: true)
        XCTAssertEqual(objects.map(\.label), ["blue", "red"])
        XCTAssertEqual(objects.first?.mask?.pixels, [0, 0, 255, 255, 0, 0, 255, 255])
        XCTAssertEqual(objects.last?.mask?.pixels, [255, 255, 0, 0, 255, 255, 0, 0])
    }
}

#if os(macOS)
extension CameraTests {
    func testRealPhotoPackage() throws {
        guard let root = ProcessInfo.processInfo.environment["SPARROW_PHOTO_TEST_ROOT"] else {
            throw XCTSkip("Set SPARROW_PHOTO_TEST_ROOT to the checkout after exporting Objects640.")
        }
        let base = URL(fileURLWithPath: root)
        let package = base.appendingPathComponent("apple/PhotoModels/Objects640.mlpackage")
        let compiled = try MLModel.compileModel(at: package)
        defer { try? FileManager.default.removeItem(at: compiled) }
        let detector = try ObjectDetector(compiledModelAt: compiled)
        XCTAssertEqual(detector.labels.count, 80)
        XCTAssertTrue(detector.hasMasks)
        let url = base.appendingPathComponent("docs/media/scene_skate_raw.jpg")
        let source = try XCTUnwrap(CGImageSourceCreateWithURL(url as CFURL, nil))
        let photo = try XCTUnwrap(CGImageSourceCreateImageAtIndex(source, 0, nil))
        let result = try detector.detect(photo, masks: true)
        XCTAssertEqual(result.frameSize, CGSize(width: photo.width, height: photo.height))
        for name in ["person", "skateboard"] {
            let item = try XCTUnwrap(result.objects.first { $0.label == name }, name)
            let mask = try XCTUnwrap(item.mask)
            XCTAssertTrue(mask.pixels.contains(255))
            XCTAssertTrue(mask.pixels.contains(0))
            XCTAssertEqual(mask.pixels.count, mask.width * mask.height)
            XCTAssertGreaterThanOrEqual(min(mask.x, mask.y), 0)
            XCTAssertLessThanOrEqual(mask.x + mask.width, photo.width)
            XCTAssertLessThanOrEqual(mask.y + mask.height, photo.height)
        }
        let boxes = try detector.detect(photo)
        XCTAssertFalse(boxes.objects.isEmpty)
        XCTAssertTrue(boxes.objects.allSatisfy { $0.mask == nil })
    }
}
#endif
