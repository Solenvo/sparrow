import CoreML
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
