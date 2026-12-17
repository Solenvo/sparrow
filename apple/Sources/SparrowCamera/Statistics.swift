import Foundation

/// Nearest-rank percentiles. A run with no measured frames has no latency.
public struct Latency: Codable {
    public let p50: Double
    public let p95: Double

    init?(_ values: [Double]) {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        p50 = sorted[(sorted.count - 1) / 2]
        p95 = sorted[(sorted.count * 95 - 1) / 100]
    }
}

public struct TimingSummary: Codable {
    public let frames: Int
    public let prepareMS: Latency?
    public let predictionMS: Latency?
    public let decodeMS: Latency?
    public let totalMS: Latency?

    public init(_ samples: [FrameTiming]) {
        frames = samples.count
        prepareMS = Latency(samples.map(\.prepareMS))
        predictionMS = Latency(samples.map(\.predictionMS))
        decodeMS = Latency(samples.map(\.decodeMS))
        totalMS = Latency(samples.map(\.totalMS))
    }
}
