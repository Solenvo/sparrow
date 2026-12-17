import CoreML
import Foundation

/// Core ML's preferred devices for the main block. These are counts of
/// operations, not percentages of latency or hardware utilization.
struct Placement: Encodable {
    var cpu = 0
    var gpu = 0
    var neuralEngine = 0
    var unknown = 0

    static func read(for settings: Settings) async -> Placement? {
        guard #available(iOS 18.0, *),
              let url = Bundle.main.url(forResource: settings.model, withExtension: "mlmodelc")
        else { return nil }

        let configuration = MLModelConfiguration()
        configuration.computeUnits = settings.compute
        guard let plan = try? await MLComputePlan.load(contentsOf: url, configuration: configuration),
              case .program(let program) = plan.modelStructure, let main = program.functions["main"]
        else { return nil }

        var counts = Placement()
        for op in main.block.operations {
            guard let usage = plan.deviceUsage(for: op) else {
                counts.unknown += 1
                continue
            }
            switch usage.preferred {
            case .cpu: counts.cpu += 1
            case .gpu: counts.gpu += 1
            case .neuralEngine: counts.neuralEngine += 1
            @unknown default: counts.unknown += 1
            }
        }
        return counts
    }
}
