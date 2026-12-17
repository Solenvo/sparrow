import AVFoundation
import CoreImage
import CoreML
import Foundation
import UIKit

struct Settings: Codable, Equatable {
    var camera = false
    var refined = true
    var shape = "512"
    var units = "Auto"
    var confidence: Float = 0.45
    var model: String { (refined ? "Refined" : "Person") + shape }
    var compute: MLComputeUnits {
        switch units {
        case "CPU + NE": return .cpuAndNeuralEngine
        case "CPU + GPU": return .cpuAndGPU
        case "CPU": return .cpuOnly
        default: return .all
        }
    }
}

private func thermalLabel() -> String {
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: return "Nominal"
    case .fair: return "Fair"
    case .serious: return "Serious"
    case .critical: return "Critical"
    @unknown default: return "Unknown"
    }
}

struct Readout {
    var people: [PersonBox] = []
    var dimensions = CGSize.zero
    var summary = TimingSummary([])
    var thermal = thermalLabel()
    var dropped = 0
    var frames = 0
    var elapsed = 0.0
}

struct Report: Encodable {
    struct Window: Encodable {
        let endSeconds: Double
        let thermal: String
        let droppedBuffers: Int
        let latency: TimingSummary
    }
    let settings: Settings
    let model: String
    let hardware: String
    let system: String
    let lowPowerMode: Bool
    let warmupFrames: Int
    let sourceWidth: Int
    let sourceHeight: Int
    let elapsedSeconds: Double
    let lastFramePeople: Int
    let droppedBuffers: Int
    let timing: TimingSummary
    let windows: [Window]
    var preferredOperations: Placement?

    func save() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("Sparrow-\(model)-\(UUID().uuidString.prefix(8)).json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        try encoder.encode(self).write(to: url, options: .atomic)
        return url
    }
}

enum RunEvent {
    case running
    case frame(Readout)
    case summarizing
    case finished(URL?, Placement?)
    case failed(String)
}

private enum RunError: String, LocalizedError {
    case noModel = "The selected model is missing from the app bundle."
    case noPhoto = "Could not load the sample photograph."
    case permission = "Allow camera access in Settings or choose Sample."
    case camera = "The rear camera is unavailable. Try Sample instead."
    case interrupted = "Capture stopped. Start a new run when the camera is available."
    case heat = "Critical thermal state. Let the phone cool before restarting."
    var errorDescription: String? { rawValue }
}

/// One instance per run. All measurement state and model access belong to the
/// same serial queue. Session startup and shutdown never block a frame callback.
final class AnalysisRun: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let session = AVCaptureSession()
    private let settings: Settings
    private let send: (RunEvent) -> Void
    private let frames = DispatchQueue(label: "com.solenvo.sparrow.frames", qos: .userInitiated)
    private let control = DispatchQueue(label: "com.solenvo.sparrow.capture", qos: .userInitiated)
    private var detector: PersonDetector?
    private var ended = false
    private var lastUI = 0.0
    private var lastSummary = 0.0
    private var startTime = 0.0
    private let warmup = 10
    private var warm = 0
    private var samples: [FrameTiming] = []
    private var windows: [Report.Window] = []
    private var windowStart = 0
    private var windowDrops = 0
    private var readout = Readout()

    init(settings: Settings, send: @escaping (RunEvent) -> Void) {
        self.settings = settings
        self.send = send
    }

    func start() {
        if settings.camera {
            AVCaptureDevice.requestAccess(for: .video) { [weak self] allowed in
                guard let self else { return }
                self.frames.async {
                    if allowed { self.prepare() }
                    else { self.finish(RunError.permission) }
                }
            }
        } else {
            frames.async { self.prepare() }
        }
    }

    func stop() { frames.async { self.finish(nil) } }

    private func prepare() {
        guard !ended else { return }
        do {
            guard let url = Bundle.main.url(forResource: settings.model, withExtension: "mlmodelc")
            else { throw RunError.noModel }
            detector = try PersonDetector(compiledModelAt: url, units: settings.compute)
            if settings.camera {
                control.async { self.openCamera() }
            } else {
                let frame = try sample()
                send(.running)
                repeatSample(frame)
            }
        } catch { finish(error) }
    }

    private func sample() throws -> CVPixelBuffer {
        guard let url = Bundle.main.url(forResource: "scene_skate_raw", withExtension: "jpg"),
              let image = CIImage(contentsOf: url) else { throw RunError.noPhoto }
        var pixelBuffer: CVPixelBuffer?
        let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as [String: Any]] as CFDictionary
        let code = CVPixelBufferCreate(kCFAllocatorDefault, Int(image.extent.width), Int(image.extent.height),
                                       kCVPixelFormatType_32BGRA, attrs, &pixelBuffer)
        guard code == kCVReturnSuccess, let pixelBuffer else { throw RunError.noPhoto }
        CIContext().render(image, to: pixelBuffer)
        return pixelBuffer
    }

    private func repeatSample(_ buffer: CVPixelBuffer) {
        guard !ended else { return }
        analyze(buffer)
        // Requeue each frame so Stop can interrupt even on slow devices.
        if samples.count >= 100 { finish(nil) }
        else if !ended { frames.async { self.repeatSample(buffer) } }
    }

    private func openCamera() {
        do {
            guard let rear = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
            else { throw RunError.camera }
            let input = try AVCaptureDeviceInput(device: rear)
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String:
                                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
            output.setSampleBufferDelegate(self, queue: frames)
            guard session.canSetSessionPreset(.hd1280x720), session.canAddInput(input) else { throw RunError.camera }
            session.sessionPreset = .hd1280x720
            session.addInput(input)
            guard session.canAddOutput(output) else { throw RunError.camera }
            session.addOutput(output)
            if let connection = output.connection(with: .video), connection.isVideoOrientationSupported {
                connection.videoOrientation = .landscapeRight
            }
            for event in [AVCaptureSession.runtimeErrorNotification, AVCaptureSession.wasInterruptedNotification] {
                NotificationCenter.default.addObserver(self, selector: #selector(interrupted(_:)), name: event, object: session)
            }
            session.startRunning()
            guard session.isRunning else { throw RunError.camera }
            frames.async { if !self.ended { self.send(.running) } }
        } catch { frames.async { self.finish(error) } }
    }

    @objc private func interrupted(_ note: Notification) { frames.async { self.finish(RunError.interrupted) } }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let frame = CMSampleBufferGetImageBuffer(sample) else { return }
        analyze(frame)
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sample: CMSampleBuffer, from connection: AVCaptureConnection) {
        if !ended && !samples.isEmpty { readout.dropped += 1 }
    }

    private func analyze(_ frame: CVPixelBuffer) {
        guard !ended, let detector else { return }
        do {
            if ProcessInfo.processInfo.thermalState == .critical { throw RunError.heat }
            let result = try detector.detect(frame, confidence: settings.confidence)
            let now = ProcessInfo.processInfo.systemUptime
            readout.people = result.people
            readout.dimensions = result.frameSize
            if warm < warmup {
                warm += 1
                startTime = now
                return
            }
            samples.append(result.timing)
            readout.elapsed = now - startTime
            readout.frames = samples.count
            if now - lastSummary >= 0.5 {
                readout.thermal = thermalLabel()
                readout.summary = TimingSummary(Array(samples.suffix(120)))
                lastSummary = now
            }
            if readout.elapsed >= (Double(windows.count) + 1) * 10 { markWindow() }
            if now - lastUI >= 1.0 / 15 {
                lastUI = now
                send(.frame(readout))
            }
        } catch { finish(error) }
    }

    private func markWindow() {
        guard windowStart < samples.count else { return }
        windows.append(Report.Window(endSeconds: readout.elapsed, thermal: thermalLabel(),
                                     droppedBuffers: readout.dropped - windowDrops,
                                     latency: TimingSummary(Array(samples[windowStart...]))))
        windowStart = samples.count
        windowDrops = readout.dropped
    }

    private func finish(_ error: Error?) {
        guard !ended else { return }
        ended = true
        detector = nil
        control.async {
            NotificationCenter.default.removeObserver(self)
            if self.session.isRunning { self.session.stopRunning() }
        }
        guard !samples.isEmpty else {
            send(.finished(nil, nil))
            if let error { send(.failed(error.localizedDescription)) }
            return
        }
        markWindow()
        readout.summary = TimingSummary(samples)
        readout.thermal = thermalLabel()
        send(.frame(readout))
        send(.summarizing)
        var info = utsname()
        uname(&info)
        let hardware = withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let report = Report(settings: settings, model: settings.model, hardware: hardware,
                            system: ProcessInfo.processInfo.operatingSystemVersionString,
                            lowPowerMode: ProcessInfo.processInfo.isLowPowerModeEnabled,
                            warmupFrames: warmup, sourceWidth: Int(readout.dimensions.width),
                            sourceHeight: Int(readout.dimensions.height), elapsedSeconds: readout.elapsed,
                            lastFramePeople: readout.people.count, droppedBuffers: readout.dropped,
                            timing: readout.summary, windows: windows)

        // Inspect placement only after releasing the detector. An unavailable
        // or slow plan must never prevent access to the timing report.
        let reason = error?.localizedDescription
        Task { [weak self] in
            let placement = await Placement.read(for: report.settings)
            self?.frames.async { [weak self] in self?.publish(report, placement, reason) }
        }
        frames.asyncAfter(deadline: .now() + 5) { [weak self] in self?.publish(report, nil, reason) }
    }

    private var published = false

    private func publish(_ report: Report, _ placement: Placement?, _ reason: String?) {
        guard !published else { return }
        published = true
        var output = report
        output.preferredOperations = placement
        do {
            send(.finished(try output.save(), placement))
            if let reason { send(.failed(reason)) }
        } catch { send(.failed(error.localizedDescription)) }
    }
}
