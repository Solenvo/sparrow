import AVFoundation
import SwiftUI

@main
struct SparrowField: App {
    var body: some Scene {
        WindowGroup {
            FieldView().preferredColorScheme(.dark)
        }
    }
}

@MainActor
private final class Controller: ObservableObject {
    @Published var settings = Settings()
    @Published var readout = Readout()
    @Published var active: AnalysisRun?
    @Published var phase = "Ready"
    @Published var result: URL?
    @Published var placement: Placement?
    @Published var failure: String?
    private var generation = UUID()

    func start() {
        guard active == nil else { return }
        result = nil
        placement = nil
        failure = nil
        readout = Readout()
        phase = "Loading"
        let id = UUID()
        generation = id
        let run = AnalysisRun(settings: settings) { [weak self] event in
            DispatchQueue.main.async {
                guard let self, id == self.generation else { return }
                switch event {
                case .running: self.phase = "Warming up"
                case .frame(let snapshot):
                    self.phase = "Measuring"
                    self.readout = snapshot
                case .summarizing: self.phase = "Saving"
                case .finished(let url, let plan):
                    self.placement = plan
                    self.result = url
                    self.phase = url == nil ? "Ready" : "Complete"
                    self.active = nil
                case .failed(let reason):
                    self.failure = reason
                    self.phase = "Stopped"
                    self.active = nil
                }
            }
        }
        active = run
        run.start()
    }

    func clear() {
        guard active == nil else { return }
        readout = Readout()
        phase = "Ready"
        result = nil
        placement = nil
    }
}

private final class Preview: UIView {
    override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
    var preview: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    override func layoutSubviews() {
        super.layoutSubviews()
        if let connection = preview.connection, connection.isVideoOrientationSupported {
            connection.videoOrientation = .landscapeRight
        }
    }
}

private struct Viewfinder: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> Preview {
        let view = Preview()
        view.preview.videoGravity = .resizeAspect
        view.preview.session = session
        return view
    }
    func updateUIView(_ uiView: Preview, context: Context) {
        uiView.setNeedsLayout()
    }
    static func dismantleUIView(_ uiView: Preview, coordinator: ()) {
        uiView.preview.session = nil
    }
}

/// The sample and the mark are bundled files, outside the asset catalog.
/// Decode once when the view is created, independent of frame updates.
private struct BundledImage: UIViewRepresentable {
    let name: String
    let fileExtension: String

    func makeUIView(context: Context) -> UIImageView {
        let view = UIImageView()
        view.contentMode = .scaleAspectFit
        if let url = Bundle.main.url(forResource: name, withExtension: fileExtension) {
            view.image = UIImage(contentsOfFile: url.path)
        }
        return view
    }

    func sizeThatFits(_ proposal: ProposedViewSize, uiView: UIImageView, context: Context) -> CGSize? {
        proposal.replacingUnspecifiedDimensions()
    }

    func updateUIView(_ uiView: UIImageView, context: Context) {}
}

private struct Boxes: View {
    let snapshot: Readout
    var body: some View {
        Canvas { context, size in
            let source = snapshot.dimensions
            guard source.width > 0, source.height > 0 else { return }
            let scale = min(size.width / source.width, size.height / source.height)
            let x = (size.width - source.width * scale) / 2
            let y = (size.height - source.height * scale) / 2
            for person in snapshot.people {
                let box = person.rect.applying(CGAffineTransform(a: scale, b: 0, c: 0, d: scale, tx: x, ty: y))
                let path = Path(roundedRect: box, cornerRadius: 2)
                context.stroke(path, with: .color(.black.opacity(0.55)), lineWidth: 3)
                context.stroke(path, with: .color(.white), lineWidth: 1.5)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

private struct Metric: View {
    let label: String
    let value: String
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label).font(.caption2).foregroundStyle(.secondary)
            Text(value).font(.system(.title3, design: .rounded).weight(.medium))
                .monospacedDigit().lineLimit(1).minimumScaleFactor(0.65)
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct FieldView: View {
    @Environment(\.scenePhase) private var scene
    @StateObject private var model = Controller()
    private let accent = Color(red: 0.61, green: 0.8, blue: 1)
    private var reading: Readout { model.readout }
    private var active: Bool { model.active != nil }
    private var timing: Latency? { reading.summary.totalMS }

    var body: some View {
        GeometryReader { geo in
            HStack(spacing: 20) {
                VStack(spacing: 12) {
                    HStack(spacing: 8) {
                        BundledImage(name: "sparrow_mark", fileExtension: "png").frame(width: 26, height: 26)
                        Text("Sparrow").font(.headline)
                        Spacer()
                        Text(model.phase).foregroundStyle(accent)
                        if reading.frames > 0 {
                            Text("·  \(reading.frames) frames").monospacedDigit()
                        }
                    }.font(.subheadline)
                    ZStack {
                        Color.black
                        if model.settings.camera {
                            if let run = model.active {
                                Viewfinder(session: run.session)
                                Boxes(snapshot: reading)
                            } else {
                                VStack(spacing: 10) {
                                    Image(systemName: "video").font(.title2)
                                    Text("Rear camera   ·   720p").font(.callout)
                                    Text("Frames stay on this phone.").font(.footnote).foregroundStyle(.secondary)
                                }
                            }
                        } else {
                            BundledImage(name: "scene_skate_raw", fileExtension: "jpg")
                            Boxes(snapshot: reading)
                        }
                    }.clipShape(RoundedRectangle(cornerRadius: 12))
                    HStack {
                        Metric(label: "p50 · ms", value: number(timing?.p50))
                        Metric(label: "p95 · ms", value: number(timing?.p95))
                        Metric(label: "People", value: reading.frames == 0 ? "–" : String(reading.people.count))
                        Metric(label: "Drops", value: model.settings.camera ? String(reading.dropped) : "–")
                        Metric(label: "Thermal", value: reading.thermal)
                    }
                }
                VStack(spacing: 10) {
                    ScrollView {
                        options
                    }.scrollIndicators(.hidden)
                    actions
                }.frame(width: min(282, geo.size.width * 0.38))
            }.padding(.horizontal, 12).padding(.vertical, 8)
        }
        .background(Color(white: 0.075).ignoresSafeArea())
        .tint(accent)
        .onChange(of: scene) { phase in
            if phase == .background { model.active?.stop() }
            UIApplication.shared.isIdleTimerDisabled = phase == .active && active
        }
        .onChange(of: active) { running in UIApplication.shared.isIdleTimerDisabled = running }
        .onChange(of: model.settings) { _ in model.clear() }
        .alert("Sparrow", isPresented: Binding(get: { model.failure != nil }, set: { if !$0 { model.failure = nil } })) {
            Button("OK") { model.failure = nil }
        } message: { Text(model.failure ?? "") }
        .onAppear {
            if CommandLine.arguments.contains("--sample") { model.start() }
        }
    }

    private func number(_ value: Double?) -> String {
        value.map { String(format: "%.2f", $0) } ?? "–"
    }

    private var options: some View {
        VStack(alignment: .leading, spacing: 10) {
            Picker("Input", selection: $model.settings.camera) {
                Text("Sample").tag(false)
                Text("Camera").tag(true)
            }.pickerStyle(.segmented)
            Picker("Graph", selection: $model.settings.refined) {
                Text("Dense").tag(false)
                Text("Refined").tag(true)
            }.pickerStyle(.segmented)
            Picker("Size", selection: $model.settings.shape) {
                ForEach(["416", "512", "640", "Wide512"], id: \.self) { size in
                    Text(size == "Wide512" ? "Wide" : size).tag(size)
                }
            }.pickerStyle(.segmented)
            HStack {
                Text("Compute")
                Spacer()
                Picker("Compute", selection: $model.settings.units) {
                    ForEach(["Auto", "CPU + NE", "CPU + GPU", "CPU"], id: \.self) { Text($0) }
                }.labelsHidden().pickerStyle(.menu)
            }
            Stepper("Confidence  \(String(format: "%.2f", model.settings.confidence))",
                    value: $model.settings.confidence, in: 0.1...0.9, step: 0.05)
                .monospacedDigit()
            if let plan = model.placement {
                Text("Preferred ops   CPU \(plan.cpu)   GPU \(plan.gpu)   NE \(plan.neuralEngine)")
                    .font(.caption).monospacedDigit()
            }
            if let prediction = reading.summary.predictionMS {
                Text("Core ML alone   \(number(prediction.p50)) ms p50").font(.footnote).monospacedDigit()
            } else {
                Text(model.settings.shape == "Wide512" ? "512 × 288 for landscape video" : "Ten warmup frames are excluded.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }.font(.subheadline).disabled(active)
    }

    private var actions: some View {
        HStack {
            Button {
                if let run = model.active { run.stop() } else { model.start() }
            } label: {
                Label(active ? "Stop" : (model.settings.camera ? "Start camera" : "Run 100 frames"),
                      systemImage: active ? "stop.fill" : "play.fill")
                      .font(.headline).foregroundStyle(.black).frame(maxWidth: .infinity, minHeight: 34)
            }.buttonStyle(.borderedProminent).tint(active ? .white : accent)
                .disabled(model.phase == "Saving")
            if let url = model.result {
                ShareLink(item: url) {
                    Image(systemName: "square.and.arrow.up").frame(width: 44, height: 44)
                }.accessibilityLabel("Share timing report")
            }
        }
    }
}
