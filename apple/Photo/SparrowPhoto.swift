import SwiftUI
import UIKit

@main
struct SparrowPhoto: App {
    var body: some Scene {
        WindowGroup { PhotoView() }
    }
}

// One bundled photo, one prediction. Selecting a different object reuses the result.
private struct PhotoView: View {
    private let photo = UIImage(named: "scene_skate_raw.jpg")
    @State private var objects: [DetectedObject] = []
    @State private var selection = 0
    @State private var status = "Looking for objects…"

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 16) {
                if let photo {
                    Image(uiImage: photo).resizable().scaledToFit()
                        .overlay {
                            if objects.indices.contains(selection) {
                                overlay(objects[selection], on: photo.size)
                            }
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 12))
                        .accessibilityLabel("Skater above a crowd at a skatepark")
                        .padding(.horizontal)
                }
                Text(status).foregroundStyle(.secondary).padding(.horizontal)
                List(objects.indices, id: \.self) { i in
                    let object = objects[i]
                    Button {
                        selection = i
                    } label: {
                        HStack {
                            Text(object.label.capitalized).foregroundStyle(.primary)
                            Spacer()
                            Text(object.score, format: .percent.precision(.fractionLength(0)))
                                .monospacedDigit().foregroundStyle(.secondary)
                            Image(systemName: "checkmark").opacity(selection == i ? 1 : 0)
                        }
                    }
                    .accessibilityAddTraits(selection == i ? .isSelected : [])
                }
                .listStyle(.plain)
            }
            .navigationTitle("Skatepark")
            .task {
                guard let image = photo?.cgImage,
                      let url = Bundle.main.url(forResource: "Objects640", withExtension: "mlmodelc")
                else { status = "Add Objects640 and the sample photo to the app target."; return }
                do {
                    let result = try await Self.analyze(image, modelURL: url)
                    objects = result.objects
                    status = objects.isEmpty ? "No objects found." : "Select an object to see its mask."
                } catch {
                    status = error.localizedDescription
                }
            }
        }
    }

    nonisolated private static func analyze(_ photo: CGImage, modelURL: URL) async throws -> ObjectFrame {
        let detector = try ObjectDetector(compiledModelAt: modelURL)
        return try detector.detect(photo, masks: detector.hasMasks)
    }

    private func overlay(_ object: DetectedObject, on image: CGSize) -> some View {
        GeometryReader { proxy in
            let scale = proxy.size.width / image.width
            let rect = object.rect
            if let mask = object.mask, let alpha = mask.alphaImage {
                Image(decorative: alpha, scale: 1).renderingMode(.template).resizable()
                    .foregroundStyle(.yellow.opacity(0.52))
                    .frame(width: CGFloat(mask.width) * scale, height: CGFloat(mask.height) * scale)
                    .offset(x: CGFloat(mask.x) * scale, y: CGFloat(mask.y) * scale)
            }
            Rectangle().stroke(.yellow, lineWidth: 2)
                .frame(width: rect.width * scale, height: rect.height * scale)
                .offset(x: rect.minX * scale, y: rect.minY * scale)
        }
    }
}

private extension ObjectMask {
    var alphaImage: CGImage? {
        // White premultiplied RGBA gives SwiftUI an alpha channel to tint.
        let rgba = pixels.map { UInt32($0) * 0x01010101 }
        guard let data = CGDataProvider(data: rgba.withUnsafeBytes { Data($0) } as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
                       provider: data, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
