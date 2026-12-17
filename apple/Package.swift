// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SparrowCamera",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "SparrowCamera", targets: ["SparrowCamera"]),
        .executable(name: "sparrow-bench", targets: ["SparrowBench"])
    ],
    targets: [
        .target(name: "SparrowCamera"),
        .executableTarget(name: "SparrowBench", dependencies: ["SparrowCamera"]),
        .testTarget(name: "SparrowCameraTests", dependencies: ["SparrowCamera"])
    ]
)
