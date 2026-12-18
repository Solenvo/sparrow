// swift-tools-version: 5.9
import PackageDescription

// The repository package contains just the library. apple/ also builds the benchmark CLI.
let package = Package(
    name: "SparrowCamera",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [.library(name: "SparrowCamera", targets: ["SparrowCamera"])],
    targets: [
        .target(name: "SparrowCamera", path: "apple/Sources/SparrowCamera"),
        .testTarget(
            name: "SparrowCameraTests",
            dependencies: ["SparrowCamera"],
            path: "apple/Tests/SparrowCameraTests"
        )
    ]
)
