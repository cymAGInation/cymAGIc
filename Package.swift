// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "Cymagic",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "Cymagic",
            path: "Sources/Cymagic",
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
