// swift-tools-version: 6.0
import PackageDescription

// vjepa2-mlx-swift — Swift/MLX V-JEPA2 ViT-L video encoder + attentive-probe classifier for
// Apple Silicon. Companion to the Python reference `xocialize/vjepa2-mlx` (parity-locked vs
// PyTorch/transformers). Scope v0.1: encoder + attentive pooler + classifier (the embedding /
// classification paths); the JEPA predictor is out of scope here.
let package = Package(
    name: "vjepa2-mlx-swift",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "VJEPA2MLX", targets: ["VJEPA2MLX"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.30.0"),
    ],
    targets: [
        .target(
            name: "VJEPA2MLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "VJEPA2MLXTests",
            dependencies: [
                "VJEPA2MLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
            ]
        ),
    ]
)
