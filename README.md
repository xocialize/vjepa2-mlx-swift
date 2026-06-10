# vjepa2-mlx-swift

Swift / [MLX](https://github.com/ml-explore/mlx-swift) **V-JEPA2 ViT-L** video encoder +
attentive-probe classifier for Apple Silicon. Companion to the Python reference
[`xocialize/vjepa2-mlx`](https://github.com/xocialize/vjepa2-mlx) (parity-locked vs transformers).

**Parity:** SSv2 classification vs the Python reference on real weights — **logits cosine
0.9999998, pooled cosine 0.9999995, argmax ✓** (fp32, `VJEPA2ParityTests`).

Scope v0.1: encoder (3D tubelet patch-embed + 24× pre-LN blocks with **3D-RoPE** — the
concat-tiled/interleaved convention preserved exactly) + attentive pooler + linear classifier.
The JEPA predictor / AC predictor are out of scope here (see the Python reference).

## Usage

```swift
import VJEPA2MLX

let model = VJEPA2ForVideoClassification(.vitlFPC16SSv2)
try model.loadVJEPA2Weights(from: weightsURL)   // mlx-community/V-JEPA2-vitl-fpc16-256-ssv2

// video: [B, T, H, W, 3] normalized frames (T=16, 256², BTHWC)
let logits = model(video)            // [B, 174]
let feature = model.pooled(video)    // [B, 1024] — the router/planner clip embedding
```

## Weights

`mlx-community/V-JEPA2-vitl-fpc16-256-ssv2` (classifier) · `…-vitl-fpc64-256` (bare encoder).
Keys are 1:1 with the module tree (`verify: .noUnusedKeys`). MIT (Meta V-JEPA2).

## Testing

Parity tests evaluate MLX ops — `xcodebuild test`, not `swift test`.

## License

MIT (port code + weights; Meta V-JEPA2 is MIT).
