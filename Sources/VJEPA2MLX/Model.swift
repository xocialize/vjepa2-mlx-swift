//
//  Model.swift
//  VJEPA2MLX
//
//  V-JEPA2 — isomorphic to vjepa2-mlx's models/modeling_vjepa2.py (itself isomorphic to the HF
//  transformers reference; key-compatible loading). Scope: encoder + attentive pooler +
//  classifier. NHWC/NDHWC throughout (MLX conv layout).
//

import Foundation
import MLX
import MLXFast
import MLXNN

// MARK: - Patch embedding

/// 3D tubelet patch embedding. Conv3d kernel = stride = (tubelet, patch, patch); MLX Conv3d is
/// NDHWC so input is [B, T, H, W, C]; output reshaped to [B, D'·H'·W', hidden] (row-major).
final class PatchEmbed3D: Module {
    @ModuleInfo var proj: Conv3d

    init(_ config: VJEPA2Config) {
        self._proj.wrappedValue = Conv3d(
            inputChannels: config.inChans,
            outputChannels: config.hiddenSize,
            kernelSize: .init((config.tubeletSize, config.patchSize, config.patchSize)),
            stride: .init((config.tubeletSize, config.patchSize, config.patchSize)))
    }

    func callAsFunction(_ videoBTHWC: MLXArray) -> MLXArray {
        let x = proj(videoBTHWC)                       // [B, D', H', W', hidden]
        let B = x.shape[0], D = x.shape[1], H = x.shape[2], W = x.shape[3], C = x.shape[4]
        return x.reshaped([B, D * H * W, C])
    }
}

// MARK: - Transformer

final class VJEPA2MLP: Module, UnaryLayer {
    @ModuleInfo var fc1: Linear
    @ModuleInfo var fc2: Linear

    init(hiddenSize: Int, mlpRatio: Float) {
        let hidden = Int(Float(hiddenSize) * mlpRatio)
        self._fc1.wrappedValue = Linear(hiddenSize, hidden)
        self._fc2.wrappedValue = Linear(hidden, hiddenSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(gelu(fc1(x)))
    }
}

final class VJEPA2RopeAttention: Module {
    @ModuleInfo var query: Linear
    @ModuleInfo var key: Linear
    @ModuleInfo var value: Linear
    @ModuleInfo var proj: Linear

    let numHeads: Int
    let headDim: Int
    let scaling: Float
    let gridSize: Int
    let dims: (Int, Int, Int)

    init(_ config: VJEPA2Config, hiddenSize: Int, numHeads: Int) {
        self.numHeads = numHeads
        self.headDim = hiddenSize / numHeads
        self.scaling = 1.0 / Float(headDim).squareRoot()
        self.gridSize = config.cropSize / config.patchSize
        let axisDim = 2 * ((headDim / 3) / 2)
        self.dims = (axisDim, axisDim, axisDim)
        self._query.wrappedValue = Linear(hiddenSize, hiddenSize, bias: config.qkvBias)
        self._key.wrappedValue = Linear(hiddenSize, hiddenSize, bias: config.qkvBias)
        self._value.wrappedValue = Linear(hiddenSize, hiddenSize, bias: config.qkvBias)
        self._proj.wrappedValue = Linear(hiddenSize, hiddenSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let B = x.shape[0], N = x.shape[1]

        func split(_ t: MLXArray) -> MLXArray {
            t.reshaped([B, N, numHeads, headDim]).transposed(0, 2, 1, 3)
        }

        var q = split(query(x))
        var k = split(key(x))
        let v = split(value(x))

        let pos = getPositionIds(numTokens: N, gridSize: gridSize)
        k = applyRotaryEmbeddings(k, positions: pos, dims: dims)
        q = applyRotaryEmbeddings(q, positions: pos, dims: dims)

        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v,
                                                  scale: scaling, mask: nil)
        return proj(o.transposed(0, 2, 1, 3).reshaped([B, N, numHeads * headDim]))
    }
}

final class VJEPA2Layer: Module {
    @ModuleInfo var norm1: LayerNorm
    @ModuleInfo var attention: VJEPA2RopeAttention
    @ModuleInfo var norm2: LayerNorm
    @ModuleInfo var mlp: VJEPA2MLP

    init(_ config: VJEPA2Config, hiddenSize: Int, numHeads: Int, mlpRatio: Float) {
        self._norm1.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: config.layerNormEps)
        self._attention.wrappedValue = VJEPA2RopeAttention(config, hiddenSize: hiddenSize, numHeads: numHeads)
        self._norm2.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = VJEPA2MLP(hiddenSize: hiddenSize, mlpRatio: mlpRatio)
    }

    func callAsFunction(_ xIn: MLXArray) -> MLXArray {
        var x = xIn + attention(norm1(xIn))
        x = x + mlp(norm2(x))
        return x
    }
}

// MARK: - Encoder

final class VJEPA2Embeddings: Module {
    @ModuleInfo(key: "patch_embeddings") var patchEmbeddings: PatchEmbed3D
    let tubeletSize: Int

    init(_ config: VJEPA2Config) {
        self.tubeletSize = config.tubeletSize
        self._patchEmbeddings.wrappedValue = PatchEmbed3D(config)
    }

    /// videoBTHWC: `[B, T, H, W, C]` (frames repeated to ≥ tubelet upstream when needed).
    func callAsFunction(_ videoBTHWC: MLXArray) -> MLXArray {
        var v = videoBTHWC
        if v.shape[1] < tubeletSize {
            v = repeated(v, count: tubeletSize, axis: 1)
        }
        return patchEmbeddings(v)
    }
}

final class VJEPA2Encoder: Module {
    @ModuleInfo var embeddings: VJEPA2Embeddings
    @ModuleInfo var layer: [VJEPA2Layer]
    @ModuleInfo var layernorm: LayerNorm

    init(_ config: VJEPA2Config) {
        self._embeddings.wrappedValue = VJEPA2Embeddings(config)
        self._layer.wrappedValue = (0..<config.numHiddenLayers).map { _ in
            VJEPA2Layer(config, hiddenSize: config.hiddenSize,
                        numHeads: config.numAttentionHeads, mlpRatio: config.mlpRatio)
        }
        self._layernorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
    }

    func callAsFunction(_ videoBTHWC: MLXArray) -> MLXArray {
        var h = embeddings(videoBTHWC)
        for l in layer {
            h = l(h)
        }
        return layernorm(h)
    }
}

/// Bare encoder → last_hidden_state (the embedding model).
public final class VJEPA2Model: Module {
    @ModuleInfo var encoder: VJEPA2Encoder

    public init(_ config: VJEPA2Config) {
        self._encoder.wrappedValue = VJEPA2Encoder(config)
    }

    /// videoBTHWC: `[B, T, H, W, 3]` normalized frames → `[B, N, hidden]` token embeddings.
    public func callAsFunction(_ videoBTHWC: MLXArray) -> MLXArray {
        encoder(videoBTHWC)
    }
}

// MARK: - Attentive pooler + classifier

final class VJEPA2PoolerSelfAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let numHeads: Int
    let headDim: Int
    let scale: Float

    init(_ config: VJEPA2Config) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.hiddenSize / numHeads
        self.scale = 1.0 / Float(headDim).squareRoot()
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._outProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let B = x.shape[0], N = x.shape[1]
        func split(_ t: MLXArray) -> MLXArray {
            t.reshaped([B, N, numHeads, headDim]).transposed(0, 2, 1, 3)
        }
        let o = MLXFast.scaledDotProductAttention(
            queries: split(qProj(x)), keys: split(kProj(x)), values: split(vProj(x)),
            scale: scale, mask: nil)
        return outProj(o.transposed(0, 2, 1, 3).reshaped([B, N, numHeads * headDim]))
    }
}

/// Cross-attention — no output projection (matches upstream).
final class VJEPA2PoolerCrossAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear

    let numHeads: Int
    let headDim: Int
    let scale: Float

    init(_ config: VJEPA2Config) {
        self.numHeads = config.numAttentionHeads
        self.headDim = config.hiddenSize / numHeads
        self.scale = 1.0 / Float(headDim).squareRoot()
        self._qProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._kProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
        self._vProj.wrappedValue = Linear(config.hiddenSize, config.hiddenSize)
    }

    func callAsFunction(_ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray) -> MLXArray {
        let B = queries.shape[0], Q = queries.shape[1], E = queries.shape[2]
        let Nkv = keys.shape[1]
        let q = qProj(queries).reshaped([B, Q, numHeads, headDim]).transposed(0, 2, 1, 3)
        let k = kProj(keys).reshaped([B, Nkv, numHeads, headDim]).transposed(0, 2, 1, 3)
        let v = vProj(values).reshaped([B, Nkv, numHeads, headDim]).transposed(0, 2, 1, 3)
        let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v,
                                                  scale: scale, mask: nil)
        return o.transposed(0, 2, 1, 3).reshaped([B, Q, E])
    }
}

final class VJEPA2PoolerSelfAttentionLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: VJEPA2PoolerSelfAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo var mlp: VJEPA2MLP

    init(_ config: VJEPA2Config) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._selfAttn.wrappedValue = VJEPA2PoolerSelfAttention(config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = VJEPA2MLP(hiddenSize: config.hiddenSize, mlpRatio: 4)
    }

    func callAsFunction(_ xIn: MLXArray) -> MLXArray {
        var x = xIn + selfAttn(layerNorm1(xIn))
        x = x + mlp(layerNorm2(x))
        return x
    }
}

final class VJEPA2PoolerCrossAttentionLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "cross_attn") var crossAttn: VJEPA2PoolerCrossAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo var mlp: VJEPA2MLP

    init(_ config: VJEPA2Config) {
        self._layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._crossAttn.wrappedValue = VJEPA2PoolerCrossAttention(config)
        self._layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: config.layerNormEps)
        self._mlp.wrappedValue = VJEPA2MLP(hiddenSize: config.hiddenSize, mlpRatio: 4)
    }

    func callAsFunction(_ queries: MLXArray, _ hiddenState: MLXArray) -> MLXArray {
        let h = layerNorm1(hiddenState)
        var x = queries + crossAttn(queries, h, h)
        x = x + mlp(layerNorm2(x))
        return x
    }
}

final class VJEPA2AttentivePooler: Module {
    @ParameterInfo(key: "query_tokens") var queryTokens: MLXArray
    @ModuleInfo(key: "cross_attention_layer") var crossAttentionLayer: VJEPA2PoolerCrossAttentionLayer
    @ModuleInfo(key: "self_attention_layers") var selfAttentionLayers: [VJEPA2PoolerSelfAttentionLayer]

    init(_ config: VJEPA2Config) {
        self._queryTokens.wrappedValue = MLXArray.zeros([1, 1, config.hiddenSize])
        self._crossAttentionLayer.wrappedValue = VJEPA2PoolerCrossAttentionLayer(config)
        self._selfAttentionLayers.wrappedValue = (0..<config.numPoolerLayers).map { _ in
            VJEPA2PoolerSelfAttentionLayer(config)
        }
    }

    func callAsFunction(_ hiddenIn: MLXArray) -> MLXArray {
        var hidden = hiddenIn
        for l in selfAttentionLayers {
            hidden = l(hidden)
        }
        let B = hidden.shape[0]
        let queries = broadcast(queryTokens, to: [B, 1, queryTokens.shape[2]])
        hidden = crossAttentionLayer(queries, hidden)
        return hidden[0..., 0]
    }
}

/// Encoder + attentive pooler + linear classifier (the SSv2-probe checkpoints).
public final class VJEPA2ForVideoClassification: Module {
    @ModuleInfo var vjepa2: VJEPA2Model
    @ModuleInfo var pooler: VJEPA2AttentivePooler
    @ModuleInfo var classifier: Linear

    public init(_ config: VJEPA2Config) {
        self._vjepa2.wrappedValue = VJEPA2Model(config)
        self._pooler.wrappedValue = VJEPA2AttentivePooler(config)
        self._classifier.wrappedValue = Linear(config.hiddenSize, config.numLabels)
    }

    /// videoBTHWC: `[B, T, H, W, 3]` → logits `[B, numLabels]`.
    public func callAsFunction(_ videoBTHWC: MLXArray) -> MLXArray {
        classifier(pooler(vjepa2(videoBTHWC)))
    }

    /// The pooled clip embedding (pre-classifier) — the router/planner feature vector.
    public func pooled(_ videoBTHWC: MLXArray) -> MLXArray {
        pooler(vjepa2(videoBTHWC))
    }
}

// MARK: - Weight loading

public enum VJEPA2Error: Error, CustomStringConvertible {
    case weightsFileNotFound(String)
    case loadFailed(String)

    public var description: String {
        switch self {
        case .weightsFileNotFound(let p): return "VJEPA2 weights not found: \(p)"
        case .loadFailed(let d): return "VJEPA2 weight load failed: \(d)"
        }
    }
}

extension Module {
    /// Load an mlx-community V-JEPA2 checkpoint (keys are 1:1 with this module tree).
    public func loadVJEPA2Weights(from url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VJEPA2Error.weightsFileNotFound(url.path)
        }
        do {
            let arrays = try MLX.loadArrays(url: url)
            let parameters = ModuleParameters.unflattened(arrays)
            try update(parameters: parameters, verify: .noUnusedKeys)
            MLX.eval(self.parameters())
        } catch let e as VJEPA2Error {
            throw e
        } catch {
            throw VJEPA2Error.loadFailed(error.localizedDescription)
        }
    }
}
