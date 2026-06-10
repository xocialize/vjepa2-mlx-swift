//
//  Config.swift
//  VJEPA2MLX
//
//  Pinned from facebook/vjepa2-vitl-fpc64-256 config.json + the HF transformers
//  modeling_vjepa2.py (isomorphic to vjepa2-mlx's config.py). NOTE: the 3D-RoPE
//  settings are NOT serialized in config.json — they're pinned from the modeling code.
//

import Foundation

public struct VJEPA2Config: Sendable {
    // --- encoder (ViT-L/16) ---
    public var hiddenSize: Int = 1024
    public var numHiddenLayers: Int = 24
    public var numAttentionHeads: Int = 16
    public var mlpRatio: Float = 4
    public var patchSize: Int = 16
    public var tubeletSize: Int = 2
    public var cropSize: Int = 256
    public var framesPerClip: Int = 64
    public var inChans: Int = 3
    public var layerNormEps: Float = 1e-6
    public var qkvBias: Bool = true
    // --- attentive pooler / classifier (classification checkpoints) ---
    public var numPoolerLayers: Int = 3
    public var numLabels: Int = 174   // SSv2; overridden per checkpoint

    public var headDim: Int { hiddenSize / numAttentionHeads }   // 64
    public var gridHW: Int { cropSize / patchSize }              // 16

    public init() {}

    /// ViT-L encoder checkpoint (embeddings) — mlx-community/V-JEPA2-vitl-fpc64-256.
    public static let vitlFPC64 = VJEPA2Config()

    /// SSv2 attentive-probe classification checkpoint — mlx-community/V-JEPA2-vitl-fpc16-256-ssv2.
    public static var vitlFPC16SSv2: VJEPA2Config {
        var c = VJEPA2Config()
        c.framesPerClip = 16
        return c
    }
}
