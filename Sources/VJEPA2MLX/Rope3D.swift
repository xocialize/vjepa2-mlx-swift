//
//  Rope3D.swift
//  VJEPA2MLX
//
//  3D Rotary Position Embeddings — isomorphic to vjepa2-mlx's ops/rope_3d.py (the crux op,
//  parity-locked there vs transformers).
//
//  Per-axis split of head_dim (64): d = h = w = 20 (= 2*((64//3)//2)), remainder 4 passthrough.
//  Position ids decompose the flattened token index over a (depth, height, width) grid using the
//  CONFIG grid size — not the actual input spatial size.
//
//  rotate() quirk preserved exactly: cos/sin are CONCAT-TILED (emb = [e, e]) so index i uses
//  freq[i mod d/2]; but the rotated half is INTERLEAVED (y[2j] = -x[2j+1], y[2j+1] = x[2j]).
//  Match it, don't "fix" it — this is how the checkpoints were trained.
//

import Foundation
import MLX

/// x: `[..., N, D]`; pos: `[N]`. Returns the rotated tensor.
func rotateQueriesOrKeys(_ x: MLXArray, pos: MLXArray) -> MLXArray {
    let D = x.shape[x.ndim - 1]
    var omega = MLXArray(Array(0..<(D / 2)).map { Float($0) }) / Float(D) * 2.0
    omega = 1.0 / pow(MLXArray(Float(10000)), omega)                 // [D/2]
    let freq = pos.asType(.float32).expandedDimensions(axis: -1) * omega  // [N, D/2]
    let embSin = concatenated([sin(freq), sin(freq)], axis: -1)      // [N, D] (concat-tiled)
    let embCos = concatenated([cos(freq), cos(freq)], axis: -1)

    var yShape = x.shape
    yShape[yShape.count - 1] = D / 2
    yShape.append(2)
    let pairs = x.reshaped(yShape)
    let y1 = pairs[.ellipsis, 0]
    let y2 = pairs[.ellipsis, 1]
    let y = stacked([-y2, y1], axis: -1).reshaped(x.shape)           // interleaved rotate
    return x * embCos + y * embSin
}

/// qk: `[B, H, N, head_dim]`; positions = (d, h, w) each `[N]`.
func applyRotaryEmbeddings(_ qk: MLXArray, positions: (MLXArray, MLXArray, MLXArray),
                           dims: (Int, Int, Int)) -> MLXArray {
    let (dDim, hDim, wDim) = dims
    let (posD, posH, posW) = positions
    var s = 0
    let qkd = rotateQueriesOrKeys(qk[.ellipsis, s..<(s + dDim)], pos: posD); s += dDim
    let qkh = rotateQueriesOrKeys(qk[.ellipsis, s..<(s + hDim)], pos: posH); s += hDim
    let qkw = rotateQueriesOrKeys(qk[.ellipsis, s..<(s + wDim)], pos: posW); s += wDim
    var parts = [qkd, qkh, qkw]
    if s < qk.shape[qk.ndim - 1] {
        parts.append(qk[.ellipsis, s...])
    }
    return concatenated(parts, axis: -1)
}

/// Decompose the flattened token index over a (depth, height, width) grid (config grid size).
func getPositionIds(numTokens: Int, gridSize: Int) -> (MLXArray, MLXArray, MLXArray) {
    let ids = MLXArray(Array(0..<Int32(numTokens)))
    let tpf = Int32(gridSize * gridSize)
    let frame = floorDivide(ids, MLXArray(tpf))
    let height = floorDivide(ids - tpf * frame, MLXArray(Int32(gridSize)))
    let width = (ids - tpf * frame) - Int32(gridSize) * height
    return (frame, height, width)
}
