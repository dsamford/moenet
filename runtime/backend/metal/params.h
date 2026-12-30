// Arguments of the kernels, shared by the shaders and the host. Every field is 4 bytes. SPDX-License-Identifier: MIT
#ifndef MOENET_METAL_PARAMS_H
#define MOENET_METAL_PARAMS_H

#define MNB_BLOCK 32  // inputs per quantization block
#define MNB_TILE 64   // outputs per tile of a quantized matrix

// Quantized matrix, K inputs, N outputs (padded to whole tiles with zero weights):
//   code  uint   [tile][K/32][64][8]  32 int8 codes of one output, the first input in the lowest byte
//   scale ushort [tile][K/32][64]     binary16 bits
// Expert e of a tensor starts at byte e * blob:
//   uint  [tile][K/32][64][4]         the 16 packed bytes of an MXFP4 block, as in the file
//   uchar [tile][K/32][64]            its exponent, value = T[code] * 2^(e-128)
// Quantized inputs: the 32 codes of block b and row r start at dword b*sb + r*sr; their scale is d[b*db + r*dr].

struct quantize_args { uint rows, stride, sb, sr, db, dr; float clamp; };
struct product_args { uint k, sb, sr, db, dr, stride; };
struct expert_args { uint k, n, share, blob, codes, sb, sr, db, dr; };
struct dense_args { uint k, n, row0, rows, pieces, stride; };
struct rms_args { uint streams, n, weighted; float eps; float read[4]; };
struct norm_args { uint stride, n; float eps; };
struct residual_args { uint streams, n; float mix[16]; float write[4]; };
struct route_args { uint stride, n, used, logit_bias; float scale; };
struct copy_args { uint stride, n; float clamp; };
struct attend_args { uint qs, top, pos, dim; };
struct score_args { uint qs, ws, pos, row0, dim, stride; };
struct select_args { uint stride, pos, top; };
struct head_norm_args { uint gs, heads, n, gated; float eps; };
struct recur_args {
    uint heads, key, value, steps, conv, width;  // width: channels of u = H D (1 + R) + H V R
    uint slots, snaps;                           // ring sizes: rows of u, snapshots of M
    uint ys, at_alpha, at_beta, pos, rows, first_kept;
    float decay_min;
};

#endif
