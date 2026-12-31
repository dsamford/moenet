/* moenet_backend.h: the one C interface between moenet's native segment worker
 * and a device backend (libmoenet_cpu, _hip, _cuda, _sycl), loaded at run time.
 *
 * The host reads the GGUF files, speaks the pipe protocol and checks every
 * position. A backend owns one device, the weights of consecutive blocks and
 * their attention and recurrent state. This header states WHAT must be
 * computed, never how: tile sizes, repacking, subgroup sizes and kernel fusion
 * are private to a backend.
 *
 * Version 1 is FROZEN. It only grows: new functions, new flag bits, and new
 * fields at the end of structs that start with struct_size. The host loads new
 * functions as optional symbols.
 *
 * Rules
 *  - Functions returning int: 0 is success, -1 failure with the reason in
 *    mnb_last_error(). Nothing may throw, abort or exit across this interface.
 *  - One mnb_device and its segments are used by one thread at a time.
 *  - All host floats are IEEE binary32, little endian, row-major [rows, width].
 *    Host pointers have only 4-byte alignment and are valid during the call.
 *  - The caller zero-fills structs and sets struct_size before every call. A
 *    backend must not read or write beyond the caller's struct_size.
 *  - Never print or return serial numbers, UUIDs, PCI addresses, host names or
 *    file paths: error text and device information end up in public reports.
 */
#ifndef MOENET_BACKEND_H
#define MOENET_BACKEND_H
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  define MNB_EXPORT __declspec(dllexport)
#else
#  define MNB_EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define MNB_ABI_VERSION 1u
#define MNB_MAX_ROWS 64      /* without mnb_rows_v1; tune for 1 to 16 */
#define MNB_MAX_PROMPT_ROWS 4096 /* no backend may offer more in mnb_rows_v1 */
#define MNB_MAX_ROLLBACK 63

typedef struct mnb_device mnb_device;
typedef struct mnb_segment mnb_segment;

MNB_EXPORT uint32_t mnb_abi_version(void);
MNB_EXPORT const char *mnb_backend_name(void); /* "cpu", "hip", "cuda", "sycl", "metal" */

/* ---- Capabilities ------------------------------------------------------- */
/* Set a bit only for what the device or its compiled code object is known to
 * have. Never infer one from a product generation. */
#define MNB_HAS_FP16          (1ull<<0)  /* binary16 arithmetic, not just conversion */
#define MNB_HAS_BF16          (1ull<<1)  /* bfloat16 arithmetic */
#define MNB_HAS_DOT_I8        (1ull<<2)  /* 4 x int8 dot product into int32 */
#define MNB_HAS_MATRIX_I8     (1ull<<3)  /* int8 matrix unit */
#define MNB_HAS_MATRIX_BF16   (1ull<<4)
#define MNB_HAS_MATRIX_FP16   (1ull<<5)
#define MNB_HAS_MATRIX_FP8    (1ull<<6)  /* optional: nothing here requires FP8 */
#define MNB_HAS_MATRIX_FP4    (1ull<<7)  /* optional: nothing here requires FP4 */
#define MNB_HAS_ATOMIC_I64    (1ull<<8)
#define MNB_HAS_FP64          (1ull<<9)
#define MNB_HAS_LOGIT_ROUTER_V1 (1ull<<10) /* accepts MNB_PART_LOGIT_ROUTER_V1 */
#define MNB_HAS_NANO_EXPERT_SPLIT_V1 (1ull<<11) /* bind_experts_v1 also accepts Nano MXFP4 */
#define MNB_IS_DISPLAY        (1ull<<16) /* may drive a display: keep submissions short */
#define MNB_IS_INTEGRATED     (1ull<<17) /* shares system memory */
#define MNB_IS_REFERENCE      (1ull<<18) /* the CPU reference */

typedef struct mnb_device_info {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t flags;
    uint64_t memory_total;      /* bytes */
    uint64_t memory_free;       /* bytes now, 0 if unknown */
    uint64_t max_allocation;    /* largest single allocation, 0 if unlimited */
    uint32_t subgroup_sizes;    /* bit n set: a subgroup, wave or warp of 2^n */
    uint32_t matrix_rows, matrix_cols, matrix_depth; /* int8 tile, 0 without one */
    char name[96];              /* product name */
    char arch[32];              /* "gfx1201", "sm_86", "intel_gpu_bmg_g21", ... */
    char driver[64];            /* driver or runtime version, "" if unknown */
    char paths[128];            /* usable paths, best first: "matrix,dot,baseline" */
} mnb_device_info;

/* Paths. Every backend has "baseline": the whole model, correct, with only
 * features all its listed targets share: no matrix unit, dot product, FP8,
 * FP4, FP16 or BF16 arithmetic, 64-bit atomics or fixed subgroup size.
 * Faster paths have their own short names ("dot", "matrix", ...). */

MNB_EXPORT int mnb_device_count(void);  /* 0 when none is usable; never an error */
MNB_EXPORT int mnb_device_query(int index, mnb_device_info *info);
/* Optional, added after the freeze: the PCI address "dddd:bb:dd.f" (lower-case hex,
 * terminated), so that the launcher can match this device to a Vulkan device of the same
 * machine. The one exception to the rule about addresses: the host prints it only in the
 * answer to --devices, never in logs or self-test output. */
MNB_EXPORT int mnb_device_location(int index, char *out, size_t size);

typedef struct mnb_open_options {
    uint32_t struct_size;
    int32_t index;              /* as in mnb_device_query */
    int32_t threads;            /* host threads, mainly for the CPU backend; 0: choose */
    uint32_t reserved;
    const char *path;           /* NULL or "": best usable. A path the device cannot
                                   run is an error, never silently replaced. */
    const char *options;        /* "key=value;key=value" for this backend, or NULL */
} mnb_open_options;

MNB_EXPORT int mnb_open(const mnb_open_options *options, mnb_device **device);
MNB_EXPORT void mnb_close(mnb_device *device); /* destroy its segments first; NULL is allowed */
MNB_EXPORT const char *mnb_path(mnb_device *device); /* the path in use */
/* Last error of this device, or with NULL of the last failed call without one
 * on this thread. Never NULL. */
MNB_EXPORT const char *mnb_last_error(mnb_device *device);

/* ---- Loading ------------------------------------------------------------ */
/* Tensor types keep their GGUF numbers. Rows are contiguous, N rows of K.
 *  F32, F16, BF16: K values per row.
 *  Q8_0:  K/32 blocks {binary16 scale; int8 code[32]}, 34 bytes, value = scale*code.
 *  MXFP4: K/32 blocks {uint8 e; uint8 packed[16]}, 17 bytes. Element j < 16 is the
 *         low nibble of packed[j], element 16+j its high nibble.
 *         value = T[nibble] * 2^(e-128), T = {0,1,2,3,4,6,8,12,-0,-1,-2,-3,-4,-6,-8,-12}.
 * A backend may repack a tensor only if every weight VALUE stays exact. */
#define MNB_F32 0u
#define MNB_F16 1u
#define MNB_Q8_0 8u
#define MNB_BF16 30u
#define MNB_MXFP4 39u

#define MNB_MIXER_ATTENTION 1u
#define MNB_MIXER_RECURRENT 2u
#define MNB_FFN_NONE 0u
#define MNB_FFN_DENSE 1u
#define MNB_FFN_ROUTED 2u

typedef struct mnb_layer { /* one block; no struct_size: this struct never changes */
    int32_t block;         /* global block number, used in names and errors */
    uint32_t mixer;        /* MNB_MIXER_* */
    uint32_t ffn;          /* MNB_FFN_* */
    uint32_t reserved;
} mnb_layer;

/* Parts beyond the layers, for a later coordinator backend. A backend that
 * lacks a requested part must fail mnb_segment_create. */
#define MNB_PART_LAYERS 1u /* residual streams in and out */
#define MNB_PART_EMBED  2u /* reserved */
#define MNB_PART_HEAD   4u /* reserved */
#define MNB_PART_MTP    8u /* reserved */

/* Routing extension to ABI v1. Old backends reject the extra part bit.
 * The caller must also check MNB_HAS_LOGIT_ROUTER_V1 on the chosen device. */
#define MNB_PART_LOGIT_ROUTER_V1 (1u<<16)

typedef struct mnb_segment_desc {
    uint32_t struct_size;
    uint32_t parts;             /* MNB_PART_LAYERS, optionally OR MNB_PART_LOGIT_ROUTER_V1 */
    const mnb_layer *layers;    /* consecutive, any count from 1 */
    uint32_t n_layers;
    uint32_t capacity;          /* positions */
    uint32_t max_rows;          /* rows per decode, 1..MNB_MAX_ROWS, or up to mnb_rows_v1 */
    uint32_t max_rollback;      /* 0..MNB_MAX_ROLLBACK */
    /* Model sizes. The self-test uses small ones, so do not hard-code them. */
    uint32_t width;             /* E = 3072 */
    uint32_t streams;           /* S = 3 */
    uint32_t heads, head_dim;   /* 16, 256; one shared key and value head */
    uint32_t index_heads, index_dim, index_top_k; /* 4, 128, 2048 */
    uint32_t rnn_heads, rnn_key, rnn_value, rnn_steps, rnn_conv; /* H D V R C = 24 128 64 3 4 */
    uint32_t dense_width;       /* 12288 */
    uint32_t experts, experts_used, expert_width, latent; /* 512 10 4096 768 */
    float rms_eps, norm_eps;    /* 1e-5, 1e-6 */
    float expert_scale;         /* 3.16 */
    float relu_clamp;           /* 16 */
    float decay_min;            /* 0: no lower bound */
} mnb_segment_desc;

MNB_EXPORT int mnb_segment_create(mnb_device *device, const mnb_segment_desc *desc, mnb_segment **segment);

typedef struct mnb_tensor {
    uint32_t struct_size;
    uint32_t type;              /* MNB_F32, ... */
    int32_t block;              /* global block number */
    uint32_t reserved;
    const char *name;           /* GGUF name without "blk.N.", e.g. "attn_q.weight" */
    uint64_t k, n, m;           /* K per row, N rows, M matrices (experts), else 1 */
    const void *data;           /* may be a file mapping: read it once, in order */
    uint64_t bytes;
} mnb_tensor;

/* Copies or repacks during the call. Any order, each tensor once. Backends
 * check shape and byte count and refuse unknown names. */
MNB_EXPORT int mnb_segment_tensor(mnb_segment *segment, const mnb_tensor *tensor);
/* All tensors present: build kernels and clear the state. */
MNB_EXPORT int mnb_segment_finish(mnb_segment *segment);
MNB_EXPORT void mnb_segment_destroy(mnb_segment *segment); /* NULL is allowed */

/* ---- Decoding ----------------------------------------------------------- */
/* `end` is the number of positions held. Residuals are [rows, E*S], with the S
 * streams interleaved: value[e*S + s]. in and out may be the same buffer.
 *
 * reset:    end = 0, all state cleared.
 * decode:   requires pos == end and pos + rows <= capacity; then end = pos + rows.
 *           The result is complete on return. After a failure the segment may
 *           only be reset or destroyed.
 * rollback: makes pos the new end. Allowed when pos <= end, pos is not below the
 *           last reset or seek, and pos >= top - max_rollback, where top is the
 *           largest end since then. Otherwise it fails and changes nothing. So
 *           repeated rollbacks share one window. State must be BIT-IDENTICAL
 *           to never having decoded them: later output may not differ in any bit
 *           from the same later calls without the rolled-back rows. A batch may
 *           be rolled back in part, so a row's result and state must not depend on
 *           how many rows are decoded together.
 * seek:     clears all state, then sets end = pos as if pos all-zero keys, values
 *           and index keys were cached. For warm-up only.
 * warm:     prepares every kernel and shape up to max_rows, then resets. */
MNB_EXPORT int mnb_segment_reset(mnb_segment *segment);
MNB_EXPORT int mnb_segment_decode(mnb_segment *segment, uint32_t pos, uint32_t rows, const float *in, float *out);
MNB_EXPORT int mnb_segment_rollback(mnb_segment *segment, uint32_t pos);
MNB_EXPORT int mnb_segment_seek(mnb_segment *segment, uint32_t pos);
MNB_EXPORT int mnb_segment_warm(mnb_segment *segment);

typedef struct mnb_memory {
    uint32_t struct_size;
    uint32_t reserved;
    uint64_t weights, state, scratch; /* device bytes allocated */
    uint64_t host;                    /* pinned or shared host bytes */
} mnb_memory;
MNB_EXPORT int mnb_segment_memory(mnb_segment *segment, mnb_memory *memory);

/* Optional mnb_rows_v1: batches of more than MNB_MAX_ROWS rows, for prompts. The
 * answer is for this device, its path and this model; desc->max_rows is ignored.
 * Without this symbol a backend takes up to MNB_MAX_ROWS. It is a limit of the
 * kernels: whether the memory for so many rows is there shows in segment_finish.
 * A chain uses the smallest maximum of its devices, or a worker cuts the batches.
 *
 * Batches of at most 16 rows keep the rule under "Decoding": a row's result and
 * state don't depend on how many rows are decoded together, in any bit. Above 16
 * the last bits may differ from small batches, because chunked or fused products
 * round differently. What still holds for every size, bit for bit: the same calls
 * give the same results, and rows decoded after a batch and rolled back leave no
 * trace. Rows of a large batch itself may be rolled back too (max_rollback).
 * A backend whose rows don't depend on the batch size at any size sets
 * MNB_ROWS_EXACT, and the self-test then demands it. */
#define MNB_ROWS_EXACT 1u
typedef struct mnb_rows {
    uint32_t struct_size;
    uint32_t max_rows;          /* MNB_MAX_ROWS..MNB_MAX_PROMPT_ROWS */
    uint32_t best_rows;         /* prompt rows per batch worth using, by measurement; 0: unknown */
    uint32_t flags;             /* MNB_ROWS_* */
} mnb_rows;
typedef int (*mnb_rows_v1_fn)(mnb_device *,const mnb_segment_desc *,mnb_rows *);

/* Optional symbols mnb_bind_experts_v1 and mnb_expert_memory_v1. Bind
 * before upload. The peer device must outlive the segment. Only the suffix
 * [first, experts) of the two MXFP4 projections in the given block resides
 * on the peer. Report its allocations separately from segment_memory. */
typedef int (*mnb_bind_experts_v1_fn)(mnb_segment *,mnb_device *,int32_t block,uint32_t first);
typedef int (*mnb_expert_memory_v1_fn)(mnb_segment *,mnb_memory *);

/* Optional expert pools: a set of experts on another card, of any vendor.
 * A pool only sees host memory, so owner and helper may use different
 * libraries. One batch at a time: start, then finish. Slots count the
 * experts of a block in the order of `ids` when its matrices were loaded. */
typedef struct mnb_pool mnb_pool;
typedef struct mnb_pool_desc {
    size_t struct_size;
    uint32_t latent, expert_width, max_jobs;
    float relu_clamp;
} mnb_pool_desc;
typedef struct mnb_pool_job {uint32_t slot, row;} mnb_pool_job;
typedef struct mnb_pool_times {double in_ms, work_ms, out_ms;} mnb_pool_times; /* 0 when not measured */
typedef int (*mnb_pool_create_v1_fn)(mnb_device *,const mnb_pool_desc *,mnb_pool **);
typedef void (*mnb_pool_destroy_v1_fn)(mnb_pool *);
/* full: one of the two expert projections with all matrices. Call for up and down with the same ids. */
typedef int (*mnb_pool_tensor_v1_fn)(mnb_pool *,const mnb_tensor *full,const uint32_t *ids,uint32_t count);
/* latent [rows][latent] and jobs may be reused when start returns. */
typedef int (*mnb_pool_start_v1_fn)(mnb_pool *,int32_t block,const mnb_pool_job *jobs,uint32_t count,const float *latent);
/* products [count][latent], valid until the next start. */
typedef int (*mnb_pool_finish_v1_fn)(mnb_pool *,const float **products,mnb_pool_times *times);
typedef int (*mnb_pool_memory_v1_fn)(mnb_pool *,mnb_memory *);

/* The owner's side. slots[experts]: the slot of a local expert, or -1 for one
 * on a helper. Bind before upload. The segment calls start once per batch and
 * placed block with all ids [rows][used] and latent rows, then finish: it
 * returns the number of helper jobs, their numbers row * used + i, and
 * copies their products to `to`. Both return a negative number on failure. */
typedef struct mnb_helpers {
    void *context;
    int (*start)(void *,int32_t block,uint32_t rows,const int32_t *ids,const float *latent);
    int (*finish)(void *,int32_t *jobs,float *to);
} mnb_helpers;
typedef int (*mnb_place_experts_v1_fn)(mnb_segment *,int32_t block,const int32_t *slots,const mnb_helpers *);
/* Device time of the last decode per placed block, in ms, when MOENET_EXPERT_TIMES is set. */
typedef struct mnb_place_times {int32_t block; uint32_t rows; double send_ms, experts_ms, wait_ms;} mnb_place_times;
typedef int (*mnb_place_times_v1_fn)(mnb_segment *,mnb_place_times *,uint32_t count);

/* Optional: a border layer, one routed block shared by two machines. The second
 * one owns it: mixer, state, rollback, shared expert, sum, and the experts it
 * keeps. The first one holds other experts of the block. It sends the usual
 * residuals of its last block, the router's choice and its experts' products.
 *
 * The router and the experts read the residuals BEFORE the block's mixer
 * changes them, so the first machine needs no state for the block.
 *
 * First machine:
 *  bind    before upload. `block` follows the segment's last one. The segment
 *          then also takes these tensors of it: hc_moe_read.weight,
 *          ffn_pre_exp_norm.weight, ffn_gate_inp.weight, exp_probs_b.bias and
 *          ffn_latent_down.weight. The experts go into pools (mnb_pool_*).
 *  route   after a decode, with its rows. frame NULL: from that decode's exact
 *          result. Otherwise from these residuals [rows, E*S], for a frame that
 *          the second machine gets in a compressed form. Returns ids and weights
 *          [rows][used], ids ascending in every row, and the experts' inputs
 *          [rows][latent]. Changes no state. Not allowed after a rollback, reset
 *          or seek until the next decode.
 * Second machine:
 *  choice  before upload. The block does not run its router. Once per decode it
 *          calls the host, which fills ids and weights as route returns them. The
 *          backend refuses ids that are out of range or not ascending, and
 *          weights that are negative or not finite. A nonzero return fails the
 *          decode. The mixer may already have started, so the state is lost.
 *          mnb_segment_warm may run decodes of its own and then calls the host as
 *          well: any valid choice will do.
 *  The products of the first machine arrive through mnb_place_experts_v1.
 * One segment can be the second machine at its first block and the first one
 * behind its last block. */
typedef int (*mnb_border_bind_v1_fn)(mnb_segment *,int32_t block);
typedef int (*mnb_border_route_v1_fn)(mnb_segment *,uint32_t rows,const float *frame,int32_t *ids,float *weights,float *latent);
typedef int (*mnb_choice_fn)(void *context,int32_t block,uint32_t rows,int32_t *ids,float *weights);
typedef int (*mnb_border_choice_v1_fn)(mnb_segment *,int32_t block,mnb_choice_fn,void *context);

/* Optional mnb_expert_read_v2. A NULL sink enables collection after
 * backend warm-up. Otherwise call once after a synchronous decode. IDs
 * remain owned by the backend and are valid only within the callback.
 * Durations in ms are routed, main and their intersection. The last two
 * are -1 for serial execution. Intervals can include waits on the GPU.
 * All three are -1 if nothing was timed: with MNB_EXPERT_TIMING=0, or
 * where the backend has ids only. */
typedef int (*mnb_expert_sink_v2_fn)(void *,int32_t,uint32_t,uint32_t,const int32_t *,float,float,float);
typedef int (*mnb_expert_read_v2_fn)(mnb_segment *,mnb_expert_sink_v2_fn,void *);

/* ---- Checks -------------------------------------------------------------- */
/* Run one operation from given inputs, so that errors do not accumulate.
 * Mandatory for every path. in and out are [rows, width] as listed.
 *  LINEAR  the named weight: K -> N. For MXFP4 use index = expert.
 *  MIXER   normalised E -> E at position `end`; stores the rows' state for this
 *          layer only. Use on a segment that is reset afterwards.
 *  ROUTER  normalised E -> 2*experts_used: expert ids as floats in ascending
 *          order, then their weights (including expert_scale) in that order.
 *  FFN     dense: E -> E. Routed: [ffn input E, router input E] -> E. */
#define MNB_CHECK_LINEAR 1u
#define MNB_CHECK_MIXER  2u
#define MNB_CHECK_ROUTER 3u
#define MNB_CHECK_FFN    4u
/* Steps between the products, each from given inputs. Added after the freeze: the
 * host treats "unknown check" as "not provided", never as passed.
 *  CODES   any [rows, index] floats, index = K a multiple of 32 -> [K codes as floats,
 *          K/32 values d], bit for bit.
 *  LINEAR_CODES  like LINEAR, but from [K codes as floats, K/32 values d]. Q8_0 and
 *          MXFP4 weights only.
 *  ACT     any [rows, index] -> act of each value.
 *  NORM    the named weight (attn_norm, ffn_pre_exp_norm, ffn_norm, ffn_routed_norm,
 *          ssm_norm, indexer.k_norm, indexer.q_norm, each with ".weight"): the raw
 *          vector -> its norm, as rms, per-head rms (ssm_norm) or norm with bias.
 *  READ    hc_*_read.weight: [E*S] -> [E], without the norm after it.
 *  WRITE   hc_attn_mix.weight or hc_ffn_mix.weight: [residual E*S, update E] -> [E*S].
 *  CACHE   writes K, V and I ([2*head_dim + index_dim] per row, I after its norm) at
 *          positions index.., rounded to binary16. Output: the values read back.
 *          `end` does not change; use seek first and fill every position below end.
 *  SELECT  row t stands for position end + t. [iq index_heads*index_dim, unscaled
 *          indexer.proj output index_heads] -> [min(end+rows, index_top_k) chosen
 *          positions, ascending, as floats, unused ones -1]. Positions end..end+rows-1
 *          must be filled with CACHE too.
 *  SCORES  the same input -> [end+rows] scores, -infinity for positions after the row's.
 *  ATTEND  [Q heads*head_dim, chosen positions as SELECT returns them] -> the value
 *          sums [heads*head_dim], before attn_output.
 *  UPDATE  recurrent, from the state at `end`: [u, H V outputs of attn_gate, H of
 *          ssm_alpha, H R of ssm_beta] -> [rows, H V] inputs of attn_output, followed
 *          by the state M [H V D] after the last row. Stores state like MIXER. */
#define MNB_CHECK_CODES  5u
#define MNB_CHECK_LINEAR_CODES 6u
#define MNB_CHECK_ACT    7u
#define MNB_CHECK_NORM   8u
#define MNB_CHECK_READ   9u
#define MNB_CHECK_WRITE 10u
#define MNB_CHECK_CACHE 11u
#define MNB_CHECK_SELECT 12u
#define MNB_CHECK_SCORES 13u
#define MNB_CHECK_ATTEND 14u
#define MNB_CHECK_UPDATE 15u
typedef struct mnb_check_args {
    uint32_t struct_size;
    uint32_t op;                /* MNB_CHECK_* */
    int32_t block;
    uint32_t index;             /* expert for LINEAR on MXFP4, else 0 */
    const char *name;           /* LINEAR: tensor name, else NULL */
    uint32_t rows, reserved;
    const float *in;
    uint64_t in_count;
    float *out;
    uint64_t out_count;
} mnb_check_args;
MNB_EXPORT int mnb_segment_check(mnb_segment *segment, const mnb_check_args *args);

/* ---- The arithmetic -------------------------------------------------------
 * Names are the GGUF tensors. fl32 is binary32, round to nearest even. Sums
 * may be reordered and fused; everything marked EXACT must match bit for bit.
 *
 * linear(W, x), W of type Q8_0 or MXFP4, per block b of 32 inputs:
 *     amax = max|x|;  d = fl32(amax/127), or 0 if that is below 2^-126;
 *     r = d ? fl32(1/d) : 0                                               EXACT
 *     a[j] = int8(round_half_even(fl32(x[j]*r)))                          EXACT
 *     s[n,b] = sum_j code(W)[n,b,j] * a[j]              int32             EXACT
 *     y[n] = sum_b s[n,b] * (scale(W)[n,b] * d[b])      binary32 or better
 *   This needs correctly rounded division: check the compiler's default.
 *   One input scale per tensor or row is not allowed.
 * linear(W, x), W of type F32, F16 or BF16: y = W x in binary32 or better.
 *
 * rms(x,w)     = x / sqrt(mean(x^2) + rms_eps) * w
 * norm(x,w,b)  = (x - mean) / sqrt(mean((x - mean)^2) + norm_eps) * w + b
 * act(x)       = max(0, relu_clamp * tanh(x / relu_clamp))^2
 *
 * One block, X[e,s] the residual streams of a row:
 *   a = rms(X hc_attn_read, attn_norm)
 *   q = rms(X hc_moe_read, ffn_pre_exp_norm)       routed only, from the SAME X
 *   X[e,s] = sum_t hc_attn_mix[s,t] X[e,t] + hc_attn_write[s] * mixer(a)[e]
 *   if the block has a feed-forward part:
 *     f = rms(X hc_ffn_read, ffn_norm)
 *     X[e,s] = sum_t hc_ffn_mix[s,t] X[e,t] + hc_ffn_write[s] * ffn(f, q)[e]
 *
 * Dense:   linear(ffn_down, act(linear(ffn_up, f)))
 * Routed:  p = sigmoid(linear(ffn_gate_inp, q))
 *          rank by p + exp_probs_b.bias, or by the raw gate logit plus that
 *          bias with MNB_PART_LOGIT_ROUTER_V1. Select experts_used, ties to
 *          lowest id. Weights in both cases use the original unbiased p.
 *          w = p[ids] / max(sum p[ids], 2^-14) * expert_scale
 *          l = linear(ffn_latent_down, q)
 *          z = sum_i w[i] * linear(ffn_down_exps[i], act(linear(ffn_up_exps[i], l)))
 *          out = linear(ffn_down_shexp, act(linear(ffn_up_shexp, f)))
 *              + linear(ffn_latent_up, rms(z, ffn_routed_norm))
 *
 * Attention (no rotary embedding), row at position p:
 *   Q = attn_q x [heads, head_dim];  K = attn_k x;  V = attn_v x
 *   I = norm(indexer.attn_k x, indexer.k_norm.weight, .bias)
 *   K, V and I are cached rounded to binary16 (half even) and read from the cache.
 *   iq = indexer.attn_q_b norm(x, indexer.q_norm.weight, .bias) [index_heads, index_dim]
 *   iw = indexer.proj x / sqrt(index_heads * index_dim)
 *   score[c] = sum_h iw[h] * max(0, iq[h] . I[c])   for every c <= p
 *   C = all c <= p if p < index_top_k, else the index_top_k largest scores,
 *       ties: lowest position
 *   out = attn_output concat_h sum_{c in C} softmax(Q[h] . K[c] / sqrt(head_dim)) V[c]
 *
 * Recurrent, H heads, with R update steps per row:
 *   u = [attn_q x (H D) | attn_k x (H D R) | attn_v x (H V R)]
 *   m[c] = silu(sum_{i<C} ssm_conv1d[c,i] u_{p-C+1+i}[c]); rows before 0 are zero
 *   q[h] = m[h D ..], k[r,h] = m[H D (1 + r) + h D ..],
 *   v[r,h] = m[H D (1 + R) + r H V + h V ..]
 *   q and k are each divided by sqrt(sum of squares + 1e-6)
 *   beta[r,h] = sigmoid(ssm_beta x)[r H + h]
 *   g[h] = softplus(ssm_alpha x + ssm_dt.bias) * ssm_a; if decay_min < 0:
 *          clamped to [decay_min, 0]
 *   M[h] [V, D] *= exp(g[h]);  then for r = 0..R-1:
 *       M[h] += beta[r,h] * (v[r,h] - M[h] k[r,h]) k[r,h]^T
 *   o[h] = M[h] q[h] / sqrt(D)
 *   out = attn_output (ssm_norm * rmsnorm over each head's V values of
 *                      (o * silu(attn_gate x)), with rms_eps)
 */
#ifdef __cplusplus
}
#endif
#endif
