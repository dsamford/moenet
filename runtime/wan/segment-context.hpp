#pragma once

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

namespace moenet_native {
// A different DLL and executable pair is built for each geometry.
#ifdef MOENET_FLASH
constexpr int hidden_width=5632, trunk_blocks=52;
// b13735 split_equal keeps rollback + 1 tokens together and requires
// n_ubatch > that tail. n_ubatch is clamped to n_batch. This is internal
// target capacity only, independent of the wire tile and the MTP graph.
constexpr uint32_t flash_target_capacity(uint32_t rows,uint32_t rollback) {
    return rollback && rows<rollback+2 ? rollback+2 : rows;
}
static_assert(flash_target_capacity(8,7)==9 && flash_target_capacity(8,3)==8 &&
              flash_target_capacity(16,7)==16 && flash_target_capacity(8,0)==8);
// The separate MTP graph materializes FP32 scores for 32 heads. Bound
// that one tensor at 256 MiB without changing target or transport tiles.
constexpr uint32_t flash_mtp_rows(uint32_t context,uint32_t rows) {
    while(rows>1 && uint64_t(context)*32*rows*sizeof(float)>(256ull<<20)) rows/=2;
    return rows;
}
static_assert(flash_mtp_rows(1<<20,8)==2 && flash_mtp_rows(1<<19,16)==4 &&
              flash_mtp_rows(1<<14,16)==16);
// Prefix seeding follows a complete logical prefill tile. Physical context
// capacity can be larger (rollback targets) or smaller (MTP microbatches).
constexpr bool flash_seed_tile(uint32_t context,uint32_t tile,uint32_t rollback,uint32_t ubatch) {
    if(tile!=8 && tile!=16) return false;
    return rollback ? (rollback==3 || rollback==7) && ubatch==flash_target_capacity(tile,rollback)
                    : ubatch==flash_mtp_rows(context,tile);
}
#else
constexpr int hidden_width=3072, trunk_blocks=40;
#endif
constexpr int tail_first=trunk_blocks-2, stream_width=3*hidden_width;
constexpr uint32_t normalized_reply = 2; // RDG3 flags, independent of tile and rollback
constexpr uint32_t cross_batch = 4; // RDG3 flag: rollback may reach back over several batches
constexpr int spine_without_tail = -2; // distinct from the complete file selector -1
constexpr bool tail_tensor(std::string_view name) {
#ifdef MOENET_FLASH
    return name.substr(0,7)=="blk.50." || name.substr(0,7)=="blk.51." ||
#else
    return name.substr(0,7)=="blk.38." || name.substr(0,7)=="blk.39." ||
#endif
           name=="hc_head_read.weight" || name=="output_norm.weight";
}
inline bool return_head() {
    const char *value=std::getenv("MOENET_RETURN_HEAD");
    if(!value) return false;
    if(std::string_view(value)!="1") throw std::runtime_error("invalid MOENET_RETURN_HEAD");
    return true;
}

// Negotiated: the coordinator may send batches before earlier replies are back.
inline bool send_ahead() {
    const char *value=std::getenv("MOENET_SEND_AHEAD");
    if(!value) return false;
    if(std::string_view(value)!="1") throw std::runtime_error("invalid MOENET_SEND_AHEAD");
    return true;
}

constexpr int min_context = 4096;
constexpr int max_context = 1 << 20;
constexpr int max_prompt_bytes = 16 << 20;

// Only 16-row frames can be joined by a native worker. A 1024-row join
// needs room for another 1024 rows in transit. Keep 8-row and CPU windows
// at their original 128 and 16 frames, respectively.
constexpr int pipeline_limit(int rows) {
    return rows==8 || rows==16 ? 128 : rows==64 ? 16 : 0;
}
inline int pipeline_depth(const char *value,int rows) {
    if(!value) return 1;
    const std::string_view digits(value);
    const char *end=value+digits.size();
    int depth=0;
    const auto parsed=std::from_chars(value,end,depth);
    if(parsed.ec!=std::errc{} || parsed.ptr!=end || value[0]=='0' ||
       depth<1 || depth>pipeline_limit(rows))
        // Also identifies a capable decoder executable before model load.
        throw std::runtime_error("Invalid MOENET_PIPELINE (MOENET_PREFILL_WINDOW_2048)");
    return depth;
}

// Prompt rows that the coordinator's own blocks, last blocks and draft model compute together.
// The chain still carries frames of `frame` rows, and later batches are not affected.
constexpr int max_coordinator_rows=256;
inline int coordinator_rows(int frame,int depth) {
    const char *value=std::getenv("MOENET_COORDINATOR_ROWS");
    if(!value) return frame;
    const std::string_view digits(value);
    const int rows=digits=="64" ? 64 : digits=="128" ? 128 : digits=="256" ? 256 : 0;
    if(!rows || frame!=16) throw std::runtime_error("MOENET_COORDINATOR_ROWS must be 64, 128 or 256 with 16-row frames");
#ifdef MOENET_FLASH
    const char *device=std::getenv("MOENET_STRICT_GPU");
    if(!device || std::string_view(device).substr(0,4)!="CUDA")
        throw std::runtime_error("wide Flash prefill requires a CUDA coordinator");
#endif
    if(depth<rows/frame) throw std::runtime_error("MOENET_COORDINATOR_ROWS is larger than the prefill window");
    return rows;
}

// The prefix counts positions including the long prefill tile. Reserve space
// for all verification shapes and rollback, independent of the requested cap.
constexpr int warm_threshold=2048;
constexpr int warm_reserve=16;
constexpr int gpu_max_drafts=7;
constexpr int deep_warm_reserve=40; // first rollback, then commits of 8 through 1
inline int gpu_drafts() {
    const char *value=std::getenv("MOENET_GPU_DRAFTS");
    if(!value) return 3;
    if(std::string_view(value)!="7") throw std::runtime_error("invalid MOENET_GPU_DRAFTS");
    return gpu_max_drafts;
}

inline int warm_prefix(int capacity) {
    const char *value=std::getenv("MOENET_WARM_PREFIX");
    if(!value) return 0;
    const std::string_view digits(value);
    if(digits=="0") return 0;
    int n=0;
    const char *end=value+digits.size();
    auto parsed=std::from_chars(value,end,n);
    if(parsed.ec!=std::errc{} || parsed.ptr!=end || value[0]=='0' ||
       n<=warm_threshold || n>capacity-(gpu_drafts()==gpu_max_drafts?deep_warm_reserve:warm_reserve))
        throw std::runtime_error("invalid MOENET_WARM_PREFIX");
    return n;
}

// The coordinator starts every prompt at zero. Only a negotiated startup
// sequence may leave a gap, after the initial tile and never mid-request.
constexpr bool warm_seed(int prefix,uint32_t last,uint32_t seq,int previous_end,int previous_rows,int pos,int rows,int tile) {
    return prefix>warm_threshold && last==1 && seq==2 && previous_end==tile &&
           previous_rows==tile && rows==tile && pos==prefix-tile;
}

// V4 stores seven routed blocks per file. Dense blocks belong to the
// preceding route. 38 is an exclusive sentinel, never a worker block.
#ifdef MOENET_FLASH
constexpr int routed[] = {3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,
                          27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49,50};
constexpr int route_count=36, per_shard=1;
#else
constexpr int routed[] = {3,4,5,7,8,9,10, 12,13,14,15,17,18,19,
                          20,22,23,24,25,27,28, 29,30,32,33,34,36,37, 38};
constexpr int route_count=28, per_shard=7;
#endif
static_assert(routed[route_count]==tail_first);
struct Slice {
    int begin,end; // half-open indices in routed[]
    constexpr int first() const {return routed[begin];}
    constexpr int last() const {return routed[end]-1;}
    constexpr int shard() const {return begin/per_shard;}
    constexpr int limit() const {return (shard()+1)*per_shard;}
    constexpr int files() const {return (end-1)/per_shard-shard()+1;}
    constexpr bool whole_files() const {return begin%per_shard==0 && end%per_shard==0;}
    constexpr bool one_shard() const {
        return begin>=0 && begin<end && end<=route_count && end<=limit();
    }
    constexpr Slice front() const {return {begin,end<limit()?end:limit()};}
};
#ifdef MOENET_FLASH
static_assert(Slice{0,36}.last()==49 && Slice{17,18}.first()==25);
#else
static_assert(Slice{0,7}.last()==11 && Slice{14,17}.last()==23 && Slice{17,21}.first()==24);
#endif

// One GGUF per routed layer instead of the four V4 files.
inline bool layer_files() {
    const char *value=std::getenv("MOENET_LAYER_FILES");
    if(!value) return false;
    if(std::string_view(value)!="1") throw std::runtime_error("invalid MOENET_LAYER_FILES");
    return true;
}

inline Slice parse_slice(std::string_view blocks) {
    int begin=-1,end=0;
    const char *p=blocks.data(),*stop=p+blocks.size();
    while(p<stop) {
        int block=0;
        const auto parsed=std::from_chars(p,stop,block);
        if(parsed.ec!=std::errc{} || *p=='0') throw std::runtime_error("invalid block ID");
        if(begin<0) {
            while(end<route_count && routed[end]!=block) ++end;
            begin=end;
        }
        if(end>=route_count || routed[end]!=block)
            throw std::runtime_error("expected consecutive routed blocks in model order");
        ++end;
        p=parsed.ptr;
        if(p==stop) break;
        if(*p++!=',' || p==stop) throw std::runtime_error("invalid block list");
    }
    if(begin<0) throw std::runtime_error("empty block list");
    return {begin,end};
}

inline int context_size() {
    const char *value = std::getenv("MOENET_CONTEXT");
    if (!value) return min_context;
    const std::string_view digits(value);
    int n = 0;
    const char *end = value + digits.size();
    auto parsed = std::from_chars(value, end, n, 10);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value[0] == '0' ||
        n < min_context || n > max_context || (n & (n - 1)))
        throw std::runtime_error("MOENET_CONTEXT must be a power of two from 4096 to 1048576");
    return n;
}

// Keep the little-endian 16-byte ABI. MSG2 has a 26-bit position and
// six bits for rows minus one. MSG1 is mandatory below position 65536.
constexpr uint32_t msg1 = 0x3147534d;
constexpr uint32_t msg2 = 0x3247534d;
constexpr int wide_position = 1 << 16;

constexpr bool valid_window(int pos, int rows, int capacity) {
    return rows >= 1 && rows <= 64 && pos >= 0 && pos <= capacity - rows;
}
constexpr uint32_t magic(int pos) {
    return pos < wide_position ? msg1 : msg2;
}
constexpr uint32_t encode_window(int pos, int rows) {
    return pos < wide_position ? (uint32_t(pos) << 16) | uint32_t(rows)
                               : (uint32_t(pos) << 6) | uint32_t(rows - 1);
}
constexpr bool decode_window(uint32_t type, uint32_t packed, int capacity, int &pos, int &rows) {
    pos = int(packed >> (type == msg1 ? 16 : 6));
    rows = type == msg1 ? int(packed & 0xffffu) : int(packed & 63u) + 1;
    return magic(pos) == type && valid_window(pos, rows, capacity);
}

static_assert(encode_window(65535, 64) == 0xffff0040u);
static_assert(encode_window(65536, 1) == 0x00400000u);
static_assert(encode_window(max_context - 1, 1) == 0x03ffffc0u);
} // namespace moenet_native
