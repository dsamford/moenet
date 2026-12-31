#pragma once
// What decode.cpp and mtp.hpp need from the models a coordinator runs besides the target's last blocks:
// the blocks before the chain, and the draft model (MTP). coordinator-llama.hpp implements both with
// llama.cpp. A native backend implements the same functions. Everything about a request (order,
// pipelining, drafting policy, checks, timing) stays in decode.cpp and mtp.hpp.
//
// Rules
//  - One sequence. Positions are consecutive from 0; end() is the next free one.
//  - A failed call throws. An implementation never falls back to another one.
//  - Pointers are host memory, valid during the call only except where noted.
#include <cstddef>
#include <cstdint>
#include <ostream>

namespace moenet_native {

struct SequenceState {
    virtual ~SequenceState()=default;
    virtual int end() const=0;
    virtual void clear()=0;
    // Forget position pos and all later ones. False if the state cannot go back that far.
    virtual bool trim(int pos)=0;
    // Warm-up only: act as if `count` positions existed. Follows one batch of `tile` rows at position 0.
    virtual bool seed(int count,int tile)=0;
    virtual size_t cache_bytes() const=0;
    virtual size_t compute_bytes() const {return 0;}
};

// The target's blocks before the chain.
struct FirstBlocks : SequenceState {
    // streams [rows][stream_width]: the state after the last of these blocks.
    virtual void run(const int32_t *tokens,int pos,int rows,float *streams)=0;
    // Sending ahead: between these calls run() may also start at an earlier position within the
    // unconfirmed batches. first, last: begin and end of the latest batch so far.
    virtual void begin_ahead(int first,int last)=0;
    virtual void end_ahead()=0;
};

// The draft model. h: the state [hidden_width] a row continues from.
struct DraftModel : SequenceState {
    struct Guess {
        int32_t token; // best score; the lowest token among equal ones
        int gap;       // to the second best, in 1/1000, at most 100000
    };
    // Confirmed rows. first is the state for row 0, rest [rows-1][hidden_width] those for the others.
    // wait=false may return early. Then rest stays valid until finish(), tokens and first don't.
    virtual void commit(const int32_t *tokens,const float *first,const float *rest,int pos,int rows,bool wait)=0;
    virtual void finish()=0;
    // One unconfirmed row, dropped later with trim().
    virtual Guess guess(int32_t token,int pos,const float *h)=0;
    // The model's own state after the latest guess, for the next one.
    virtual void state(float *h)=0;
    virtual size_t weight_bytes() const=0;
    virtual int most_rows() const=0;       // computed together in a commit
    virtual const char *kernels() const=0; // reported as draftKernels
    virtual void start_request() {}        // resets counters; clear() resets the state
    virtual void evidence(std::ostream &,int) const {} // after `committed` rows, for the result line
};

} // namespace moenet_native
