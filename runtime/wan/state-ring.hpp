#pragma once
// Rollback across several batches. llama.cpp keeps rollback data for its latest
// batch only, so save the recurrent state after each short batch. Attention rows
// are addressed by position and need no copy.
#include "llama.h"
#include "platform.hpp"
#include <deque>
#include <stdexcept>

extern "C" MOENET_IMPORT bool moenet_state_save(llama_context *,int);
extern "C" MOENET_IMPORT bool moenet_state_load(llama_context *,int);

namespace moenet_native {
constexpr int ahead_batches=4;              // unconfirmed batches during generation
constexpr int state_slots=ahead_batches-1;  // the latest batch rolls back by itself
constexpr int ahead_rows=8;                 // longer batches are prompt batches and never rolled back into

struct StateRing {
    struct Mark {int begin,end,slot;};
    std::deque<Mark> marks;
    int begin=0,end=0; // latest batch

    static void check(bool ok,const char *what) {if(!ok) throw std::runtime_error(what);}
    // Allocates the copies, so that a lack of memory shows at start-up.
    static void reserve(llama_context *ctx) {
        for(int i=0;i<state_slots;++i) check(moenet_state_save(ctx,i),"cannot reserve rollback states");
    }
    void restart(int first,int last) {marks.clear();begin=first;end=last;}
    bool reaches(int pos) const {
        if(pos==end || (pos>begin && pos<end)) return true;
        for(const auto &m:marks) if(pos>m.begin && pos<=m.end) return true;
        return false;
    }
    // Leaves the context ready for a batch at pos.
    void prepare(llama_context *ctx,int pos) {
        check(end>0 && reaches(pos),"position outside the retained batches");
        const auto memory=llama_get_memory(ctx);
        if(pos==end) {
            if(end-begin>=ahead_rows) marks.clear();
            else {
                int slot=int(marks.size());
                if(slot==state_slots) {slot=marks.front().slot;marks.pop_front();}
                else for(int i=0;i<state_slots;++i) {
                    bool used=false;
                    for(const auto &m:marks) used|=m.slot==i;
                    if(!used) {slot=i;break;}
                }
                check(moenet_state_save(ctx,slot),"cannot save rollback state");
                marks.push_back({begin,end,slot});
            }
            return;
        }
        if(pos<=begin) {
            while(pos<=marks.back().begin) marks.pop_back();
            check(moenet_state_load(ctx,marks.back().slot),"cannot load rollback state");
            marks.pop_back();
        }
        check(llama_memory_seq_rm(memory,0,pos,-1) && llama_memory_seq_pos_max(memory,0)==pos-1,"rollback across batches failed");
    }
    void decoded(int pos,int rows) {begin=pos;end=pos+rows;}
};
} // namespace moenet_native
