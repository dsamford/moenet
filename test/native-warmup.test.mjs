import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {coordinatorRows} from '../runtime/wan/context.mjs';

const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
const source=name=>readFileSync(join(include,name),'utf8');
const decode=source('decode.cpp');
const worker=source('segment.cpp');
const bridge=source('segment-bridge.inc');

test('warm-up and a resident request have separate counters, positions and MTP state',()=>{
  const request=decode.slice(decode.indexOf('    void run(int k,'),decode.indexOf('    // The first batches enter'));
  assert.match(request,/head->reset\(\);/);
  assert.match(request,/llama_memory_clear\(memory,true\);\s+if\(split\) split->reset\(\);/);
  assert.match(request,/request did not start with empty memory/);
  assert.match(request,/cap<=4096/);
  assert.match(worker,/if\(pos==0\) \{\s+llama_memory_clear\(memory,true\);/);
  assert.match(worker,/if\(seed\) require\(moenet_seed_prefix/);
  assert.match(bridge,/mem->clear\(true\)[\s\S]*?mem->init_batch\(allocator,chunk,false\)[\s\S]*?batch->apply\(\)/);
  const metadata=bridge.slice(bridge.indexOf('bool moenet_seed_prefix'),bridge.indexOf('namespace {'));
  assert.doesNotMatch(metadata,/llama_decode\(|llama_process\(/);
  for(const key of ['warmupPrefix','warmupBatches','draftMs','targetMs','commitMs'])
    assert.ok(decode.includes('\\"'+key+'\\":'));
});

function compileAndRun(t,cpp) {
  const win=process.platform==='win32',compiler=process.env.CXX||(win?'cl.exe':'c++');
  const version=spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true});
  if(version.error?.code==='ENOENT') return t.skip('Needs a C++17 compiler on PATH');
  const dir=mkdtempSync(join(tmpdir(),'moenet-warm-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  writeFileSync(join(dir,'test.cpp'),cpp);
  const exe=join(dir,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  for(const [bin,args] of [[compiler,flags],[exe,[]]]) {
    const r=spawnSync(bin,args,{cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000});
    assert.ifError(r.error);
    assert.equal(r.status,0,r.stdout+r.stderr);
  }
}

// Run the decoder's actual context setup with a minimal llama.cpp stand-in.
// b13735 clamps n_ubatch to n_batch before checking the recurrent tail.
test('Flash reserves rollback capacity on both targets without widening wire or MTP rows',t=>{
  const models=source('coordinator-llama.hpp');
  const setup=decode.slice(decode.indexOf('const bool cuda=strict &&'),decode.indexOf('Engine engine{ctx.get()'));
  const draft=models.slice(models.indexOf('cp.ctx_type=LLAMA_CONTEXT_TYPE_MTP;'),models.indexOf('cp.ctx_other=target;'));
  compileAndRun(t,`
#define MOENET_FLASH 1
#include "segment-context.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <memory>
using namespace moenet_native;
constexpr int LLAMA_CONTEXT_TYPE_MTP=1;
struct Params {uint32_t n_ctx,n_batch,n_ubatch,n_rs_seq; int ctx_type=0;};
struct llama_context {
    Params p;
    explicit llama_context(Params cp):p(cp) {
        p.n_ubatch=std::min(p.n_batch,p.n_ubatch);
        assert(!p.n_rs_seq || p.n_ubatch>p.n_rs_seq+1);
    }
};
llama_context *llama_init_from_model(int*,Params cp) {return new llama_context(cp);}
void llama_free(llama_context *c) {delete c;}
uint32_t llama_n_ubatch(llama_context *c) {return c->p.n_ubatch;}
uint32_t llama_n_ctx(llama_context *c) {return c->p.n_ctx;}
int llama_model_get_vocab(int*) {return 0;}
void require(bool ok,const char *msg) {if(!ok) throw std::runtime_error(msg);}
struct LlamaFirst {
    llama_context target;
    LlamaFirst(int*,Params cp):target(cp) {}
};
struct Split {
    std::unique_ptr<LlamaFirst> first;
    Split(std::unique_ptr<LlamaFirst> blocks,int,int,int):first(std::move(blocks)) {}
};
struct LlamaDraft {
    Params params;
    LlamaDraft(const char*,llama_context*,int,Params cp) {
        ${draft}
        params=cp;
    }
};
struct Mtp {
    bool overlap=false;
    std::unique_ptr<LlamaDraft> model;
    Mtp(std::unique_ptr<LlamaDraft> draft,int):model(std::move(draft)) {}
};
int main() {
    const char *argv[4]={};
    std::unique_ptr<int> model;
    const int mp=0;
    for(uint32_t context=min_context;context<=max_context;context*=2)
    for(uint32_t tile:{8u,16u}) for(uint32_t rollback:{0u,3u,7u}) {
        if(tile==16 && context>max_context/2) continue;
        for(uint32_t local:{tile,64u,128u,256u}) {
        const int wide=int(local);
        if(wide!=tile && (tile!=16 || !rollback)) continue;
        const char *strict=wide==tile?"Vulkan0":"CUDA0";
        Params cp{context,local,local,rollback};
        const int argc=rollback?4:3,depth=rollback?16:1;
        ${setup}
        assert(cp.n_batch==wide && cp.n_ubatch==wide && cp.n_rs_seq==rollback);
        const auto check=[&](const Params &p) {
            const uint32_t expected=tile==8 && rollback==7?9:tile;
            assert(p.n_batch==std::max(local,expected) && p.n_ubatch==expected && p.n_rs_seq==rollback);
        };
        check(ctx->p);
        if(!rollback) {assert(!split && !head); continue;}
        assert(split && head);
        check(split->first->target.p);
        assert(flash_seed_tile(context,tile,rollback,ctx->p.n_ubatch));
        assert(!flash_seed_tile(context,tile,rollback,ctx->p.n_ubatch-1));
        const auto &p=head->model->params;
        const uint32_t expected=std::min(local,(1u<<21)/context); // 256 MiB / 32 heads / FP32
        assert(p.n_ubatch==expected && p.n_batch==wide && p.n_rs_seq==0);
        if(wide==tile) {
            assert(flash_seed_tile(context,tile,0,p.n_ubatch));
            assert(!flash_seed_tile(context,tile,0,p.n_ubatch+1));
        }
        }
    }
}
`);
});

// Run the real split, warm-up, submit/collect and end-marker code with a
// loopback pipe and tiny stand-ins for llama contexts. No GPU or model.
test('Flash warms locally and each drained resident request starts again at sequence 1',t=>{
  const split=decode.slice(decode.indexOf('    Split(std::unique_ptr<moenet_native::FirstBlocks>'),decode.indexOf('struct Engine {'));
  const models=source('coordinator-llama.hpp'),begin=models.indexOf('    llama_memory_t memory() const');
  const first=models.slice(begin,models.indexOf('\n};\n',begin)+4);
  const engine=decode.slice(decode.indexOf('    void decode(tokens &'),decode.indexOf('    llama_token best('));
  const frames=bridge.slice(bridge.indexOf('extern "C" MOENET_EXPORT void moenet_submit'),bridge.indexOf('bool moenet_worker()'));
  // Use C++ linkage for the error test. MSVC /EHsc treats extern C as
  // non-throwing and the stand-in fail throws instead of exiting.
  const marker=bridge.slice(bridge.indexOf('void moenet_flash_end_request'),bridge.indexOf('#endif',bridge.indexOf('void moenet_flash_end_request')));
  compileAndRun(t,`
#define MOENET_FLASH 1
#define MOENET_EXPORT
#include "segment-context.hpp"
#include "coordinator.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>
using namespace moenet_native;
using Clock=std::chrono::steady_clock;
using llama_token=int;
using tokens=std::vector<int>;
double ms(Clock::time_point) {return 0;}
void fail(const char *s) {throw std::runtime_error(s);}
void require(bool ok,const char *s) {if(!ok) fail(s);}
struct Sent {uint32_t header[4];};
std::deque<Sent> sent;
bool normalized=true,chain=true,coordinator=true;
int phase=0,position=0;
float *source_rows=nullptr,*result_rows=nullptr;
struct Link {
    std::mutex mutex;
    unsigned seq=0;
    int writes=0,ends=0;
    void transfer(void *data,int n,bool write) {
        if(write) {
            ++writes;
            if(n==16 && !std::memcmp(data,"FLE1",4)) {
                const char expected[16]={'F','L','E','1'};
                assert(!std::memcmp(data,expected,16));
                ++ends;
            } else if(n==16) assert(static_cast<uint32_t*>(data)[1]==seq);
        } else if(n==16) std::memcpy(data,sent.front().header,16);
        else std::fill_n(static_cast<float*>(data),n/4,2.f);
    }
} pipe_link;
Link &coordinator_link() {return pipe_link;}
size_t window_bytes(int,int n) {return size_t(n)*stream_width*sizeof(float);}
${frames}
${marker}
namespace moenet_native {struct {void batch(const char*,int,int,bool) {}} shader_log;}
struct Context {int end=0,rollback=0,seeds=0;};
using llama_memory_t=Context*;
struct llama_batch {int n_tokens; int *token; int8_t *logits;};
bool moenet_returns_head() {return true;}
uint32_t llama_n_ubatch(Context*) {return 16;}
void moenet_phase(int p) {phase=p;}
void moenet_batch(int pos,int,float *src,float *dst) {position=pos; source_rows=src; result_rows=dst;}
bool moenet_captured() {source_rows=result_rows=nullptr; return true;}
void llama_set_embeddings_nextn(Context*,bool,bool) {}
void llama_synchronize(Context*) {}
Context *llama_get_memory(Context *c) {return c;}
void llama_memory_clear(Context *c,bool all) {assert(all); c->end=0;}
int llama_memory_seq_pos_max(Context *c,int) {return c->end-1;}
bool llama_memory_seq_rm(Context *c,int,int pos,int) {
    assert(c->end-pos==3); c->end=pos; ++c->rollback; return true;
}
bool moenet_seed_prefix_rows(Context *c,int at,int tile) {
    assert((tile==8 || tile==16 || tile==64) && c->end==tile && at>=1984); c->end=at; ++c->seeds; return true;
}
std::vector<int> widths;
int llama_decode(Context *c,llama_batch batch) {
    assert(c->end==position);
    c->end+=batch.n_tokens;
    if(phase==1) {
        assert(!source_rows && result_rows);
        std::fill_n(result_rows,batch.n_tokens*stream_width,3.f);
    } else {
        assert(phase==2 && source_rows && !result_rows);
        // A normalized reply has no other GPU arithmetic in its microbatch.
        for(int i=15;i<batch.n_tokens;i+=16) assert(batch.logits[i]);
        assert(batch.logits[batch.n_tokens-1]);
        for(int i=0;i<batch.n_tokens*hidden_width;++i) assert(source_rows[i]==(pipe_link.seq?2.f:1.f));
        widths.push_back(batch.n_tokens);
    }
    return 0;
}
size_t moenet_cache_bytes(Context*) {return 0;}
size_t moenet_compute_bytes(Context*) {return 0;}
struct Draft {
    Context *ctx;
    int end() const {return ctx->end;}
    bool seed(int at,int tile) {return moenet_seed_prefix_rows(ctx,at,tile);}
};
struct Head {
    std::unique_ptr<Context> ctx=std::make_unique<Context>();
    std::unique_ptr<Draft> model=std::make_unique<Draft>(Draft{ctx.get()});
    std::vector<int> commits;
    std::vector<float> carry=std::vector<float>(1);
    void reset() {ctx->end=0; carry[0]=0;}
    void drain() {}
    void commit(Context*,const tokens&,int pos,int count) {
        assert(ctx->end==pos); ctx->end+=count; commits.push_back(count); carry[0]=42;
    }
    void predict(int,int pos,int,bool,void*,int) {assert(ctx->end==pos);}
};
struct LlamaFirst final : FirstBlocks {
    std::unique_ptr<Context> ctx=std::make_unique<Context>();
    bool ahead=false;
    struct {void prepare(Context*,int) {assert(false);} void decoded(int,int) {assert(false);} void restart(int,int) {assert(false);}} ring;
${first}
struct Split {
    struct Pending {int pos,rows; bool stale=false;};
    std::unique_ptr<FirstBlocks> first;
    int depth,frame,frames=0,batches=0;
    std::deque<Pending> pending;
    std::vector<float> streams;
    double head_ms=0,submit_ms=0,wait_ms=0,tail_ms=0;
    bool ahead=false;
${split}
struct Engine {
    Context *ctx;
    Head *head;
    Split *split;
    int rows=0;
    bool audit=false;
${engine}
};
int main() {
    for(int tile:{8,16}) for(int prefix:{0,2048+tile,16384,1000000}) {
        if(tile==16 && prefix==1000000) continue;
        auto blocks=std::make_unique<LlamaFirst>();
        Context *before=blocks->ctx.get();
        Head head; Split split(std::move(blocks),2,tile,tile); Context target;
        Engine e{&target,&head,&split};
        widths.clear();
        const int writes=pipe_link.writes;
        e.warm(tile,prefix);
        std::vector<int> rows={tile,4,4,3,2,1},commits={tile,1,4,3,2,1};
        if(prefix) { rows.insert(rows.begin(),tile); commits.insert(commits.begin(),tile); }
        assert(widths==rows && head.commits==commits);
        assert(target.rollback==1 && before->rollback==1);
        for(auto *c:{&target,head.ctx.get(),before}) assert(!c->end && c->seeds==int(prefix!=0));
        assert(head.carry[0]==0 && split.pending.empty() && !split.batches);
        assert(pipe_link.writes==writes && pipe_link.seq==0);
        for(int i=0;i<2;++i) {
            split.reset(); llama_memory_clear(&target,true);
            tokens xs(tile,1);
            split.submit(xs,0);
            assert(pipe_link.seq==1);
            moenet_phase(2);
            try {moenet_flash_end_request(); assert(false);} catch(const std::runtime_error&) {}
            assert(pipe_link.seq==1 && sent.size()==1);
            e.finish(xs,false,0);
            assert(sent.empty() && split.pending.empty());
            moenet_flash_end_request();
            assert(!pipe_link.seq && pipe_link.writes==writes+3*(i+1));
        }
    }
    assert(pipe_link.ends==14); // two drained requests for each of seven supported shapes
    // The split stores only headers and positions. Fill the whole prompt
    // window before consuming the first reply, then drain in order.
    for(int tile:{8,16}) {
        Split split(std::make_unique<LlamaFirst>(),pipeline_depth("128",tile),tile,tile);
        const int window=tile*128;
        tokens xs(tile,1);
        for(int i=0;i<window;i+=tile) split.submit(xs,i);
        assert(split.pending.size()==size_t(split.depth) && sent.size()==split.pending.size());
        try {split.submit(xs,window); assert(false);} catch(const std::runtime_error&) {}
        for(int i=0;i<window;i+=tile) {
            split.collect(i,tile);
            assert(moenet_captured());
        }
        assert(sent.empty() && split.pending.empty() && split.batches==split.depth);
        moenet_flash_end_request();
    }
    // Four frames per coordinator batch. The window still counts frames, and a last short batch
    // leaves only the frames it needs. The local warm-up sends nothing.
    {
        auto blocks=std::make_unique<LlamaFirst>();
        Context target,*before=blocks->ctx.get();
        Head head; Split split(std::move(blocks),12,16,64);
        Engine e{&target,&head,&split}; e.rows=64; e.audit=true;
        const int writes=pipe_link.writes;
        for(int prefix:{0,2056}) {
            widths.clear(); head.commits.clear();
            e.warm_wide(prefix);
            assert(widths==std::vector<int>(prefix?2:1,64) && head.commits==widths && pipe_link.writes==writes);
            assert(target.end==(prefix?prefix:64) && before->end==target.end);
        }
        split.reset(); target.end=0;
        tokens xs(64,1),tail(24,1);
        for(int i=0;i<128;i+=64) split.submit(xs,i);
        assert(sent.size()==8 && split.frames==8);
        split.submit(tail,128);
        assert(sent.size()==10 && split.frames==10 && split.pending.size()==3);
        try {split.submit(xs,152); assert(false);} catch(const std::runtime_error&) {}
        for(int i=0;i<128;i+=64) e.finish(xs,false,i);
        e.finish(tail,false,128);
        assert(sent.empty() && !split.frames && split.batches==10 && target.end==152);
        moenet_flash_end_request();
    }
}
`);
});

test('native prefill depth uses logical GPU rows and retains the CPU tile limit',t=>{
  compileAndRun(t,`
#include "segment-context.hpp"
#include <cassert>
#include <string>
using namespace moenet_native;
int main() {
    for(int tile:{8,16,64}) {
        const int limit=tile==64?16:128;
        assert(pipeline_limit(tile)==limit);
        assert(pipeline_depth(nullptr,tile)==1);
        for(int n=1;n<=limit;++n)
            assert(pipeline_depth(std::to_string(n).c_str(),tile)==n);
        for(const char *bad:{"","0","01","-1","1 "," 2","1e2","9999999999999999"}) {
            try {pipeline_depth(bad,tile); assert(false);} catch(const std::runtime_error&) {}
        }
        try {pipeline_depth(std::to_string(limit+1).c_str(),tile); assert(false);}
        catch(const std::runtime_error&) {}
    }
}
`);
});

// Execute the production warm-up function with lightweight stand-ins for
// the three contexts. Exercise batch boundaries without a model or driver.
test('native warm-up uses all verification widths, rolls back and seeds only the second frame',t=>{
  const warm=decode.slice(decode.indexOf('    void warm('),decode.indexOf('    llama_token best('));
  assert.ok(warm.includes('moenet_seed_prefix'));
  compileAndRun(t,`
#include "segment-context.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
using namespace moenet_native;
using Clock=std::chrono::steady_clock;
using llama_token=int;
using tokens=std::vector<int>;
double ms(Clock::time_point) {return 0;}
void require(bool ok,const char *message) {if(!ok) throw std::runtime_error(message);}
struct Context {int end=0,seeds=0;};
void llama_set_embeddings_nextn(Context*,bool,bool) {}
Context *llama_get_memory(Context *c) {return c;}
void llama_memory_clear(Context *c,bool all) {assert(all); c->end=0;}
bool moenet_seed_prefix_rows(Context *c,int at,int tile) {
    assert((tile==8 || tile==16) && c->end==tile && at>c->end);
    c->end=at; ++c->seeds;
    return true;
}
int llama_memory_seq_pos_max(Context *c,int) {return c->end-1;}
bool llama_memory_seq_rm(Context *c,int,int pos,int) {
    assert(c->end-pos==3 || c->end-pos==7);
    c->end=pos;
    return true;
}
struct Model {
    Context *ctx;
    int end() const {return ctx->end;}
    bool seed(int at,int tile) {return moenet_seed_prefix_rows(ctx,at,tile);}
    bool trim(int pos) {return llama_memory_seq_rm(ctx,0,pos,-1) && end()==pos;}
};
struct Head {
    std::unique_ptr<Context> ctx=std::make_unique<Context>();
    std::unique_ptr<Model> model=std::make_unique<Model>(Model{ctx.get()});
    std::vector<int> commits,drafts;
    std::vector<float> carry=std::vector<float>(2);
    void reset() {ctx->end=0;commits.clear();drafts.clear();}
    void commit(Context *target,const tokens &xs,int pos,int count) {
        assert(ctx->end==pos && pos+int(xs.size())==target->end);
        assert(count>0 && count<=int(xs.size()));
        commits.push_back(count);
        ctx->end+=count;
    }
    void predict(int,int pos,int width,bool,void*,int) {
        assert(ctx->end==pos);
        drafts.push_back(width);
    }
};
struct Split {
    std::unique_ptr<Context> ctx=std::make_unique<Context>();
    std::unique_ptr<Model> first=std::make_unique<Model>(Model{ctx.get()});
    std::vector<int> pending;
    void reset() {ctx->end=0;}
};
struct Engine {
    Context *ctx;
    Head *head;
    Split *split;
    std::vector<int> positions,widths;
    std::vector<bool> verification;
    void decode(const tokens &xs,bool all,int pos) {
        assert(ctx->end==pos && (!split || split->ctx->end==pos));
        verification.push_back(all);
        positions.push_back(pos);
        widths.push_back(int(xs.size()));
        ctx->end+=int(xs.size());
        if(split) split->ctx->end=ctx->end;
    }
    ${warm}
};
void check(int prefix,bool pipelined,int tile,int drafts) {
    Head head;
    Context target;
    Split split;
    Engine e{&target,&head,pipelined?&split:nullptr};
    e.warm(tile,prefix,drafts);
    int n=prefix?prefix:tile;
    std::vector<int> pos={0,n,n+1,n+5,n+8,n+10},rows={tile,4,4,3,2,1},commits={tile,1,4,3,2,1};
    if(drafts==7) {
        pos={0,n,n+1,n+9,n+16,n+22,n+27,n+31,n+34,n+36};
        rows={tile,8,8,7,6,5,4,3,2,1};
        commits={tile,1,8,7,6,5,4,3,2,1};
    }
    if(prefix) {
        pos.insert(pos.begin()+1,n-tile);
        rows.insert(rows.begin()+1,tile);
        commits.insert(commits.begin()+1,tile);
    }
    assert(e.positions==pos && e.widths==rows && head.commits==commits);
    auto expected=drafts==7?std::vector<int>{7,7,6,5,4,3,2,1,0}:std::vector<int>{3,3,2,1,0};
    assert(head.drafts==expected);
    int end=n+(drafts==7?37:11);
    assert(head.ctx->end==end && target.end==end && (!pipelined || split.ctx->end==end));
    assert(head.ctx->seeds==int(prefix!=0) && target.seeds==int(prefix!=0) &&
           split.ctx->seeds==int(prefix!=0 && pipelined));
    // Both GPU supervisors apply the decode limit to warm-up frames at
    // the prompt boundary. An extra 15-row frame here breaks 16K sessions.
    if(prefix==16384 && tile==16) {
        assert(e.positions.size()==size_t(drafts+4));
        assert(e.positions[2]==prefix);
        for(size_t i=0;i<e.positions.size();++i)
            if(e.positions[i]>=prefix) assert(e.widths[i]<=drafts+1);
    }
    for(unsigned i=0;i<pos.size();++i) {
        assert(e.verification[i]==(i>=1+unsigned(prefix!=0)));
        const bool seed=warm_seed(prefix,i,i+1,i?pos[i-1]+rows[i-1]:0,i?rows[i-1]:0,pos[i],rows[i],tile);
        assert(seed==(prefix!=0 && i==1));
        assert(valid_window(pos[i],rows[i],max_context));
    }
}
int main() {
    for(int drafts:{3,7}) for(int tile:{8,16}) for(int n:{0,2049,16384,1000000,
            max_context-(drafts==7?deep_warm_reserve:warm_reserve)}) {
        check(n,false,tile,drafts);
        check(n,true,tile,drafts);
    }
    assert(!warm_seed(16384,8,9,8,8,16376,8,8));
    assert(!warm_seed(16384,1,2,8,8,16377,8,8));
    assert(!warm_seed(16384,1,2,8,8,16376,7,8));
    assert(!warm_seed(16384,1,2,8,8,8,8,8));
    assert(!warm_seed(0,1,2,8,8,16376,8,8));
    assert(!warm_seed(16384,1,2,8,7,16376,8,8));
    assert(!warm_seed(16384,1,2,8,8,16376,8,16));
}
`);
});

test('the coordinator rows are an explicit option with 16-row frames inside the window',t=>{
  compileAndRun(t,`
#include "segment-context.hpp"
#include <cassert>
#include <cstdlib>
using namespace moenet_native;
int main() {
    const auto with=[](const char *value,int frame,int depth) {
#ifdef _WIN32
        if(value && !*value) return -1; // Windows removes an empty variable
        _putenv_s("MOENET_COORDINATOR_ROWS",value?value:"");
#else
        if(value) setenv("MOENET_COORDINATOR_ROWS",value,1); else unsetenv("MOENET_COORDINATOR_ROWS");
#endif
        try {return coordinator_rows(frame,depth);} catch(const std::runtime_error&) {return -1;}
    };
    assert(with(nullptr,16,1)==16 && with(nullptr,8,12)==8);
    assert(with("64",16,4)==64 && with("128",16,12)==128 && with("256",16,16)==256);
    assert(with("256",16,12)==-1 && with("64",8,12)==-1);
    for(const char *bad:{"","0","16","32","96","512","128 "}) assert(with(bad,16,128)==-1);
}
`);
});

test('the launcher accepts coordinator rows only with a matching prompt window',()=>{
  const at=(value,rows,pipeline)=>coordinatorRows(rows,pipeline,{MOENET_COORDINATOR_ROWS:value});
  assert.equal(coordinatorRows(16,12,{}),undefined);
  assert.equal(at('128',16,12),128);
  assert.equal(at('256',16,16),256);
  for(const bad of ['','16','512','128 ']) assert.throws(()=>at(bad,16,128),/Choose MOENET_COORDINATOR_ROWS/);
  assert.throws(()=>at('64',8,128),/--rows 16/);
  assert.throws(()=>at('256',16,12),/--pipeline 16/);
});
