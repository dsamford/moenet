import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';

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

// Execute the production warm-up function with lightweight stand-ins for
// the three contexts. Exercise batch boundaries without a model or driver.
test('native warm-up uses all verification widths, rolls back and seeds only the second frame',t=>{
  const win=process.platform==='win32',compiler=win?'cl.exe':'c++';
  const version=spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true});
  if(version.error?.code==='ENOENT') return t.skip('Needs a C++17 compiler on PATH');
  const dir=mkdtempSync(join(tmpdir(),'moenet-warm-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  const warm=decode.slice(decode.indexOf('    void warm('),decode.indexOf('    llama_token best('));
  assert.ok(warm.includes('moenet_seed_prefix'));
  writeFileSync(join(dir,'test.cpp'),`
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
struct Head {
    std::unique_ptr<Context> ctx=std::make_unique<Context>();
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
    std::vector<int> pending;
    void reset() {ctx->end=0;}
    Context *memory() {return ctx.get();}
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
    const int widest=warm_widest(tile,prefix,drafts,max_context);
    e.warm(tile,prefix,drafts,widest);
    int n=prefix?prefix:tile;
    std::vector<int> pos={0,n,n+1,n+5,n+8,n+10},rows={tile,4,4,3,2,1},commits={tile,1,4,3,2,1};
    if(drafts==7) {
        pos={0,n,n+1,n+9,n+16,n+22,n+27,n+31,n+34,n+36};
        rows={tile,8,8,7,6,5,4,3,2,1};
        commits={tile,1,8,7,6,5,4,3,2,1};
    }
    // Last prompt batches wider than a draft come before the verification.
    std::vector<int> wide_pos,wide_rows;
    int at=n;
    for(int width=widest;width>drafts+1;--width) {
        wide_pos.push_back(at);
        wide_rows.push_back(width);
        at+=width;
    }
    for(unsigned i=1;i<pos.size();++i) pos[i]+=at-n;
    pos.insert(pos.begin()+1,wide_pos.begin(),wide_pos.end());
    rows.insert(rows.begin()+1,wide_rows.begin(),wide_rows.end());
    commits.insert(commits.begin()+1,wide_rows.begin(),wide_rows.end());
    assert(int(pos.size())+int(prefix!=0)==warm_batches(tile,prefix,drafts,max_context));
    if(prefix) {
        pos.insert(pos.begin()+1,n-tile);
        rows.insert(rows.begin()+1,tile);
        commits.insert(commits.begin()+1,tile);
    }
    assert(e.positions==pos && e.widths==rows && head.commits==commits);
    auto expected=drafts==7?std::vector<int>{7,7,6,5,4,3,2,1,0}:std::vector<int>{3,3,2,1,0};
    assert(head.drafts==expected);
    int end=at+(drafts==7?37:11);
    assert(end<=max_context);
    assert(wide_rows.empty()==(tile<=drafts+2 || n+1+tile*(tile-1)/2>max_context));
    assert(head.ctx->end==end && target.end==end && (!pipelined || split.ctx->end==end));
    assert(head.ctx->seeds==int(prefix!=0) && target.seeds==int(prefix!=0) &&
           split.ctx->seeds==int(prefix!=0 && pipelined));
    for(unsigned i=0;i<pos.size();++i) {
        assert(e.verification[i]==(i>=1+unsigned(prefix!=0)+wide_rows.size()));
        const bool seed=warm_seed(prefix,i,i+1,i?pos[i-1]+rows[i-1]:0,i?rows[i-1]:0,pos[i],rows[i],tile);
        assert(seed==(prefix!=0 && i==1));
        assert(valid_window(pos[i],rows[i],max_context));
    }
}
int main() {
    for(int drafts:{3,7}) for(int tile:{8,16}) for(int n:{0,2049,16384,1000000,
            max_context-121,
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
  const exe=join(dir,win?'test.exe':'test');
  const flags=win?['/nologo','/EHsc','/std:c++17','/I',include,'test.cpp']:
    ['-std=c++17','-I',include,'test.cpp','-o',exe];
  for(const [bin,args] of [[compiler,flags],[exe,[]]]) {
    const r=spawnSync(bin,args,{cwd:dir,encoding:'utf8',windowsHide:true,timeout:60000});
    assert.ifError(r.error);
    assert.equal(r.status,0,r.stdout+r.stderr);
  }
});
