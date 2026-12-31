import test from 'node:test';
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {mkdtempSync,rmSync,writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

// Interrupt the real segment loop after exactly one float of a batch. Wrapping
// fread avoids a race between a test timer and the worker reading its header.
// No model or card is needed. Neither partial frame may reach segment_decode.
const source=`
#define main segment_entry
#include "segment.cpp"
#undef main
static bool interrupt=false;
extern "C" size_t __real_fread(void *,size_t,size_t,FILE *);
extern "C" size_t __wrap_fread(void *buf,size_t size,size_t n,FILE *f) {
    if(f!=stdin || !interrupt || size!=sizeof(float)) return __real_fread(buf,size,n,f);
    require(n>1 && __real_fread(buf,size,1,f)==1,"expected a partial payload");
    std::raise(SIGTERM);
    return 1+__real_fread(static_cast<float *>(buf)+1,size,n-1,f);
}
int main(int argc,char **) try {
    interrupt=argc>1;
    finish_batches();
    mnb::Library lib("");
    lib.open=[](const mnb_open_options *,mnb_device **){return 0;};
    lib.close=[](mnb_device *){};
    lib.segment_memory=[](mnb_segment *,mnb_memory *){return 0;};
    mnb::Session s(lib,0,"",1);
    mnb_segment_desc d{};
    d.width=512; d.streams=3; d.capacity=4096; d.max_rows=8; d.max_rollback=3;
    serve(s,d,3,0,1,true,nullptr,nullptr,nullptr);
    return 0;
} catch(const std::exception &e) {std::fprintf(stderr,"%s",e.what()); return 1;}
`;

test('SIGTERM during a partial segment payload drains cleanly, ordinary truncation remains an error',t=>{
  const compiler=process.env.CXX||'c++';
  if(process.platform!=='linux'||spawnSync(compiler,['--version']).status!==0)
    return t.skip('Needs Linux and a C++17 compiler');
  const cwd=mkdtempSync(join(tmpdir(),'moenet-stop-'));
  t.after(()=>rmSync(cwd,{recursive:true,force:true}));
  writeFileSync(join(cwd,'stop.cpp'),source);
  const include=fileURLToPath(new URL('../runtime/backend/host/',import.meta.url));
  const exe=join(cwd,'stop');
  const built=spawnSync(compiler,['-std=c++17','-pthread','-I',include,'stop.cpp','-Wl,--wrap=fread','-ldl','-o',exe],{cwd,encoding:'utf8'});
  assert.equal(built.status,0,built.stderr);
  const input=Buffer.alloc(20);
  input.write('MSG1');input.writeUInt32LE(1,4);input.writeUInt32LE(3,8);input.writeUInt32LE(1,12);
  for(const stop of [false,true]) {
    const run=spawnSync(exe,stop?['stop']:[],{input,timeout:5000,killSignal:'SIGKILL',env:{}});
    assert.equal(run.status,stop?0:1,run.stderr.toString());
    assert.equal(run.stdout.length,24); // RDG3 only
    assert.equal(run.stderr.toString(),stop?'':'truncated segment payload');
  }
});
