import assert from 'node:assert/strict';
import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {builtKernels, coverage, load, loadOpen, parse} from './bounds.mjs';

const directory=fileURLToPath(new URL('./bounds/',import.meta.url));
// MOENET_BOUNDS_BUILD: the OUT_DIR of a device build, for the kernel texts.
const build=process.env.MOENET_BOUNDS_BUILD;
// Hand-written PTX in the source tree. precision.ptx holds test kernels only.
const written=['expert','linear','retile','group_mma','group_ggml','group_half'].map(f=>`${f}.ptx`);
const driver=fileURLToPath(new URL('../cuda-driver/src/',import.meta.url));
const texts={amd:['hip.cl'],intel:['intel.cl'],cuda:['segment.ptx','matrix.ptx','matrix120a.ptx']};

for(const maker of ['amd','cuda','intel']){
  const lines=load(directory,maker), files=texts[maker];
  // Every build writes hip.cl. Only one with HIP targets has the AMD kernels in it.
  const other=maker==='amd'&&build&&!existsSync(join(build,'hip_images.rs'));
  const there=build&&!other?files.filter(f=>existsSync(join(build,f))):[];
  test(`${maker}: every kernel ran with checked memory, or is named as open`,{skip:!lines&&'no list yet'},t=>{
    const open=Object.keys(loadOpen(directory,maker)).sort();
    if(!there.length){
      t.diagnostic('no build of this maker (MOENET_BOUNDS_BUILD): only the lists were read');
      const ran=new Set(lines.filter(r=>!r.planted).map(r=>r.kernel));
      assert.deepEqual(open.filter(k=>ran.has(k)),[],'named as open, but checked');
      return;
    }
    assert.deepEqual(there,files,'the build lacks a module');
    const modules=files.map(f=>[files.length>1?f:'',join(build,f)]);
    if(maker==='cuda') for(const f of written) modules.push([f,join(driver,f)]);
    const c=coverage(lines,modules.map(([name,f])=>[name,builtKernels(maker,readFileSync(f,'utf8'))]));
    const by=m=>[...c.found.values()].filter(s=>s.has(m)).length;
    t.diagnostic(`${c.found.size} of ${c.found.size+c.missing.length} kernels checked, ${by('cpu')} on the CPU, ${by('card')} on a card`);
    assert.deepEqual(c.unknown,[],'lines for kernels that do not exist');
    assert.deepEqual(c.stale,[],'the kernel text has changed since these ran');
    assert.deepEqual(c.missing.sort(),open,`kernels without a check must be exactly those in open-${maker}.json`);
  });
}

test('only known files lie in the directory',()=>{
  assert.deepEqual(readdirSync(directory).filter(f=>!/^(amd|cuda|intel)\.jsonl$|^open-(amd|cuda|intel)\.json$/.test(f)),[]);
});

const line={maker:'amd',kernel:'one',case:'c',settings:'auto',method:'cpu',side:'end',launches:1,groups:1,threads:128,
  buffers:[{name:'weights',bytes:64,last:63,access:'r'}],local_bytes:0,result:'pass',text:'',commit:'a'.repeat(40)};
const hip='MN_ENTRY void one(x) {\n}\nMN_ENTRY void two(x) {\n}\n', now=builtKernels('amd',hip);
const one=kernels=>[['',kernels]];
const make=(...changes)=>changes.map(c=>JSON.stringify({...line,text:now.get('one'),...c})).join('\n')+'\n';

test('a changed kernel text, a missing kernel and a planted error never count as checked',()=>{
  assert.deepEqual(coverage(parse('amd',make({})),one(now)).missing,['two']);
  const changed=coverage(parse('amd',make({})),one(builtKernels('amd','typedef int N;\n'+hip)));
  assert.deepEqual([changed.stale,changed.missing],[['one'],['one','two']]);
  const plant=make({planted:true,result:'reads 4 bytes at 64',buffers:[{name:'weights',bytes:64,last:67,access:'r'}]});
  assert.equal(coverage(parse('amd',plant),one(now)).found.size,0);
  assert.deepEqual(coverage(parse('amd',make({kernel:'three'})),one(now)).unknown,['three']);
});

test('lines that prove nothing are refused',()=>{
  const bad=[{result:'fault'},{planted:true},{method:'gpu'},{launches:0},{buffers:[]},{maker:'cuda'},{commit:'abc'},
    {buffers:[{name:'weights',bytes:64,last:64,access:'r'}]},{buffers:[{name:'weights',bytes:64,access:'r'}]}];
  for(const b of bad) assert.throws(()=>parse('amd',make(b)),JSON.stringify(b));
  assert.equal(parse('amd',make({buffers:[{name:'weights',bytes:64,last:null,access:'r'}]})).length,1);
});

test('a PTX kernel is tied to its own text',()=>{
  const ptx=b=>`.visible .entry a(\n)\n{\n ${b}\n}\n.visible .entry b(\n)\n{\n ret;\n}\n`;
  const [x,y]=[ptx('ret;'),ptx('nop;')].map(t=>builtKernels('cuda',t));
  const windows=body=>builtKernels('cuda',ptx(body).replaceAll('\n','\r\n'));
  assert.deepEqual(windows('ret;'),x);
  assert.notEqual(windows('nop;').get('a'),x.get('a'));
  assert.deepEqual([...x.keys()],['a','b']);
  assert.notEqual(x.get('a'),y.get('a'));
  assert.equal(x.get('b'),y.get('b'));
});

test('numbers from elsewhere in a PTX module do not matter',()=>{
  const ptx=(f,d,c)=>builtKernels('cuda',`.visible .entry a(\n)\n{\n mov.b64 %rd1, __local_depot${f};\n mov.b64 %rd2, anon_$_${d}_$_${f};\n { // callseq ${f}, 0\n } // callseq ${f}\n$L__BB${f}_${c}:\n ret;\n}\n`).get('a');
  assert.equal(ptx(3,'0a1b',7),ptx(12,'ffe2',7));
  assert.notEqual(ptx(3,'0a1b',7),ptx(3,'0a1b',8));
});

test('a kernel in two modules needs a line for each text',()=>{
  const ptx=b=>builtKernels('cuda',`.visible .entry a(\n)\n{\n ${b}\n}\n`);
  const [x,y]=[ptx('ret;'),ptx('nop;')], run=k=>({...line,maker:'cuda',kernel:'a',text:k.get('a')});
  assert.deepEqual(coverage([run(x)],[['x',x],['y',y]]).missing,['y:a']);
  assert.deepEqual(coverage([run(x)],[['x',x],['y',y]]).stale,[]);
  assert.deepEqual(coverage([run(x),run(y)],[['x',x],['y',y]]).missing,[]);
  assert.deepEqual(coverage([run(x)],[['x',x],['y',x]]).missing,[]);
  assert.deepEqual(coverage([run(x),run(y)],[['x',x]]).stale,['a']);
});

test('every hand-written PTX file is read',()=>{
  assert.deepEqual(readdirSync(driver).filter(f=>f.endsWith('.ptx')&&f!=='precision.ptx').sort(),[...written].sort());
  for(const f of written) assert.ok(builtKernels('cuda',readFileSync(join(driver,f),'utf8')).size,f);
});

test('an OpenCL kernel is tied to what it can reach',()=>{
  const cl=(a,b,c)=>builtKernels('amd',`// note\nstatic inline int low(int x){\nif (x) {\nreturn ${a};\n}\nreturn 0;\n}
static inline int mid(\n  int x) {\n  return low(x);\n}\nstatic inline int other(int x){ return ${b}; }
MN_ENTRY void one(x) {\n  mid(1);\n}\nMN_ENTRY void two(x) {\n  other(${c}); /* } */\n}\n`);
  const base=cl(1,1,1), differ=k=>[...base.keys()].filter(n=>base.get(n)!==k.get(n));
  assert.deepEqual([...base.keys()],['one','two']);
  assert.deepEqual([differ(cl(2,1,1)),differ(cl(1,2,1)),differ(cl(1,1,2)),differ(cl(1,1,1))],[['one'],['two'],['two'],[]]);
  assert.throws(()=>builtKernels('amd','MN_ENTRY void one(x) {\n'));
});

test('an OpenCL kernel is tied to the macros it can reach',()=>{
  const cl=(n,m,v,f)=>builtKernels('amd',`#define N ${n}\n#define M(x) \\\n ((x) * N + ${m})\n#if defined(V)\n#define V ${v}\n#endif
static inline int low(int x){ return ${f}; }\n#define CALL(x) low(x)
MN_ENTRY void one(x) {\n  M(1);\n}\nMN_ENTRY void two(x) {\n  CALL(1);\n}\nMN_ENTRY void three(x) {\n}\n`);
  const base=cl(1,1,1,1), differ=k=>[...base.keys()].filter(n=>base.get(n)!==k.get(n));
  assert.deepEqual([differ(cl(2,1,1,1)),differ(cl(1,2,1,1)),differ(cl(1,1,1,2))],[['one'],['one'],['two']]);
  // A condition on a macro holds for all kernels.
  assert.deepEqual(differ(cl(1,1,2,1)),['one','two','three']);
  const guarded=x=>builtKernels('amd',`#if defined(${x})\nMN_ENTRY void four(x) {\n}\n#endif\nMN_ENTRY void five(x) {\n}\n`).get('five');
  assert.equal(guarded('A'),guarded('B'));
});
