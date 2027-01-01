// Which kernels ran with every memory access checked. Each maker has one
// file of JSON lines in bounds/, one line per kernel, case and settings:
//   maker, kernel, case, settings, method, side, launches, groups, threads,
//   buffers [{name, bytes, last, access}], local_bytes, result, text, commit
// `last` is the number of the highest byte touched, null if not recorded.
// `method` is "cpu" (the source compiled for the host) or "card" (checks
// inside the kernel on a real card). `text` ties a line to one kernel text.
// `local_bytes` is the shared memory that was checked too, 0 if the kernel has
// none or if only its buffers were checked.
// open-<maker>.json names the kernels without a check and says why.
import {createHash} from 'node:crypto';
import {existsSync, readFileSync} from 'node:fs';
import {join} from 'node:path';

const hash=text=>createHash('sha256').update(text).digest('hex').slice(0,16);

// The compiler numbers these names through the whole module, so a new kernel
// elsewhere would change every digest.
const numbered=/(\$L__BB|__local_depot|callseq |anon_\$_(?=[0-9a-f]+_\$_))(?:[0-9a-f]+_\$_)?\d+/g;

/** Kernel name -> text digest, from a build's OUT_DIR. */
export function builtKernels(maker,text){
  const out=new Map();
  if(maker==='cuda'){
    // A Windows Git checkout may translate hand-written PTX to CRLF.
    // Keep instruction text, operands and the actual line breaks intact.
    text=text.replaceAll('\r\n','\n');
    for(const m of text.matchAll(/^(?:\.visible |\.weak )?\.entry ([A-Za-z0-9_$]+)[\s\S]*?^\}/gm)) out.set(m[1],hash(m[0].replace(numbered,'$1')));
    return out;
  }
  // A kernel's digest covers itself, every function, type and macro it can reach, and
  // all other text outside functions. A change elsewhere leaves its earlier
  // runs valid.
  const {functions,macros,shared}=split(text), kernel=/^\s*(?:MN_ENTRY|__kernel) void ([a-z0-9_]+)/;
  // A macro may name functions and macros, and so may the shared text.
  const part=w=>[functions.get(w),macros.get(w)].filter(x=>x!==undefined);
  const words=s=>(s.match(/\w+/g)??[]).filter(w=>functions.has(w)||macros.has(w));
  for(const [name,body] of functions) if(kernel.test(body)){
    const reached=new Set([name,...words(shared)]);
    for(const f of reached) for(const x of part(f)) for(const word of words(x)) reached.add(word);
    out.set(name,hash([shared,...[...reached].sort().flatMap(part)].join('\n')));
  }
  return out;
}

/** Top-level functions, struct types and macros by name, and everything else. OpenCL C and C++. */
export function split(text){
  const functions=new Map(), macros=new Map(), shared=[];
  let chunk=[], depth=0, directive=false, macro, empty=false;
  for(const raw of text.replace(/\/\*[\s\S]*?\*\//g,' ').split('\n')){
    const line=raw.replace(/\/\/.*/,'').trim();
    if(!line) {directive=false; continue;}
    const was=directive||line.startsWith('#');
    directive=was&&line.endsWith('\\');
    if(was&&!depth&&!chunk.length){
      // An #undef or a second definition under #if belongs to the same name.
      if(line.startsWith('#')) macro=/^#\s*(?:define|undef)\s+(\w+)/.exec(line)?.[1];
      if(macro) {macros.set(macro,macros.has(macro)?`${macros.get(macro)}\n${line}`:line); empty=false;}
      // A condition that only guards functions says nothing about the others.
      else if(line.startsWith('#endif')&&empty) {shared.pop(); empty=false;}
      else {shared.push(line); empty=/^#\s*if/.test(line)&&!line.endsWith('\\');}
      continue;
    }
    chunk.push(line);
    if(was) continue;
    depth+=(line.match(/\{/g)??[]).length-(line.match(/\}/g)??[]).length;
    if(depth<0) throw Error(`unbalanced braces at: ${line}`);
    if(depth||!/[;}]$/.test(line)) continue;
    const all=chunk.join('\n'), type=/^typedef struct\b[^{]*\{[^}]*\}\s*(\w+);$/.exec(all)?.[1], name=/^[^;={]*?(\w+)\s*\([^;]*\{/.exec(all)?.[1];
    chunk=[];
    if(/^static inline [^{=]*\);$/.test(all)) continue; // a prototype
    if(type) functions.set(type,functions.has(type)?`${functions.get(type)}\n${all}`:all);
    else if(!name||/^(typedef|struct)\b/.test(all)) {shared.push(all); empty=false;}
    // Variants under #if carry the same name, so they belong together.
    else functions.set(name,functions.has(name)?`${functions.get(name)}\n${all}`:all);
  }
  if(depth||chunk.length) throw Error('unfinished function at the end');
  return {functions,macros,shared:shared.join('\n')};
}

export function parse(maker,text){
  return text.split('\n').filter(Boolean).map((line,i)=>{
    const at=`${maker}.jsonl:${i+1}`, r=JSON.parse(line);
    const need=(ok,what)=>{if(!ok) throw Error(`${at}: ${what}`);};
    const count=(v,low=1)=>Number.isSafeInteger(v)&&v>=low;
    need(r.maker===maker,'wrong maker');
    for(const k of ['kernel','case','settings']) need(typeof r[k]==='string'&&r[k],`missing ${k}`);
    need(['cpu','card'].includes(r.method),'method must be cpu or card');
    need(['end','start','both'].includes(r.side),'side');
    need(count(r.launches)&&count(r.groups)&&count(r.threads)&&count(r.local_bytes,0),'bad size');
    need(/^[0-9a-f]{16}$/.test(r.text)&&/^[0-9a-f]{40}$/.test(r.commit),'bad text or commit digest');
    need(Array.isArray(r.buffers)&&r.buffers.length>0,'no buffers');
    for(const b of r.buffers){
      need(typeof b.name==='string'&&b.name&&count(b.bytes)&&['r','w','rw'].includes(b.access),'bad buffer');
      need(b.last===null||count(b.last,0),'bad last byte');
      // A planted error is there to go past the end.
      need(r.planted||b.last===null||b.last<b.bytes,`${b.name}: past its end`);
    }
    need(typeof r.result==='string'&&r.result&&(r.planted===true)===(r.result!=='pass'),r.planted?'a planted error passed':'failed');
    return r;
  });
}

/**
 * modules: [[name, Map from builtKernels]]. CUDA builds the same kernel name
 * into several modules with different texts, so there a kernel is named
 * "module:kernel". A module name of '' leaves the plain kernel name.
 */
export function coverage(lines,modules){
  const byKernel=new Map(), unknown=new Set(), stale=new Set();
  for(const r of lines) if(!r.planted){
    if(!byKernel.has(r.kernel)) byKernel.set(r.kernel,[]);
    byKernel.get(r.kernel).push(r);
  }
  for(const [kernel,rows] of byKernel){
    const texts=modules.flatMap(([,kernels])=>kernels.has(kernel)?[kernels.get(kernel)]:[]);
    if(!texts.length) unknown.add(kernel);
    else if(rows.some(r=>!texts.includes(r.text))) stale.add(kernel);
  }
  const found=new Map(), missing=[];
  for(const [name,kernels] of modules) for(const [kernel,text] of kernels){
    const methods=new Set((byKernel.get(kernel)??[]).filter(r=>r.text===text).map(r=>r.method));
    const key=name?`${name}:${kernel}`:kernel;
    if(methods.size) found.set(key,methods); else missing.push(key);
  }
  return {found,stale:[...stale],unknown:[...unknown],missing};
}

export function load(directory,maker){
  const file=join(directory,`${maker}.jsonl`);
  return existsSync(file)?parse(maker,readFileSync(file,'utf8')):null;
}

export function loadOpen(directory,maker){
  const file=join(directory,`open-${maker}.json`);
  const open=existsSync(file)?JSON.parse(readFileSync(file,'utf8')):{};
  for(const [k,why] of Object.entries(open)) if(typeof why!=='string'||!why) throw Error(`${k} needs a reason`);
  return open;
}
