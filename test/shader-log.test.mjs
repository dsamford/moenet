import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtempSync,readFileSync,rmSync,writeFileSync} from 'node:fs';
import {spawnSync} from 'node:child_process';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {gpuShaders} from '../runtime/wan/gpu-guard.mjs';
import {nativeEnvironment} from '../runtime/wan/gpu-env.mjs';

const include=fileURLToPath(new URL('../runtime/wan/',import.meta.url));
const source=name=>readFileSync(join(include,name),'utf8');
const lines=[
  '#include "ggml-common.h"',
  'vk_compiled_shader ggml_vk_compile_variant(size_t size, const char * data, bool optimize, const std::string & epilogue, size_t n_slots) {',
  '        }, &result);\n    return result;',
  '        pipeline->pipeline = device->device.createComputePipeline(VK_NULL_HANDLE, compute_pipeline_create_info).value;'
];

test('shader timing edits are reversible, silent by default and refuse ambiguous upstream source',()=>{
  const raw=lines.join('\n')+'\n',changed=gpuShaders(raw);
  assert.equal(gpuShaders(changed),changed);
  assert.equal(gpuShaders(changed,true),raw);
  for(const line of lines) {
    assert.throws(()=>gpuShaders(raw.replace(line,'')),/anchor/);
    assert.throws(()=>gpuShaders(raw+line),/anchor/);
  }
  assert.match(changed,/if \(moenet_report\) \{\s+GGML_LOG_INFO\("MOENET_SHADER %s %\.3f %\.3f\\n"/);
  assert.ok(changed.includes('std::string_view(value) == "1"'));
  assert.ok(changed.includes('moenet_shaderc_ms = result.spirv.empty() ? 0.0 :'));
  assert.ok(changed.indexOf('const double moenet_compile_ms')<changed.indexOf('createComputePipeline('));
  assert.ok(changed.lastIndexOf('moenet_shaderc_ms = 0;')<changed.indexOf('createComputePipeline('));
});

test('only an explicit setting on a strict GPU reaches the native processes',()=>{
  const at=(device,value)=>nativeEnvironment(device,{MOENET_GPU_SHADERS:value},'linux').MOENET_GPU_SHADERS;
  assert.equal(at('Vulkan0','1'),'1');
  assert.equal(at('Vulkan0','0'),undefined);
  assert.equal(at(undefined,'1'),undefined);
});

test('every GPU phase reports after its batch, and only the first phase opens a request',()=>{
  const calls=['segment.cpp','decode.cpp','mtp.hpp'].flatMap(f=>source(f).match(/shader_log\.batch\([^;]*\);/g));
  assert.deepEqual(calls,[
    'shader_log.batch("segment",pos,rows,true);',
    'shader_log.batch("head",pos,rows,true);',
    'shader_log.batch(split?"tail":"target",position,batch.n_tokens,!split);',
    'shader_log.batch("commit",pending_pos,pending_rows);',
    'shader_log.batch("commit",pos,count);',
    'shader_log.batch("draft",chain.pos,1);',
    'shader_log.batch("draft",pos+j,1);'
  ]);
});

test('the log names the batch that waited and passes other messages on',t=>{
  const win=process.platform==='win32',compiler=win?'cl.exe':'c++';
  if(spawnSync(compiler,[win?'/?':'--version'],{windowsHide:true}).error?.code==='ENOENT')
    return t.skip('Needs a C++17 compiler on PATH');
  const dir=mkdtempSync(join(tmpdir(),'moenet-shaders-'));
  t.after(()=>rmSync(dir,{recursive:true,force:true}));
  writeFileSync(join(dir,'ggml.h'),`
#pragma once
enum ggml_log_level {GGML_LOG_LEVEL_INFO};
typedef void (*ggml_log_callback)(ggml_log_level,const char *,void *);
inline ggml_log_callback logger=nullptr;
inline void *logger_data=nullptr;
inline void ggml_log_set(ggml_log_callback f,void *data) {logger=f; logger_data=data;}
`);
  writeFileSync(join(dir,'test.cpp'),`
#include "shader-log.hpp"
int main() {
    auto &log=moenet_native::shader_log;
    log.start();
    if(!logger) return 3;
    const auto say=[](const char *text) {logger(GGML_LOG_LEVEL_INFO,text,logger_data);};
    say("MOENET_SHADER mul_a 10.500 2.500\\n");
    say("MOENET_SHADER mul_b 1.000 0.500\\n");
    say("another message\\n");
    log.batch("segment",0,8,true);
    log.batch("segment",8,4,true);
    log.batch("segment",0,8,true);
    say("MOENET_SHADER late 7.000 1.000\\n");
    log.batch("segment",2048,8,true);
}
`);
  const exe=join(dir,win?'test.exe':'test');
  const built=spawnSync(compiler,win?['/nologo','/std:c++17','/EHsc','/I'+dir,'/I'+include,join(dir,'test.cpp'),'/Fe:'+exe,'/Fo:'+join(dir,'test.obj')]:
    ['-std=c++17','-I'+dir,'-I'+include,join(dir,'test.cpp'),'-o',exe],{encoding:'utf8',windowsHide:true});
  assert.equal(built.status,0,built.stdout+built.stderr);
  const run=value=>spawnSync(exe,[],{encoding:'utf8',windowsHide:true,env:{...process.env,MOENET_GPU_SHADERS:value}});
  const out=run('1');
  assert.equal(out.status,0);
  const all=out.stderr.trim().split(/\r?\n/);
  assert.equal(all[0],'another message');
  assert.deepEqual(all.slice(1).map(l=>JSON.parse(l.replace('MOENET_GPU_SHADERS ',''))),[
    {request:1,phase:'segment',pos:0,rows:8,count:2,shadercMs:11.5,driverMs:3,pipelines:[['mul_a',10.5,2.5],['mul_b',1,0.5]]},
    {request:2,phase:'segment',pos:2048,rows:8,count:1,shadercMs:7,driverMs:1,pipelines:[['late',7,1]]}
  ]);
  assert.equal(run('0').status,3);
});
