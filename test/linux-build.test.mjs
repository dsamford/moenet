import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {cp,mkdir,mkdtemp,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

const root=new URL('../',import.meta.url);

// Lines that a Linux compiler sees: without the Windows branch of #ifdef _WIN32.
function linuxLines(text) {
  const open=[];
  return text.split('\n').filter(line=>{
    const at=/^\s*#\s*(if\w*|else|elif|endif)\b(.*)/.exec(line);
    if(at?.[1]==='endif') open.pop();
    else if(at?.[1]==='else') {const was=open.pop();open.push(was==='ifdef'?'ifndef':was==='ifndef'?'ifdef':'other');}
    else if(at&&at[1]!=='elif') open.push(/^\s*_WIN32\s*$/.test(at[2])?at[1]:'other');
    return !open.includes('ifdef');
  });
}

test('the Linux build removes every Windows import marker from the sources it copies',{skip:process.platform==='win32'},async t=>{
  const script=await readFile(new URL('runtime/wan/build-wsl.sh',root),'utf8');
  const files=/for file in ([^;]+); do/.exec(script)[1].replaceAll('\\\n',' ').trim().split(/\s+/);
  const edits=script.slice(script.indexOf('runtime/wan/patch.mjs\n'),script.indexOf('\nsource_dir=')).split('\n').slice(1).join('\n');
  assert.ok(files.includes('segment.cpp')&&/^sed -i/m.test(edits));
  const dir=await mkdtemp(join(tmpdir(),'moenet-linux-build-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  await mkdir(join(dir,'runtime/wan'),{recursive:true});
  for(const file of files) await cp(new URL('runtime/wan/'+file,root),join(dir,'runtime/wan',file));
  execFileSync('bash',['-euo','pipefail','-c',edits],{cwd:dir});
  for(const file of files.filter(f=>/\.(cpp|hpp|h|inc)$/.test(f))) {
    const text=await readFile(join(dir,'runtime/wan',file),'utf8');
    assert.deepEqual(linuxLines(text).filter(l=>l.includes('__declspec')),[],file);
  }
});
