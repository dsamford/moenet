import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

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

test('the sources that the Linux build copies show it no Windows import marker',async()=>{
  const script=await readFile(new URL('runtime/wan/build-wsl.sh',root),'utf8');
  const files=/for file in ([^;]+); do/.exec(script)[1].replaceAll('\\\n',' ').trim().split(/\s+/);
  assert.ok(files.includes('segment.cpp')&&files.includes('decode.cpp'));
  for(const file of files.filter(f=>/\.(cpp|hpp|h|inc)$/.test(f))) {
    const text=await readFile(new URL('runtime/wan/'+file,root),'utf8');
    assert.deepEqual(linuxLines(text).filter(l=>l.includes('__declspec')),[],file);
  }
});
