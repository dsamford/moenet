// Patch only the four pinned GGML CPU files. The archive itself stays intact.
import {createHash} from 'node:crypto';
import {readFile,writeFile} from 'node:fs/promises';
const digests={
  'unary-ops.cpp':'57a73a81b91473945040054a03bd921f1f77656d217e205cf8fd7f1e0acae7ad',
  'ops.cpp':'f079c68eadf827e48477024fa7dd730606349a35f6db6bd0a3736b81b3f85ca7',
  'vec.cpp':'feab63f2326348c89c6e9f2ad7b52e2f4012836b8c243d33bb01d10d4ac95b43',
  'vec.h':'879d3dc64ccba4ac0a3cbe5ed83284627ca5deb4fe1957a222e4819cce2242e6'
};
const include='#include "../../../../../runtime/wan/cpu-math.h"\n';
const signature='    bool operator()(int32_t a, int32_t b) const {\n';
const tie='        if (data[a] == data[b]) return a < b; // MOENET_TIE\n';

export function cpuSource(name,input) {
  const clean=input.replace(include,'').replaceAll(tie,'')
    .replaceAll('moenet_tanh32(','tanhf(')
    .replaceAll('moenet_exp32(','expf(').replaceAll('moenet_log1p_positive(','log1pf(');
  if(createHash('sha256').update(clean).digest('hex')!==digests[name])
    throw Error('Unexpected pinned GGML CPU file '+name);
  let out=clean.replace(/\btanhf\(/g,'moenet_tanh32(').replace(/\bexpf\(/g,'moenet_exp32(')
    .replace('log1pf(moenet_exp32(x))','moenet_log1p_positive(moenet_exp32(x))');
  if(name==='ops.cpp') {
    if(out.split(signature).length!==3) throw Error('Unexpected CPU sort comparators');
    out=out.replaceAll(signature,signature+tie);
  }
  return include+out;
}
export async function patchCpu(root) {
  for(const name of Object.keys(digests)) {
    const file=new URL('../ggml/src/ggml-cpu/'+name,root);
    const input=await readFile(file,'utf8'),out=cpuSource(name,input);
    if(out!==input) await writeFile(file,out);
  }
}
