// Offline preparation only. Does not register a GPU profile or start inference.
import {parseArgs} from 'node:util';
import {splitFlash} from '../runtime/wan/flash-split.mjs';

const usage='Usage: node tools/flash-split.mjs --from SOURCE_DIRECTORY (--plan | --out NEW_DIRECTORY)';
try {
  const {values}=parseArgs({options:{from:{type:'string'},out:{type:'string'},plan:{type:'boolean'},help:{type:'boolean'}}});
  if(values.help) console.log(usage);
  else {
    if(!values.from||Boolean(values.out)===Boolean(values.plan)) throw Error(usage);
    const result=await splitFlash({...values,log:console.error});
    console.log(JSON.stringify({verification:values.plan?'headers-only':'source-and-output-sha256',...result},null,2));
  }
} catch(error) {
  console.error(error.message);
  process.exitCode=1;
}
