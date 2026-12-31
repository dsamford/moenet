import {maxRows} from './context.mjs';
import {maxJoinedRows} from './lanes.mjs';
export {maxJoinedRows};

// How many prompt rows a native worker may compute as one batch. Frames keep their
// size. The worker joins those that wait, so this only sizes its buffers.
const kernels=['cuda','hip','sycl'];

// `spareBytes` is what remains on the card below its budget, after the layout was
// chosen and priced with maxRows. So a larger batch never decides where layers go or
// whether they fit. It shrinks to maxRows instead. `rowBytes` is one row of residual
// streams. The buffers of one more row take less than 28 times as much, the scores and
// index tables of a large batch less than 256 MiB together.
// MOENET_GPU_JOIN_ROWS in the launcher's environment sets another maximum. 16 switches joining off.
export function joinedRows({worker,rows,depth,spareBytes,split,rowBytes},source=process.env) {
  const most=Number(source.MOENET_GPU_JOIN_ROWS??maxJoinedRows);
  if(!Number.isInteger(most)||most<maxRows||most>4096||most&(most-1)) throw Error('MOENET_GPU_JOIN_ROWS must be a power of two from 16 to 4096');
  if(rows!==maxRows||!Number.isSafeInteger(depth)||depth<1||!Number.isSafeInteger(rowBytes)||rowBytes<1||split||!kernels.includes(worker?.backend)||!Number.isSafeInteger(spareBytes)) return maxRows;
  const room=(spareBytes-256*2**20)/(28*rowBytes);
  // Half of the frames in flight, so the next batch can arrive meanwhile.
  let joined=Math.min(most,maxJoinedRows);
  while(joined>maxRows&&(joined>room||joined>rows*depth/2)) joined/=2;
  return joined;
}
export const joinedEnvironment=rows=>rows>maxRows?{MOENET_GPU_JOIN_ROWS:String(rows)}:{};
