// Summarize an Nsight Systems SQLite export locally. Only emit short
// kernel names, launch geometry and durations. No commands, host or paths.
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const isUpload=name=>['matrix_pack','repack_kernel'].includes(name);

export function summarizeKernels(rows){
  const kernels=new Map();
  let computeNs=0,packNs=0,launches=0;
  for(const {name,grid,threads,count,ns} of rows){
    assert(typeof name==='string' && /^[a-zA-Z_][a-zA-Z0-9_]*$/.test(name),'Unexpected kernel name');
    assert([grid,threads,count,ns].every(x=>Number.isSafeInteger(x)&&x>0));
    const item=kernels.get(name)??{name,ns:0,count:0,grids:[]};
    item.count+=count;
    item.ns+=ns;
    item.grids.push({grid,threads,count,ns});
    kernels.set(name,item);
    if(isUpload(name))packNs+=ns;
    else computeNs+=ns;
    launches+=count;
  }
  assert(computeNs>0&&Number.isSafeInteger(computeNs+packNs)&&Number.isSafeInteger(launches),
    'Expected complete kernel records');
  return {launches,computeNs,packNs,kernels:[...kernels.values()].sort((a,b)=>b.ns-a.ns)};
}

if(process.argv[1] && resolve(process.argv[1])===fileURLToPath(import.meta.url)){
  assert.equal(process.argv.length,3,'Expected TRACE.sqlite');
  const {DatabaseSync}=await import('node:sqlite');
  const db=new DatabaseSync(process.argv[2],{readOnly:true});
  try{
    const rows=db.prepare(`SELECT s.value AS name, k.gridX AS grid, k.blockX AS threads,
        count(*) AS count, sum(k.end - k.start) AS ns
      FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.shortName = s.id
      GROUP BY k.shortName,k.gridX,k.blockX ORDER BY ns DESC`).all();
    console.log(JSON.stringify(summarizeKernels(rows),null,2));
  }finally{db.close();}
}
