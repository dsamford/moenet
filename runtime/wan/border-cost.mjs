// Local planning only. Proposed MBL1 payload beside an existing frame.
// Excludes TLS record framing, IP overhead and the activation itself.
export function borderWireBytes({model,rows,path,parts='whole',padding=path==='relay'?'bucket16':'none'},jobs) {
  if(!['flash','nano'].includes(model)||!['direct','relay'].includes(path)||
     !['whole','split'].includes(parts)||!['bucket16','full','none'].includes(padding)||
     (path==='relay'&&padding==='none')||!Number.isInteger(rows)||rows<1||rows>16||
     !Number.isInteger(jobs)||jobs<0||jobs>10*rows) throw Error('Invalid border price shape or padding');
  const slots=padding==='full'?10*rows:padding==='bucket16'?
    Math.min(10*rows,16*Math.max(1,Math.ceil(jobs/16))):jobs;
  const header=48+(path==='relay'?16:0);
  return (parts==='whole'?1:2)*header+60*rows+4*Math.ceil(slots/2)+slots*(model==='flash'?6144:3072);
}

// Compute the average *after* padding on the owner. Only a rounded aggregate
// may leave the site. The histogram, timings and choices stay local.
export function meanBorderBytes(shape,histogram) {
  const max=borderWireBytes(shape,10*shape.rows);
  if(!Array.isArray(histogram)||histogram.length!==10*shape.rows+1) throw Error('Invalid border histogram');
  let bytes=0,total=0;
  for(const [jobs,count] of histogram.entries()) {
    if(!Number.isSafeInteger(count)||count<0) throw Error('Invalid border count');
    total+=count;
    bytes+=count*borderWireBytes(shape,jobs);
  }
  if(!total||total>Math.floor(Number.MAX_SAFE_INTEGER/max)) throw Error('Invalid border sample size');
  return Math.ceil(bytes/total);
}
