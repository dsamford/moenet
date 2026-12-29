// Offline, deterministic checks of the public Northport exercise. A claim
// counts only when it can be associated with an explicit dispatch number.
// Unseen, incomplete and unrecognized fields are unknown, not wrong.
function keyFor(prompt) {
  const rows=new Map();
  const pattern=/Dispatch (\d+), ([^.]+)\. The (\d\d:\d\d) inspection recorded (\d+) passengers waiting and (\d+) open bays\. ([^.]+)\. (No further action is required|The special recovery word is ([A-Z]+))\./g;
  for(const [,id,station,time,p,b,maintenance,action,word] of prompt.matchAll(pattern)) {
    if(Number(id)!==rows.size+1) throw Error('Invalid source dispatch sequence');
    rows.set(Number(id),{station,time,passengers:Number(p),openBays:Number(b),maintenance,
      action:word?undefined:action,word});
  }
  const request=/recovery words for dispatches (\d+), (\d+) and (\d+), in that order/.exec(prompt);
  const expected=request?.slice(1).map(id=>rows.get(Number(id))?.word);
  if(rows.size!==48||!expected?.every(Boolean)) throw Error('Expected the Northport handover fixture');
  return {rows,expected};
}

function recoveryWords(text,expected) {
  const answer=text.trim().replace(/^(?:the )?(?:special )?recovery words(?: in order)?\s*:\s*/i,'');
  const observed=/^([a-z]+)\s*,\s*([a-z]+)\s*,\s*([a-z]+)(?=[.!;\n]|[ \t]*$)/i.exec(answer)?.slice(1)??[];
  return {expected,observed,exact:expected.every((word,i)=>word===observed[i])};
}

function sections(text) {
  // Accept prose dispatch labels and numbered lists. A list prefix on an
  // explicit label ("1. Dispatch 1") is a single section.
  const labels=/(?:^|\n)[ \t]*(?:[-+][ \t]+)?(\d{1,4})[.)][ \t]+(?:dispatch[ \t]+(?:no\.?[ \t]*)?#?(\d{1,4})\b)?|\bdispatch[ \t]*(?:no\.?[ \t]*)?#?(\d{1,4})\b/gi;
  const markers=[...text.matchAll(labels)];
  return markers.map(([label,list,explicit,id],i)=>({
    id:Number(explicit??id??list),
    body:text.slice(markers[i].index+label.length,markers[i+1]?.index??text.length)
  }));
}

const normalize=s=>s.replace(/\s+/g,' ').trim().toLowerCase();
function stationNames(text,names) {
  const station=text.replace(/^[\s.,:;#)\-–—]+/,'').replace(/^(?:station(?: name)?\s*[:\-]\s*|at )/i,'');
  // Recognize the name in the heading, never an arbitrary station mentioned
  // later as part of a transfer or a maintenance note.
  const known=names.find(n=>station.startsWith(n)&&!/[a-zA-Z]/.test(station[n.length]??''));
  if(known) return [known];
  // An unknown but complete title can conflict. A title cut off at the cap
  // or a phrase in free prose gives insufficient evidence.
  const title=/^([A-Z][a-z]+(?: [A-Z][a-z]+){0,3})\s*(?=[.,:;(–—\-]|\n)/.exec(station);
  return title&&!/^(Time|Passengers|Inspection|Station|Maintenance|Bays|Action)$/.test(title[1])?[title[1]]:[];
}

function times(text) {
  return [...text.matchAll(/\b([01]?\d|2[0-3]):([0-5]\d)(?:\s*([ap])\.?m\.?)?\b/gi)].map(([,h,m,period])=>{
    const hour=period?Number(h)%12+(period.toLowerCase()==='p'?12:0):Number(h);
    return String(hour).padStart(2,'0')+':'+m;
  });
}

// Restrict a claim to one line. "Passengers: 8" and "Open bays: 1"
// on adjacent lines must not become a claim of eight open bays.
const passengers=/(?<![\d:])\b(\d+)[ \t]+(?:waiting[ \t]+)?passengers?\b(?![ \t]*[:=])|\bpassengers?(?:[ \t]+(?:count|waiting))?[ \t]*[:=][ \t]*(\d+)\b/gi;
const openBays=/(?<![\d:])\b(\d+)[ \t]+(?:open[ \t]+)?bays?\b(?![ \t]*[:=])|\b(?:open[ \t]+)?bays?(?:[ \t]+open)?[ \t]*[:=][ \t]*(\d+)\b/gi;
function counts(text,pattern,capped) {
  const values=[];
  for(const found of text.matchAll(pattern)) {
    // A label followed by the last digit of the output may be incomplete.
    if(found[2]&&capped&&found.index+found[0].length===text.length) continue;
    values.push(Number(found[1]??found[2]));
  }
  return values;
}

function repetitions(tokens,text) {
  // Long repeated phrases are diagnostic. The source contains intentional
  // boilerplate, so this is not itself an error count.
  const seen=new Set(),lines=new Set();
  let repeated16Grams=0,repeatedLines=0;
  for(let i=16;i<=tokens.length;i++) {
    const key=tokens.slice(i-16,i).join(',');
    if(seen.has(key)) repeated16Grams++;
    seen.add(key);
  }
  for(const line of text.split('\n').map(normalize).filter(s=>s.length>=32)) {
    if(lines.has(line)) repeatedLines++;
    lines.add(line);
  }
  return {total16Grams:Math.max(0,tokens.length-15),repeated16Grams,repeatedLines};
}

export function scoreHandover(fixture,row) {
  const {rows,expected}=keyFor(fixture.inputs.check);
  const {stop,tokens}=row;
  const capped=stop==='cap';
  if(!['cap','eog'].includes(stop)||!Array.isArray(tokens)||!tokens.length||
     tokens.length>fixture.cap||(capped&&tokens.length!==fixture.cap)||typeof row.text!=='string')
    throw Error('Invalid handover completion');
  const text=row.text.replace(/[*_\x60]/g,'').replace(/^[ \t]*[>#]+[ \t]*/gm,'');
  const parts=sections(text),claims=new Map(),duplicates=new Set(),unexpected=new Set();
  const names=Array.from(rows.values(),d=>d.station);
  const fields=Object.fromEntries(['station','time','passengers','openBays'].map(k=>
    [k,{correct:0,conflicting:0,unknown:0}]));
  for(const part of parts) {
    const {id,body}=part;
    if(!rows.has(id)) {unexpected.add(id);continue;}
    if(claims.has(id)) duplicates.add(id);
    const claim=claims.get(id)??{station:[],time:[],passengers:[],openBays:[],notes:[]};
    claim.station.push(...stationNames(body,names));
    claim.time.push(...times(body));
    const partial=capped&&part===parts.at(-1);
    claim.passengers.push(...counts(body,passengers,partial));
    claim.openBays.push(...counts(body,openBays,partial));
    claim.notes.push(normalize(body));
    claims.set(id,claim);
  }

  const missing=[],conflicts=[],partial=[];
  let fullyCorrect=0,complete=0,verbatimMaintenance=0,verbatimAction=0,actionCount=0;
  for(const [id,truth] of rows) {
    const claim=claims.get(id);
    if(!claim) missing.push(id);
    const unknown=[];
    let correct=0;
    for(const [field,summary] of Object.entries(fields)) {
      const observed=[...new Set(claim?.[field])];
      if(!observed.length) {
        summary.unknown++;
        unknown.push(field);
      } else if(observed.length===1&&observed[0]===truth[field]) {
        summary.correct++;
        correct++;
      } else {
        summary.conflicting++;
        conflicts.push({id,field,expected:truth[field],observed});
      }
    }
    if(claim&&unknown.length) partial.push({id,unknown});
    if(!unknown.length) complete++;
    if(correct===4) fullyCorrect++;
    if(claim?.notes.some(note=>note.includes(normalize(truth.maintenance)))) verbatimMaintenance++;
    if(truth.action) {
      actionCount++;
      if(claim?.notes.some(note=>note.includes(normalize(truth.action)))) verbatimAction++;
    }
  }
  for(const summary of Object.values(fields)) {
    const observed=summary.correct+summary.conflicting;
    summary.accuracy=observed?summary.correct/observed:null;
  }
  const order=parts.map(p=>p.id);
  return {kind:'moenet-handover-quality-v1',
    generation:{requested:fixture.cap,generated:tokens.length,stop,hitCap:capped},
    recovery:recoveryWords(text,expected),
    coverage:{expected:rows.size,mentioned:claims.size,complete,fullyCorrect,missing,partial,
      duplicates:[...duplicates],unexpected:[...unexpected],
      inOrder:order.length?order.every((id,i)=>i===0||id>order[i-1]):null},
    fields,conflicts,
    verbatim:{maintenance:verbatimMaintenance,maintenanceExpected:rows.size,
      action:verbatimAction,actionExpected:actionCount},
    repetition:repetitions(tokens,text)};
}
