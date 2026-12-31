export const cases=[
 {id:'dependency',cap:170,body:'Jobs run on unlimited workers from minute 0. A takes 4 minutes, B takes 6. C takes 5 after A, D takes 2 after both A and B, E takes 3 after both C and D. What is the earliest finish time and critical path? If B instead takes 9 minutes, recompute both. Explain the overlap in under 65 words.'},
 {id:'python',cap:165,body:'Trace this Python code. What exact list is printed? Change just the lambda line so it prints [0, 1, 4, 9]. Explain the original behavior and the fix in under 60 words.\nfs = []\nfor i in range(4):\n    fs.append(lambda: i*i)\nprint([f() for f in fs])'},
 {id:'packing',cap:180,body:'An expedition needs at least 74 water filters. A sealed box of 12 weighs 5 kg. A sealed box of 7 weighs 3 kg. At most four 12-packs are available. Minimize total weight, then excess filters. Give both box counts, total filters and weight. Prove optimality by listing the minimum weight for each possible count of 12-packs. Use under 75 words.'},
 {id:'routing',cap:185,body:'A mail sorter labels 8% of parcels fragile. Of the fragile parcels 75% require padding. Of the others 5% require padding. Among all parcels requiring padding, what percentage are labeled fragile, to one decimal place? A colleague claims 75%. Explain their error using an example with 10,000 parcels, in under 75 words.'},
 {id:'race',cap:185,body:'A parcel locker has one free slot. Two clients concurrently call reserve(). Each reads free=1, checks free>0, then writes free=0 and returns success. Give a possible interleaving, the final count, and a one-statement SQL update that prevents overselling on a row selected by id. How should the caller detect a failed reservation? Answer in under 80 words.'},
 {id:'handover',cap:185,body:'Write a handover in exactly two sentences for the night dispatcher. At 19:00 dispatch assigned train 47 to track 2 at 21:10. At 19:20 a signed order moved it to track 5 at 21:35. At 19:25 a passenger guessed track 3. Kai must inspect the assigned track 15 minutes before arrival. State only the final train, track, arrival, inspector, inspection time and why the passenger report does not control.'}
];
export function instruct(body,normalChat=false){
  return '[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]'+body+'[/INST]'+(normalChat?'':'[THINK][/THINK]');
}
// Give the three previously capped answers priority without changing the questions.
export const longer=[0,2,3,1,4,5].map(i=>({...cases[i],cap:2048}));
