// What a loaded session really holds on each GPU. The planner's estimate can be
// too high or too low, and the next cold start measures again. A review that adds
// the estimate to the free bytes can therefore ask for a layout which the cold
// start refuses, load the same one again, and repeat that after every request.
//
// So count the drop in free bytes from the measurement before loading to the first
// review. More than the estimate can also mean that another program took memory
// meanwhile. Believe it only if the same layout showed it on two loads in a row.
// One value per session. It never replaces a measurement or an operator's limit.
export class ResidentMemory {
  #plan; #held; #last;

  // `cards` are the GPUs now, `loaded` the same ones as they were placed, in the
  // same order: {id,freeBytes,estimatedVramBytes}. Undefined for a GPU without
  // work of this session. Returns the free bytes to expect after unloading.
  unloaded(plan,cards,loaded) {
    if(this.#plan!==plan) {
      const layout=JSON.stringify([plan.layerCounts,plan.expertMoves,loaded.map(d=>d?.id)]);
      const before=this.#last?.layout===layout?this.#last.used:[];
      const used=loaded.map((d,i)=>!d?0:d.freeBytes===undefined?d.estimatedVramBytes:Math.max(0,d.freeBytes-cards[i].freeBytes));
      this.#held=used.map((n,i)=>loaded[i]?Math.min(n,Math.max(loaded[i].estimatedVramBytes,before[i]??0)):0);
      this.#plan=plan;
      this.#last={layout,used};
    }
    return cards.map((c,i)=>Math.min(c.totalBytes??Number.MAX_SAFE_INTEGER,c.freeBytes+this.#held[i]));
  }
}
