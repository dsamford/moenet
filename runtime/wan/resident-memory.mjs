// A fixed two-site plan only publishes ordinals and budgets. Keep a snapshot of
// the probe's physical bindings off the plan and out of reports, even when the
// free-memory cushion replaces the device rows. Every host starts at Vulkan0.
const bindings=new WeakMap();
const scalar=value=>typeof value==='string'||Number.isSafeInteger(value)?value:null;
const slot=d=>JSON.stringify([d?.machine,d?.box,d?.site,d?.pci??d?.deviceId,d?.id].map(scalar));

export function bindResidentLayout(plan,devices) {
  bindings.set(plan,devices.map(slot));
  return plan;
}

export function matchesResidentSlot(plan,i,device) {
  const slots=bindings.get(plan);
  return !slots||slots[i]===slot(device);
}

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
  #plan; #held; #last; #before;

  // `cards` are the GPUs now: {id,freeBytes,totalBytes}. `loaded` has for each of
  // them the entry of `placed` that is loaded there, or undefined for a GPU without
  // work of this session. `placed` are the GPUs of the placement in its own order,
  // with their free bytes before loading. The list of cards can change between two
  // reviews, a placement can't. So keep every value by the place in the placement.
  // Returns the free bytes to expect after unloading.
  unloaded(plan,cards,loaded,placed=loaded) {
    if(this.#plan!==plan) {
      // Two loads are comparable only with the same layers and experts on the same physical GPUs.
      // Every machine counts its Vulkan devices from 0.
      const layout=JSON.stringify([plan.layerCounts,plan.expertMoves,bindings.get(plan)??placed.map(slot)]);
      this.#before=this.#last?.layout===layout?this.#last.used:[];
      this.#plan=plan;
      this.#held=[];
      this.#last={layout,used:[]};
    }
    return cards.map((c,i)=>{
      const d=loaded[i],at=placed.indexOf(d);
      if(!d||at<0) return c.freeBytes;
      if(this.#held[at]===undefined) {
        const used=d.freeBytes===undefined?d.estimatedVramBytes:Math.max(0,d.freeBytes-c.freeBytes);
        this.#held[at]=Math.min(used,Math.max(d.estimatedVramBytes,this.#before[at]??0));
        this.#last.used[at]=used;
      }
      return Math.min(c.totalBytes??Number.MAX_SAFE_INTEGER,c.freeBytes+this.#held[at]);
    });
  }
}
