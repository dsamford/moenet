import {cost,residential,segmentRowBytes} from './network.mjs';

const direct=[-1,0,1,2,3,-1];
const viaCoordinator=[-1,0,-1,1,-1,2,-1,3,-1];

// The coordinator is -1. All transfers are sequential. Dynamic RTT surges
// are applied by the shaper, outside the controller's baseline estimate.
export function routeEdges(profile,chain) {
  if(typeof chain!=='boolean') throw Error('Expected a boolean chain mode');
  const {paths,workers,interWorkerRttMs}=profile;
  if(paths!==undefined) {
    if(!Array.isArray(paths)||paths.length!==4||!Array.isArray(workers)||workers.length!==4)
      throw Error('Expected four residential paths');
    const expected=residential(profile).paths;
    if(expected.some((path,i)=>Object.keys(path).some(k=>paths[i]?.[k]!==path[k])))
      throw Error('Residential path does not match endpoint rates or RTT');
  } else {
    cost(profile,{upBytes:0,downBytes:0}); // Validate uniform RTT and directional rates.
  }
  if(interWorkerRttMs!==undefined && (!Array.isArray(interWorkerRttMs)||interWorkerRttMs.length!==3||
      [0,1,2].some(i=>!Number.isFinite(interWorkerRttMs[i])||interWorkerRttMs[i]<0||interWorkerRttMs[i]>2000)))
    throw Error('Expected three valid inter-worker RTTs');

  const route=chain?direct:viaCoordinator;
  return route.slice(1).map((to,i)=>{
    const from=route[i];
    if(from===-1||to===-1) {
      const path=paths?.[from===-1?to:from]??profile;
      return {from,to,mbps:from===-1?path.upMbps:path.downMbps,delayMs:path.rttMs/2};
    }
    const sender=workers?.[from]??profile,receiver=workers?.[to]??profile;
    const up=sender.upMbps,down=receiver.downMbps;
    // A separate measured peer path may be faster than either endpoint's
    // local loopback connection to the coordinator.
    const mbps=paths&&profile.interWorkerMbps?profile.interWorkerMbps[from]:
      up===null?down:down===null?up:Math.min(up,down);
    // Without a measured peer RTT, assume the mean of both coordinator
    // RTTs. Each directed transfer pays half that estimated round trip.
    const rtt=interWorkerRttMs?.[from]??(sender.rttMs+receiver.rttMs)/2;
    return {from,to,mbps,delayMs:rtt/2};
  });
}

// Use raw MSG1 lengths for the adaptive policy. Bits / Mbps gives us.
export function routeCost(profile,chain) {
  let fixed=0,row=0;
  for(const {mbps,delayMs} of routeEdges(profile,chain)) {
    fixed+=delayMs*1000;
    if(mbps!==null) {
      fixed+=16*8/mbps;
      row+=segmentRowBytes*8/mbps;
    }
  }
  return {fixedUs:Math.round(fixed),rowUs:Math.round(row)};
}
