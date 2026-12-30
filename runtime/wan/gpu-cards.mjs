// The cards a site may use. A card that is not listed is refused, and a listed
// one runs only the workers named here. Nothing is chosen in its place. To add a
// card, add a line. No other file names one, except the llama.cpp worker's own
// guard (native-backend.hpp) for a card that may also run `vulkan`.
//
// card      name in messages. Two cards with the same name count as equally fast
// site      windows or linux
// pci       vendor:device, read from Linux. The Vulkan name of some cards depends
//           on the driver version or on the VBIOS: an MI50 can call itself Radeon
//           VII. Where a card has no `pci`, `name` is matched instead
// workers   what the operator may choose with --backend
// backend   native library, and `arch`, the chip name which that library reports
// reserve   memory a native worker needs beside its own buffers, in MiB
// measure   no layer time is known, so a worker times the card before its first
//           session
const cards=[
  {card:'RTX 5090',site:'windows',name:/RTX 5090(?!\d)/,workers:['vulkan','native'],backend:'cuda',reserve:768},
  {card:'R9700',site:'linux',name:/R9700(?!\d)/,workers:['vulkan','native'],backend:'hip',arch:'gfx1201',reserve:768},
  // MI50, MI60, Radeon VII, Radeon Pro VII. The kernels depend on the chip only.
  // The reserve is the R9700's, not measured here.
  {card:'Vega 20',site:'linux',pci:/^1002:66a[0-47f]$/,workers:['native'],backend:'hip',arch:'gfx906',reserve:768,measure:true},
  {card:'Arc Pro B50',site:'linux',pci:/^8086:e212$/,workers:['native'],backend:'sycl',arch:'intel_gpu_bmg_g21',reserve:512,measure:true},
  {card:'Arc Pro B70',site:'linux',pci:/^8086:e223$/,workers:['native'],backend:'sycl',arch:'intel_gpu_bmg_g31',reserve:512,measure:true}
];
const defaultReserve=768;

export function gpuCard(gpu,site) {
  if(gpu?.type!=='GPU'||/Laptop/.test(gpu.name)) return undefined;
  return cards.find(c=>c.site===site&&(c.pci?c.pci.test(gpu.pciId):c.name.test(gpu.name)));
}

// The choice is one entry of siteChoice, {backend: 'vulkan' or 'native'}.
export function admitCard(gpu,site,device,{backend}={backend:'vulkan'}) {
  const found=gpuCard(gpu,site);
  if(!found) throw Error('Expected the correct discrete GPU at '+device);
  if(!found.workers.includes(backend))
    throw Error(device+' ('+gpu.name+') is a '+found.card+' card. It needs --backend native');
  return found;
}

// The native library and the chip it reports must be the ones that the PCI ID or
// the name stands for.
export function checkNative(gpu,site,{backend,arch}) {
  const found=gpuCard(gpu,site);
  if(!found) throw Error('Expected the correct discrete GPU at '+gpu.id);
  if(typeof arch!=='string'||!arch.trim()) throw Error('Missing native architecture for '+gpu.id);
  if(found.backend!==backend||(found.arch??arch)!==arch)
    throw Error('Native device for '+gpu.id+' ('+gpu.name+') is '+backend+' '+arch+'. Expected '+found.backend+' '+(found.arch??''));
  return found;
}

// Bytes that the planner adds for a worker. The other site knows a worker only by
// what it announced: its backend and, for a native one, the chip.
export function runtimeReserve({backend,arch}={}) {
  if(!backend||['vulkan','unreported'].includes(backend)) return 0;
  const found=cards.find(c=>c.backend===backend&&c.arch!==undefined&&c.arch===arch);
  return (found?.reserve??defaultReserve)*2**20;
}

// Layers are shared out by speed. Without timings only equal cards may be
// treated as equally fast.
export function requireTimings(devices,rows) {
  if(new Set(devices.map(d=>d.card)).size<2||devices.every(d=>d.layerMs!==undefined)) return;
  throw Error('Different GPU models ('+devices.map(d=>d.id+' '+d.card).join(', ')+') need measured times. '+
    'Supply --layer-ms for all of them'+(rows===16?', with 16-row costs such as Vulkan0=1.38:1.8':''));
}
