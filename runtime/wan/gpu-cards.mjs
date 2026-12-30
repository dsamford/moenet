// What is known about some cards. This is no list of allowed cards: any discrete
// GPU may work for which a native library reports kernels at the same PCI address.
// gpu-selftest.mjs checks it on the machine before its first session.
//
// card      name in messages. Two cards with the same name count as equally fast
// pci       vendor:device, from Linux or from NVIDIA's driver utility. The Vulkan name of some cards depends
//           on the driver version or on the VBIOS: an MI50 can call itself Radeon
//           VII. Where a card has no `pci`, `name` is matched instead
// backend   native library, and `arch`, the chip name which that library reports
// measure   no layer time is known, so the card is timed before its first session
// passed    driver and SHA-256 of the native library that ran complete sessions on
//           this card. Only these skip the self-test. A new library needs a new entry
const linux={hip:'773e58324aa1d5ae4cdd418a509bf66d6576fc2a67e0f242097073892b7769a2',
  cuda:'a4c3e338c9978f1fbde679ebf5e9d45a66e1089804893c6bad7efc58ad267bc2',
  sycl:'724c44b61b4b503e53c1785665103fef67cc63a0deb1f47c952ef93277cfd169'};
const cards=[
  {card:'RTX 5090',name:/RTX 5090(?! D| Laptop|\d)/,backend:'cuda',arch:'sm_120'},
  {card:'R9700',name:/R9700(?!\d)/,backend:'hip',arch:'gfx1201',passed:[['HIP 7',linux.hip]]},
  // MI50, MI60, Radeon VII, Radeon Pro VII. The kernels depend on the chip only.
  {card:'Vega 20',pci:/^1002:66a[0-47f]$/,backend:'hip',arch:'gfx906',measure:true},
  // Desktop cards only. The D and laptop models have other PCI IDs in NVIDIA's list:
  // https://download.nvidia.com/XFree86/Linux-x86_64/610.57.04/README/supportedchips.html
  {card:'RTX 5080',pci:/^10de:2c02$/,backend:'cuda',arch:'sm_120',measure:true},
  {card:'RTX 4090',pci:/^10de:2684$/,backend:'cuda',arch:'sm_89',measure:true,passed:[['CUDA 13',linux.cuda]]},
  {card:'Arc Pro B50',pci:/^8086:e212$/,backend:'sycl',arch:'intel_gpu_bmg_g21',measure:true,passed:[['1.18',linux.sycl]]},
  {card:'Arc Pro B70',pci:/^8086:e223$/,backend:'sycl',arch:'intel_gpu_bmg_g31',measure:true,passed:[['1.18',linux.sycl]]}
];
// Memory that a native worker needs beside its own buffers, in MiB, by chip. The
// other site knows a worker's chip but not its card, and must reserve the same.
const reserves={intel_gpu_bmg_g21:512,intel_gpu_bmg_g31:512},defaultReserve=768;

// The llama.cpp worker and decoder compare the card's name with the one compiled
// into native-backend.hpp. Say so before weights are loaded.
const vulkanBuilds={win32:/RTX 5090(?!\d)/,linux:/R9700(?!\d)/};

export function knownCard(gpu) {
  return cards.find(c=>c.pci?c.pci.test(gpu?.pciId):c.name.test(gpu?.name));
}

function requireDiscrete(gpu,device) {
  if(gpu?.type==='IGPU') throw Error(device+' ('+gpu.name+') is an integrated GPU. It shares the computer\'s memory, '+
    'so its free memory does not say whether the layers fit. Use a discrete GPU');
  if(gpu?.type!=='GPU') throw Error('Expected a discrete GPU at '+device);
}

// The choice is one entry of siteChoice, {backend: 'vulkan' or 'native'}. The first
// coordinator card also runs the decoder. `platform` is that of the machine which
// holds the card. Leave it out where only a plan is checked.
export function admitCard(gpu,device,{backend}={backend:'vulkan'},{platform,decoder=false}={}) {
  requireDiscrete(gpu,device);
  const known=knownCard(gpu),built=vulkanBuilds[platform];
  if(built&&(backend==='vulkan'||decoder)&&(!built.test(gpu.name)||/Laptop/.test(gpu.name)))
    throw Error(device+' ('+gpu.name+') cannot run '+(decoder?'the coordinator\'s decoder':'the Vulkan worker')+' of this release'+
      (decoder?'. Choose another card with --coordinator-device':'. It needs --backend native'));
  // A card without an entry is timed, and equal names count as one model.
  return known??{card:gpu.name,measure:true};
}

// A known card must report the library and chip that its PCI ID or name stands for.
// For any other card the library itself says whether it has kernels for the chip.
export function checkNative(gpu,{backend,arch}) {
  requireDiscrete(gpu,gpu?.id);
  if(typeof arch!=='string'||!arch.trim()) throw Error('Missing native architecture for '+gpu.id);
  const known=knownCard(gpu);
  if(known&&(known.backend!==backend||known.arch!==arch))
    throw Error('Native device for '+gpu.id+' ('+gpu.name+') is '+backend+' '+arch+'. Expected '+known.backend+' '+known.arch);
  return known??{card:gpu.name,measure:true};
}

// This chip ran complete sessions with this driver version and this very library.
export function hasPassed(gpu,{backend,arch,driver,sha256}) {
  const known=knownCard(gpu);
  return known?.backend===backend&&known.arch===arch&&Boolean(known.passed?.some(([version,library])=>
    library===sha256?.library&&driver?.startsWith(version)&&!/^\d/.test(driver.slice(version.length))));
}

// Bytes that the planner adds for a worker. The other site knows a worker only by
// what it announced: its backend and, for a native one, the chip.
export function runtimeReserve({backend,arch}={}) {
  if(!backend||['vulkan','unreported'].includes(backend)) return 0;
  return (Object.hasOwn(reserves,arch??'')?reserves[arch]:defaultReserve)*2**20;
}

// Layers are shared out by speed. Without timings only equal cards may be
// treated as equally fast.
export function requireTimings(devices,rows) {
  if(new Set(devices.map(d=>d.card)).size<2||devices.every(d=>d.layerMs!==undefined)) return;
  throw Error('Different GPU models ('+devices.map(d=>d.id+' '+d.card).join(', ')+') need measured times. '+
    'Supply --layer-ms for all of them'+(rows===16?', with 16-row costs such as Vulkan0=1.38:1.8':''));
}
