// The card that the launcher checked. A llama.cpp program opens no other one, even
// if the device numbers changed in between.
export function cardEnvironment({name,deviceId}) {
  if(typeof name!=='string'||!name) throw Error('Missing GPU name');
  return {MOENET_GPU_NAME:name,...(deviceId&&{MOENET_GPU_PCI:deviceId})};
}

export function gpuTimingEnabled(source=process.env) {
  return source.MOENET_GPU_TIMING!=='0';
}

export function nativeEnvironment(strictDevice,source=process.env,platform=process.platform) {
  const env={...source};
  const windowsGpu=strictDevice!==undefined&&platform==='win32';
  const preferVram=windowsGpu&&source.MOENET_GPU_VRAM!=='0';
  for(const key of Object.keys(env)) {
    if(/^(MOENET_|MNB_|LLAMA_|GGML_RPC_|GGML_SCHED_DEBUG)/i.test(key)) delete env[key];
    // b13735 checks presence, so "0" would still enable host fallback.
    // A Windows environment can contain any casing of these names.
    if(preferVram&&/^GGML_VK_(ALLOW_SYSMEM_FALLBACK|PREFER_HOST_MEMORY|ENABLE_MEMORY_PRIORITY|DISABLE_HOST_VISIBLE_VIDMEM)$/i.test(key))
      delete env[key];
  }
  Object.assign(env,{OMP_WAIT_POLICY:'PASSIVE',KMP_BLOCKTIME:'0'});
  if(strictDevice!==undefined) env.MOENET_STRICT_GPU=strictDevice;
  if(strictDevice!==undefined&&source.MOENET_GPU_SHADERS==='1') env.MOENET_GPU_SHADERS='1';
  // Off switch for comparisons. b13735 then sets its graph up again on every new row count.
  if(strictDevice!==undefined&&source.MOENET_ROW_GRAPHS==='0') env.MOENET_ROW_GRAPHS='0';
  // Off switch: Intel workers otherwise touch an idle card every 50 ms for up to 0.9 s after a batch.
  if(strictDevice!==undefined&&source.MOENET_GPU_KEEP_AWAKE==='0') env.MOENET_GPU_KEEP_AWAKE='0';
  if(preferVram) {
    env.GGML_VK_ENABLE_MEMORY_PRIORITY='1';
    env.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1';
  }
  if(windowsGpu&&gpuTimingEnabled(source)) env.MOENET_GPU_TIMING='1';
  return env;
}
