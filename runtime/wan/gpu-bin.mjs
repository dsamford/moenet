// Locate GPU executables relative to the installation. A bundle never
// falls back to the developer's cached engine when a file is missing.
import {existsSync} from 'node:fs';
import {homedir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';

export const installRoot=fileURLToPath(new URL('../../',import.meta.url));
export const bundleFile=join(installRoot,'bundle.json');

export function gpuBin(platform=process.platform) {
  if(existsSync(bundleFile)) return join(installRoot,'bin');
  if(platform==='win32') return join(installRoot,'.cache','wan-engine');
  if(platform==='linux') return join(homedir(),'.cache','moenet-phase0-vulkan','build','bin');
  if(platform==='darwin') return join(installRoot,'.cache','macos-native');
  throw Error('Moenet needs Windows x64, Linux x64 or a Mac with Apple Silicon');
}
