// Package only the tagged Git tree. Never walk a working model/cache directory.
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createReadStream} from 'node:fs';
import {mkdir,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
const git=(...args)=>execFileSync('git',args,{encoding:'utf8',windowsHide:true}).trim();
const tag=process.argv[2];
if(!/^v\d+\.\d+\.\d+(?:-[a-z]+\.\d+)?$/.test(tag)) throw Error('Pass a release tag such as v0.1.0-alpha.12');
const ref='refs/tags/'+tag;
const oid=git('rev-parse','--verify',ref+'^{commit}');
if(git('rev-parse','HEAD')!==oid) throw Error('Check out the tag to package');
if(JSON.parse(git('show',oid+':package.json')).version!==tag.slice(1)) throw Error('Release version mismatch');
const paths=git('ls-tree','--name-only','-r',oid).split('\n');
for(const name of ['tools/brief-renderer.mjs','tools/compliant-handover.mjs','tools/history-workloads.mjs','tools/quality-cases.mjs','tools/gpu-quality-suite.mjs','docs/gpu-quality-suite.md',
  'docs/verified-ahead.md','docs/wan-cost.md','tools/wan-fit.mjs',
  'LICENSE','THIRD_PARTY_NOTICES.md','README.md','docs/gpu-sites.md',
  'RELEASE.md','docs/linux-vulkan.md','docs/gpu-quickstart.md','docs/layer-files.md','docs/late-shaders.md','runtime/wan/shader-log.hpp','runtime/wan/state-ring.hpp','runtime/wan/digest.hpp','runtime/wan/best-score.hpp','tools/gpu-setup.mjs','tools/gpu-registration.mjs','tools/gpu-quality.mjs','tools/gpu-benchmark.mjs',
  'packaging/moenet','packaging/moenet.cmd','tools/package-binaries.py','tools/download_gguf.py','tools/mxfp4-reference.mjs',
  'runtime/wan/wan-history.hpp','runtime/wan/wan-history.mjs','tools/gpu-return-comparison.mjs','docs/gpu-return-comparison.md',
  'runtime/wan/wan-marginal.hpp','runtime/wan/wan-marginal.mjs','runtime/wan/gpu-experiment.mjs',
  'runtime/wan/wan-cost.hpp','runtime/wan/wan-cost.mjs',
  'tools/expert-report.mjs','tools/expert-totals.mjs','docs/expert-coordinator.md',
  'runtime/wan/resident-experts.mjs','tools/resident-planner.mjs','tools/resident-demand.mjs',
  'runtime/wan/joined-rows.mjs','runtime/wan/prefill-capacity.mjs','runtime/wan/phase-costs.mjs','runtime/wan/phase-samples.mjs','runtime/wan/automatic-costs.mjs',
  'runtime/wan/nano-split.mjs','runtime/wan/nano-split-layout.mjs','runtime/wan/expert-pool.mjs',
  'runtime/wan/flash-pools.mjs', 'runtime/wan/resident-exact.mjs', 'tools/resident-exact.mjs',
  'runtime/wan/hierarchical-placement.mjs',
  'runtime/wan/border-cost.mjs','docs/hierarchical-placement.md','runtime/wan/placement-topology.mjs','runtime/wan/flash-assignment.mjs','runtime/wan/private-price-cost.mjs',
  'tools/expert-place.mjs', 'docs/expert-pools.md',
  'runtime/wan/border.mjs','runtime/wan/private-experts.mjs','runtime/wan/flash-private-plan.mjs','runtime/wan/nano-private-plan.mjs','tools/private-experts.mjs',
  'runtime/wan/private-prices.mjs','runtime/wan/private-search.mjs','tools/private-prices.mjs','docs/private-experts.md',
  'runtime/wan/private-list-file.mjs','runtime/wan/private-quotes.mjs','runtime/wan/nano-private-search.mjs',
  'tools/private-nano.mjs','runtime/wan/placement-topology.mjs',
  'tools/expert-inspect.mjs','tools/expert-profile.mjs','tools/expert-pairs.mjs','tools/expert-stability.mjs',
  'tools/nano-profile.json','docs/resident-experts.md',
  'runtime/wan/cuda-coordinator.mjs','runtime/wan/build-coordinator.ps1','docs/cuda-coordinator.md',
  'runtime/wan/cuda-draft-graph.mjs','runtime/backend/cuda/draft/native.cu',
  'runtime/backend/cuda/draft/head.cuh','runtime/backend/cuda/draft/input.cuh',
  'tools/cuda-lab/verify.mjs','tools/cuda-lab/compare.mjs',
  'runtime/wan/gpu-discovery.mjs','runtime/wan/elastic-placement.mjs','runtime/wan/elastic-pool.mjs','runtime/wan/resident-memory.mjs','runtime/wan/own-prompt.mjs','docs/own-prompts.md','runtime/wan/gpu-native.mjs','runtime/wan/gpu-cards.mjs','runtime/wan/gpu-selftest.mjs','runtime/backend/moenet_backend.h','runtime/backend/build-linux.sh','runtime/backend/linux.Dockerfile','runtime/backend/sycl/build-linux.sh','runtime/backend/sycl/linux.Dockerfile','docs/native-sycl.md','runtime/backend/cuda/build.ps1','runtime/backend/cuda/build.sh','runtime/backend/cuda/build-linux.sh','docs/native-backends.md','docs/native-windows.md','docs/macos-worker.md','tools/package-macos.mjs','runtime/backend/build-macos.sh','runtime/wan/gpu-list.mjs','docs/mi50.md','runtime/wan/gpu-cards.mjs',
  'tools/gpu-replay.mjs','tools/gpu-replay-compare.mjs','tools/gpu-telemetry.mjs','tools/gpu-report.mjs','runtime/wan/run-report.mjs','runtime/wan/link-class.mjs','runtime/wan/link-format.mjs','runtime/wan/run-sampler.mjs','tools/gpu-draft-opportunities.mjs','docs/gpu-depth-experiments.md','docs/gpu-telemetry.md',
  'runtime/wan/wan-depth.hpp','runtime/wan/wan-depth.mjs','runtime/wan/gpu-model.mjs','runtime/wan/lanes.mjs','docs/mixed-gpu-placement.md','docs/elastic-host.md','docs/layer-files.md','tools/gpu-cli.mjs','runtime/wan/gpu-transfer.mjs','tools/gpu-sites.mjs','tools/gpu-plan.mjs','tools/gpu-chain-plan.mjs','tools/gpu-chain-session.mjs','tools/gpu-peer-links.mjs','tools/gpu-layers.mjs','runtime/wan/heartbeat.mjs','runtime/wan/peer-link.mjs','docs/more-machines.md','docs/fetch-models.md','tools/gpu-share.mjs','runtime/wan/model-share.mjs','tools/link-check.mjs','runtime/wan/layer-files.mjs','runtime/wan/layer-hashes.mjs',
  'examples/gpu-linux.json','examples/gpu-windows.json','examples/gpu-linux-2gpu.json','examples/gpu-windows-2gpu.json']) {
  if(!paths.includes(name)) throw Error('Missing release file '+name);
}
for(const name of paths) {
  if(/(^|\/)(?:\.cache|build(?:-[^/]+)?(?=\/)|\.env[^/]*|node_modules|deploy|authority|worker-tls|control\.json|enrollment\.json|dist|results\/local)(\/|$)|\.(?:gguf|safetensors|pem|pfx|p12|crt|cer|key|csr|srl|exe|so|lib|bin|dll|pdb|obj|log|local\.json)$/i.test(name))
    throw Error('Non-source release file '+name);
}
const dir=join('dist',tag);
await mkdir('dist',{recursive:true});
await mkdir(dir);
const lines=[];
for(const format of ['zip','tar.gz']) {
  const file='moenet-'+tag+'-source.'+format;
  const target=join(dir,file);
  git('archive','--format='+format,'--prefix=moenet-'+tag+'/','--output='+target,oid);
  const hash=createHash('sha256');
  for await (const block of createReadStream(target)) hash.update(block);
  lines.push(hash.digest('hex')+'  '+file);
}
await writeFile(join(dir,'SHA256SUMS'),lines.join('\n')+'\n',{flag:'wx'});
console.log(oid,dir,lines);
