// Derived by flashPartitionPins() from the four header-digest pins in
// flash-model.mjs. The table holds tensor count, header bytes and SHA-256
// of each emitted GGUF header, in layout order (spine, 36 layers, tail).
// These public pins establish offsets, never payload authenticity.
import {isDeepStrictEqual} from 'node:util';
import {flashBlocks,flashFiles,flashId,flashLayerBytes,flashLicense,flashRevision,flashRouted,
  flashGeometry as g,flashSpineBytes,flashTailBytes} from './flash-model.mjs';

const headers=[
  [59,19187200,'11f9b128e0e9a4f25b5c11fc6d6fc613429f7426e4c76a4faed6e56e22016a55'],
  [30,19185056,'ee3994d5066c9d4554402d1e30eebaf4952ff2a22d83e6dc5eec45a18685b4e2'],
  [30,19185024,'e109d47bbcec75e4e21d6c00611236312846c6b32bcebfd5fe50188991bea1ac'],
  [45,19186176,'0b81890cd0db3684be792c61811b17c8e04ecdc64591a2d13d8ad787ea0f7378'],
  [30,19185056,'5b76c287703aa6455affbb8e6d8d55102fa6feda316910820a39a681ccb0df1f'],
  [30,19185024,'3ae3da8a04b9700484f24ad353562035694c1036a0e9a36dc8f7be9c22f90f4b'],
  [45,19186208,'9929391d24ef7318dc92b690b727ca5e56495830f06462a46cbfd6cced5586de'],
  [30,19185088,'ee989a53738c19053f44d4d970bdd2211371e952f37fa4cf51e6693e6c23295a'],
  [30,19185056,'44fdaa2a5ed0edeaf5b81913484364b1ca3f22285efb50fe40d1fcc077a1cc7f'],
  [45,19186240,'c9e17a9ba6fb1fec4d06f5debf1807912c8944f62fc1570a58bc0666824d0147'],
  [30,19185088,'e81982b7c97efe56796c8d9e082acd43b65b011196a9d7b96d160b15750b0010'],
  [30,19185056,'3387c2d880de81a8cca258285fc96beea49511bf51f8bafb9ae978148b48b967'],
  [45,19186240,'51fd1e524ff58fc4a6a6f1adc0505a5cd241c4e26a32a79b3a897f2b8b083a0f'],
  [30,19185088,'f18e6b7040d107e069e26c4c32370c5c6eb4c9544efce9cf1dbc51a1c85e5253'],
  [30,19185056,'0b1000c7becb045ef3b755b8d406df51593576e8bed313f340f7b864b2203e3d'],
  [45,19186240,'886860e11c4f027583293c7881cb10de8c780993256e6e2931cc7dcd5f9c1c22'],
  [30,19185088,'ae42080db986991deab20a167dd007a0fc8afe08a068a61ad8516e8b2ea8f840'],
  [30,19185056,'21fb6a73f6c5c619636ad1f15ed06b6be1ccbffec9c367a974dd4a49985b51cf'],
  [45,19186240,'b68550ba7538abdc227fdc6afe0691c78f24018f1ada8ca5522805a8395dbacd'],
  [30,19185088,'a0751801cc0e70268f559ddb0482dbedfeaea4564878875c5931c10ae540b189'],
  [30,19185056,'d69c50b5cb434495f2cd6896b005780c50f8b237c2046929a9f9aa9fd0181c56'],
  [30,19185056,'472f7f5dbe148f943ab4b5d2f2454bea2f78f13ff6078bd93e2c42f0ebc6b9b7'],
  [45,19186240,'114b47cfb446260bb75ce8c08a36ce7395467e0f337580af8edef3f8aaac21fc'],
  [30,19185088,'e459f8b94f0c647e2e7c22ac09f64b53a83909e3fa4292e6aa9bfbaf5b383da0'],
  [30,19185056,'28a11cb88d0ac7d92e2779f4524681951841e6dda6513fbc1c47ff8802ac233f'],
  [45,19186240,'2d3d23148795391f6da0f35b19073819efbca888f3a333bcfb8d55bbbc8cdac9'],
  [30,19185088,'9f7de7a78bd03c562b3a5cbb34ace8e150e2b9fe78ec4259a6747172b2180723'],
  [30,19185056,'5e0a5a65675854f8df6e8ffb9e040c61244809111361f90c3048a11bbafbe1f2'],
  [45,19186240,'883b2d0028cc8d920811cecc1a121c390cbb96be7db50ed8702bdc81c1e5dd75'],
  [30,19185088,'0911e284b4dacafb9e5809e9785bac7d98bd4240fb9e43234e7c617a7e853b27'],
  [30,19185056,'bfa1f7e209f94db5431ce77e891972005206e567595760a08c1342213f62c2cd'],
  [45,19186240,'13ed6fd6b5515252b5ace23e7c9f30dd2383e135f76179f297c6b5a299f2f79c'],
  [30,19185088,'02c0242e1e6560a456a0119e729eaef9069e1eb36f41ab27a57ac5766c810eff'],
  [30,19185056,'0e88f5719ea9f5f4246899986b5c253c8ceffdd65663747b2896c411c36bbb59'],
  [45,19186240,'5fd37b69997f4839cafaa211419c436525c99c0cd8d61f20cc079657b1fe3d28'],
  [30,19185088,'5d55ab995aea04cf6df6de731627f9c7e898775a29016ae179523cc5ddc46db2'],
  [30,19185056,'bb383e13b7f6623815136619151931ae52d709524de02e1cef00c39c217a7d2a'],
  [44,19186080,'ae9bc37653bee8e4a1310861944d47ff4014e44a8040a6aa209ebb086e0d497b']
];

export const expertMatrixBytes=g.latent*g.expertWidth/32*17;

function pin(i,file,blocks,payload) {
  const [tensors,headerBytes,headerSha256]=headers[i];
  return {file,blocks:Object.freeze(blocks),payload,tensors,headerBytes,headerSha256,bytes:payload+headerBytes};
}

export const flashPins=Object.freeze({
  spine:Object.freeze(pin(0,'flash-spine.gguf',[0,1,2],flashSpineBytes)),
  layers:Object.freeze(flashRouted.map((routed,i)=>{
    const layer=i+1,file='flash-layer-'+String(layer).padStart(2,'0')+'.gguf';
    const item=pin(layer,file,flashBlocks(i),flashLayerBytes[i]);
    const upOffset=item.headerBytes,downOffset=upOffset+expertMatrixBytes*g.experts;
    return Object.freeze({...item,layer,routed,upOffset,downOffset});
  })),
  tail:Object.freeze(pin(headers.length-1,'flash-tail.gguf',[50,51],flashTailBytes)),
  mtp:flashFiles[3]
});

// Check a materialized flash-layout.json, including every partition name,
// range, size and source pin. The caller must authenticate the manifest
// and verify its output digests before accepting model files for service.
export function checkFlashManifest(m) {
  const license={...flashLicense,file:'MISTRAL-LICENSE.md'};
  if(m?.kind!=='moenet-flash-layout-v1'||m.profile!==flashId||m.revision!==flashRevision||
     !isDeepStrictEqual(m.sources,flashFiles)||!isDeepStrictEqual(m.license,license)||
     !isDeepStrictEqual(m.mtp,flashPins.mtp)||!Array.isArray(m.layers)||m.layers.length!==flashRouted.length)
    throw Error('Invalid Flash partition manifest');
  const files=[m.spine,...m.layers,m.tail];
  let bytes=license.bytes+m.mtp.bytes;
  for(const [i,p] of [flashPins.spine,...flashPins.layers,flashPins.tail].entries()) {
    const {headerBytes,headerSha256,upOffset,downOffset,...expected}=p;
    const {sha256,...file}=files[i]??{};
    if(typeof sha256!=='string'||!/^[a-f0-9]{64}$/.test(sha256)||!isDeepStrictEqual(file,expected))
      throw Error('Wrong Flash partition or digest for '+p.file);
    bytes+=p.bytes;
  }
  if(m.outputBytes!==bytes) throw Error('Invalid Flash output byte count');
  return m;
}
