// Source identities and aligned tensor payloads, not live GPU profiles.
// Derivation and the pinned primary sources are in docs/mistral-5-flash.md.
// One Windows coordinator plus at most 12 remote GPUs across all sites.
// The subset solver may consider up to 2^12 - 1 nonempty rosters. Flash
// uses one process per GPU and does not use Nano's registration slots.
export const flashMaxRemote=12;
export const flashId='mistral-5-flash-mxfp4';
export const flashRepo='ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF';
export const flashRevision='0ae3ff0111b4c61970dbc979d863cb626a465179';
export const flashLicense=Object.freeze({file:'LICENSE.md',bytes:3010,sha256:'6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b'});
export const flashFiles=Object.freeze([
  {
    "file": "NemoChonk-Flash-422B-A24B-Preview-MXFP4-00001-of-00003.gguf",
    "bytes": 98845376256,
    "sha256": "b99aee8b758e19103b687a1f8404d747ce7c7a60214745b8b0235cc3b8cbc4e9",
    "headerBytes": 19185408,
    "headerSha256": "317a253beffee12a718a9c63a243a6082c1a9fc738a13bed13c6ac916272769f"
  },
  {
    "file": "NemoChonk-Flash-422B-A24B-Preview-MXFP4-00002-of-00003.gguf",
    "bytes": 98826193664,
    "sha256": "7e22b353c5f738161ba0a637bef88ecda761139e3ab076f176ceeb63828cbed6",
    "headerBytes": 2816,
    "headerSha256": "bea6f6740fa2c793416349bfea5d46782ec4a7b1549f66b45a70165d386fdcf6"
  },
  {
    "file": "NemoChonk-Flash-422B-A24B-Preview-MXFP4-00003-of-00003.gguf",
    "bytes": 35673117280,
    "sha256": "b26ae2e422fd06e88257489a2d2ae50cda6ad30cd44469837f7098b9dd18e8b8",
    "headerBytes": 102720,
    "headerSha256": "b3b077b48c397257663412349a30af8412bae7b576775743876cf2b7ab5e5a67"
  },
  {
    "file": "mtp-NemoChonk-Flash-422B-A24B-Preview-MXFP4.gguf",
    "bytes": 9437354304,
    "sha256": "93dcf84e61e6549af0ecdb3f218a8ad85c6e13410ad28ffb0d6078e63e4ebf02",
    "headerBytes": 19184960,
    "headerSha256": "6c5c923703f818b96ab5309a0424108f6bfe5b27d21ab1886a77b88580ab53e7"
  }
].map(Object.freeze));
export const flashRouted=Object.freeze([3,4,5,7,8,9,11,12,13,15,16,17,19,20,21,23,24,25,27,28,29,30,32,33,34,36,37,38,40,41,42,44,45,46,48,49]);
export const flashSparse=Object.freeze([3,7,11,15,19,23,27,32,36,40,44,48]);
const blockBytes=Object.freeze([
  470226432,470226432,200588704,6213381344,6305812000,6305812000,
  200588704,6213381344,6305812000,6305812000,200588704,6213381344,
  6305812000,6305812000,200588704,6213381344,6305812000,6305812000,
  200588704,6213381344,6305812000,6305812000,200588704,6213381344,
  6305812000,6305812000,200588704,6213381344,6305812000,6305812000,
  6305812000,200588704,6213381344,6305812000,6305812000,200588704,
  6213381344,6305812000,6305812000,200588704,6213381344,6305812000,
  6305812000,200588704,6213381344,6305812000,6305812000,200588704,
  6213381344,6305812000,470226432,470226432
]);
export const flashSpineBytes=4278380960; // token embeddings, output projection and blocks 0–2
export const flashTailBytes=940475424; // blocks 50–51, final read and norm
export const flashGeometry=Object.freeze({
  context:1048576,width:5632,streams:3,vocab:262144,blocks:52,
  experts:512,topK:10,shared:1,latent:1536,expertWidth:7168,
  kvHeads:1,headDim:256,indexDim:128,indexTopK:2048,
  gdpHeads:40,gdpKey:128,gdpValue:64,convWidth:28160,convKernel:4,mtpDepth:3
});

export function flashBlocks(index) {
  if(!Number.isInteger(index)||index<0||index>=flashRouted.length) throw Error('Invalid Flash layer index');
  const start=flashRouted[index],end=flashRouted[index+1]??50;
  return Array.from({length:end-start},(_,i)=>start+i);
}
export const flashLayerBytes=Object.freeze(flashRouted.map((_,i)=>
  flashBlocks(i).reduce((n,b)=>n+blockBytes[b],0)));
