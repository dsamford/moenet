// Full GGML CUDA draft on the pinned 5090 coordinator. See PEER-DRAFT.md.
// Per round, SHA-256 covers LE [token, best, runner-up] triples followed
// by the normalized FP32 hidden states for each proposed position.
import assert from 'node:assert/strict';
const reference={
  "nano": [
    {
      "tokens": [
        1322,
        1044,
        1413,
        12957,
        1032,
        1051,
        1068
      ],
      "gaps": [
        323,
        910,
        3621,
        481,
        1152,
        208,
        3907
      ],
      "sha256": "b7df73f2f5a5ba813b347669a46f8b877d40b3bd1ab9913689942304e49ce5e5"
    },
    {
      "tokens": [
        1102
      ],
      "gaps": [
        47
      ],
      "sha256": "df0dc58e923f42cd2802bd5ca9180cb42ac04b06c5e905397940f5f318f1ae07"
    },
    {
      "tokens": [
        1032,
        1057,
        1032
      ],
      "gaps": [
        3047,
        87,
        4723
      ],
      "sha256": "4995d114a6be4ff5a63c5a5f51537b94af3f7c61ada28dcbada35ae1871ec883"
    },
    {
      "tokens": [
        24220,
        7673
      ],
      "gaps": [
        419,
        1090
      ],
      "sha256": "8cd4dff64615eb3a8fd260a89b89fdbc03eaf1ceeeead792c3795f2000562c56"
    }
  ],
  "flash": [
    {
      "tokens": [
        1115,
        1032,
        1049,
        1046,
        1372,
        1010,
        1284
      ],
      "gaps": [
        1716,
        408,
        228,
        336,
        1246,
        155,
        2127
      ],
      "sha256": "c5103dd0ce39b706436d3db123363ef0cf13cb2fa23aa1998e5cfdac3fb52049"
    },
    {
      "tokens": [
        1044
      ],
      "gaps": [
        1193
      ],
      "sha256": "6353108b152e8e9d39d8e9c19c2356829448ebe444b13e42a1f522f2d5b30aae"
    },
    {
      "tokens": [
        12957,
        1388,
        3346
      ],
      "gaps": [
        242,
        825,
        188
      ],
      "sha256": "233103dea86df6bad10014b3e2c966cf9dca2acc9f47f29f7dd6943ca7cc9475"
    },
    {
      "tokens": [
        1047,
        2
      ],
      "gaps": [
        388,
        1021
      ],
      "sha256": "b7af767b1b882d5dd962d4fa2081107a1a1dd4dab051b949ca5fae6fb5416e2d"
    }
  ]
};
export function compareGraph(family,rounds){
  const expected=reference[family];
  assert.equal(rounds.length,expected.length);
  let tokens=0,matchingTokens=0,matchingGaps=0,matchingHashes=0;
  for(const [i,control] of expected.entries()){
    const r=rounds[i];
    assert.equal(r.tokens.length,control.tokens.length);
    assert.equal(r.gaps.length,control.gaps.length);
    for(const [j,t] of control.tokens.entries()){
      tokens++;
      matchingTokens+=Number(t===r.tokens[j]);
      matchingGaps+=Number(control.gaps[j]===r.gaps[j]);
    }
    matchingHashes+=Number(control.sha256===r.sha256);
  }
  return {tokens,matchingTokens,matchingGaps,matchingHashes,rounds:rounds.length,
    exact:matchingHashes===rounds.length&&matchingTokens===tokens&&matchingGaps===tokens};
}
