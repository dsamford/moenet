// Fetches the test vectors of Project Wycheproof (Apache 2.0, 6 MB) at one
// fixed revision and checks their digests.
// node vectors.mjs FOLDER
import {createHash} from 'node:crypto';
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {join} from 'node:path';

const revision = 'cb2308fa39a7451e03405ef4796d62dc9924d82d';
const files = {
  aes_gcm: '985e5ecc172e181eaf49e89508b9470dcf478002eb7e8559c707eb42dc97dfe7',
  hkdf_sha384: '69ff6ea3657bb9c1b8cdffbbb4e7832353d08fd15c0d9997b03f7a6b180e3678',
  hmac_sha384: '28b9776e979dd755d852ca471043ea6cedce8b15f7a28abdf6ea9efd982b43c0',
  mldsa_65_sign_seed: 'e26b2bb9ab8d45ed570ba6828c7e40b6fa3e1545bb8bc2c449c77531760133e0',
  mldsa_65_verify: '1ca235f61928421a173a171780beb00264ae9155dc33c52a11e1766cc7979034',
  mlkem_768_encaps: '9d4381f94c40853bba430245b94968b7390d9175aacd9f1ae4e250a71c78b713',
  mlkem_768_keygen_seed: 'fde5abe284396f4cb3c4610b90d680f0b57782e94c3365c97aee59e24881ebe4',
  mlkem_768: 'c59c067ae794c343df575dd90f6f7458f51881b11a22d6e9d8677c8d9ee21e90',
  x25519: '35c3f5231cf25cc640b524d403461deee9e49441d5d915a3a25b2c8ff5adbe7d',
};
const [dir] = process.argv.slice(2);
if (!dir) throw Error('usage: node vectors.mjs FOLDER');
mkdirSync(dir, {recursive: true});
for (const [name, sha256] of Object.entries(files)) {
  const file = name + '_test.json', path = join(dir, file);
  if (!existsSync(path)) {
    const r = await fetch(`https://raw.githubusercontent.com/C2SP/wycheproof/${revision}/testvectors_v1/${file}`);
    if (!r.ok) throw Error(`${file}: ${r.status}`);
    writeFileSync(path, Buffer.from(await r.arrayBuffer()));
  }
  if (createHash('sha256').update(readFileSync(path)).digest('hex') !== sha256) throw Error(file + ' has another digest');
}
console.log(`${Object.keys(files).length} files`);
