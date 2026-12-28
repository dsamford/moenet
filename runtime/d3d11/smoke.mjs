// Explicit hardware smoke test. No data, model weights or packages required.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const exe = process.argv[3] || fileURLToPath(new URL('./build/nano-d3d11.exe', import.meta.url));
const devices = JSON.parse(execFileSync(exe, ['--list'], {encoding:'utf8'}));
const device = devices.find(d => d.index === Number(process.argv[2]));
if (!device) throw new Error('Supply an available hardware adapter index. Choices: ' + JSON.stringify(devices));
const latent = 768, hidden = 4096, matrixSize = latent * hidden;
const frame = Buffer.alloc(4 + 2 * 2 * matrixSize * 4 + 3 * (4 + latent * 4));
frame.writeUInt32LE(2);
let offset = 4;
function space(n) {
  const data = new Float32Array(frame.buffer,frame.byteOffset + offset,n);
  offset += n * 4;
  return data;
}
// Slot 0 uses every column in both matrices. Slot 1 checks negative ReLU,
// saturation, and noncontiguous elements at the far end of both buffers.
const a = space(matrixSize), b = space(matrixSize);
const c = space(matrixSize), d = space(matrixSize);
let seed = 0xf17e;
function random() {
  seed = (Math.imul(seed,1664525) + 1013904223) >>> 0;
  return seed / 2147483648 - 1;
}
for (let i=0;i<matrixSize;i++) {
  a[i]=random() / 12;
  b[i]=random() / 64;
}
c[0] = -1000;
c[matrixSize-1] = 1000;
d[0] = 1;
d[matrixSize-1] = -1;
const expected = [];
function dot(weights,row,input) {
  let sum = 0;
  for (let j=0;j<input.length;j++) sum += weights[row*input.length+j]*input[j];
  return sum;
}
for (const slot of [0,1,0]) {
  frame.writeUInt32LE(slot,offset);
  offset += 4;
  const x = space(latent);
  if (slot) {
    x[0] = x[latent-1] = 1;
    const reference = new Float32Array(latent);
    reference[latent-1] = -256;
    expected.push(reference);
  } else {
    for (let j=0;j<latent;j++) x[j]=random();
    const h = Float32Array.from({length:hidden}, (_,j) =>
      Math.max(16 * Math.tanh(dot(a,j,x) / 16),0) ** 2);
    expected.push(Float32Array.from({length:latent},(_,j) => dot(b,j,h)));
  }
}
assert.equal(offset,frame.length);
const response = execFileSync(exe, ['--adapter',String(device.index)],{input:frame,timeout:60000});
assert.equal(response.readUInt32LE(0),1);
offset = 4;
const results = expected.map(reference => {
  const deviceMs = response.readDoubleLE(offset);
  assert.ok(Number.isFinite(deviceMs) && deviceMs >= 0);
  offset += 8;
  let maxAbsError = 0;
  for (const value of reference) {
    maxAbsError = Math.max(maxAbsError, Math.abs(response.readFloatLE(offset) - value));
    offset += 4;
  }
  assert.ok(maxAbsError < 5e-5, 'Max absolute error: ' + maxAbsError);
  return {deviceMs, maxAbsError};
});
assert.equal(offset,response.length);
console.log(JSON.stringify({device,fixture:'synthetic-fp32',results},null,2));
