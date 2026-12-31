import {activationCodec,linkFormat} from './link-format.mjs';
import {flashGeometry} from './flash-model.mjs';

// Where nobody chose a format. Nano has its own rule in link-format.mjs.
// Plans, prices and routes all read this one, so they count the bytes sent.
export const flashFormats=Object.freeze({wan:'float32',lan:'float32'});

// Payload primitives for a negotiated Flash session. Never reinterpret an
// untyped Nano socket. Callers must bind the model and verify expected rows.
const codec=activationCodec(flashGeometry.width);
function bytes(rows,tail,format) {
  if(!Number.isSafeInteger(rows)||rows<1||rows>16||typeof tail!=='boolean')
    throw Error('Invalid Flash activation shape');
  return codec.wireSize(rows,tail,linkFormat(format));
}
export const flashCodec=Object.freeze({
  wireSize:bytes,
  packFrame(frame,rows,tail,format='float32') {
    if(frame.length!==bytes(rows,tail,'float32')) throw Error('Wrong Flash input length');
    return codec.packFrame(frame,linkFormat(format),tail);
  },
  unpackFrame(head,body,rows,tail,format='float32') {
    if(head.length!==16||body.length+16!==bytes(rows,tail,format)) throw Error('Wrong Flash frame length');
    return codec.unpackFrame(head,body,format,tail);
  }
});
