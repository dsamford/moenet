// Same-host RDG3/4 extension. The launcher owns the trusted, private plan
// directory. The worker creates and removes the file. Never send the next
// occupant of a slot before consuming its complete predecessor.
import assert from 'node:assert/strict';
import {openSync,closeSync,readSync,writeSync,fstatSync} from 'node:fs';

function transfer(op,fd,buf,pos){
  for(let offset=0;offset<buf.length;){
    const n=op(fd,buf,offset,buf.length-offset,pos+offset);
    assert(n>0,'Short local transfer');
    offset+=n;
  }
}

export class LocalSlots {
  #sent=0;
  #retired=0;
  #fd;
  #width;
  #depth;
  constructor(plan,depth,payload){
    assert(Number.isInteger(depth)&&depth>=1&&depth<=128);
    assert(Number.isInteger(payload)&&payload>0&&payload%16===0&&payload+16<=2097152);
    this.#depth=depth;
    this.#width=16+payload;
    this.#fd=openSync(plan+'.slots','r+');
    try{
      const stat=fstatSync(this.#fd);
      assert(stat.isFile()&&stat.size===depth*this.#width,'Wrong local slot geometry');
    }catch(e){this.close();throw e;}
  }
  #offset(h,seq,payload){
    assert(h.length===16&&h.readUInt32LE(4)===seq&&payload.length>0&&payload.length<=this.#width-16,'Invalid local frame');
    const tag=h.readUInt32LE(0),word=h.readUInt32LE(12);
    const rows=tag===0x3147534d?word&65535:
      tag===0x3247534d&&word>>>6>=65536?1+(word&63):0;
    // This adapter negotiates a 16-row tile. Never publish a tag after
    // writing only a prefix of a previously occupied slot.
    assert(rows>=1&&rows<=16&&payload.length===rows*(this.#width-16)/16,'Wrong local payload size');
    return ((seq-1)%this.#depth)*this.#width;
  }
  submit(h,payload){
    assert(this.#sent-this.#retired<this.#depth,'No local credit');
    const offset=this.#offset(h,this.#sent+1,payload);
    transfer(writeSync,this.#fd,payload,offset+16);
    transfer(writeSync,this.#fd,h,offset);
    this.#sent++;
  }
  consume(h,payload){
    assert(this.#retired<this.#sent,'Unexpected local reply');
    const offset=this.#offset(h,this.#retired+1,payload);
    const tag=Buffer.allocUnsafe(16);
    transfer(readSync,this.#fd,tag,offset);
    tag[0]^=0x80;
    assert(tag.equals(h),'Stale local reply');
    transfer(readSync,this.#fd,payload,offset+16);
    this.#retired++;
  }
  close(){
    if(this.#fd!==undefined)closeSync(this.#fd);
    this.#fd=undefined;
  }
}
