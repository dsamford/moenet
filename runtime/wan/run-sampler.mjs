// A light reading of the local cards and processor about once a second while
// batches arrive. Every reading is optional: one that fails is left out.
import {spawn,execFile} from 'node:child_process';
import {readFile,readdir} from 'node:fs/promises';
import {cpus,freemem,totalmem} from 'node:os';
import {join} from 'node:path';
import {createInterface} from 'node:readline';
import {promisify} from 'node:util';
import {nvidiaName,pciAddress} from './gpu-memory.mjs';
import {round,spread} from './run-report.mjs';

const amd=bus=>'/sys/bus/pci/devices/'+bus;
const value=async file=>{
  try {
    const s=(await readFile(file,'utf8')).trim();
    return /^\d+$/.test(s)?Number(s):undefined;
  } catch {return undefined;}
};

// amdgpu: https://docs.kernel.org/gpu/amdgpu/thermal.html (hwmon units: Hz, millidegrees, microwatts)
export async function amdSensors(root) {
  const [hwmon]=await readdir(join(root,'hwmon')).catch(()=>[]);
  const at=hwmon?join(root,'hwmon',hwmon):undefined;
  const sensor=name=>at?value(join(at,name)):undefined;
  const [used,busy,clock,junction,edge,average,input]=await Promise.all([value(join(root,'mem_info_vram_used')),
    value(join(root,'gpu_busy_percent')),sensor('freq1_input'),sensor('temp2_input'),sensor('temp1_input'),
    sensor('power1_average'),sensor('power1_input')]);
  const heat=junction??edge,power=average??input;
  return {used,busy,mhz:clock===undefined?undefined:clock/1e6,celsius:heat===undefined?undefined:heat/1000,
    watts:power===undefined?undefined:power/1e6};
}

const fields='pci.bus_id,memory.used,utilization.gpu,clocks.gr,temperature.gpu,power.draw';
export function nvidiaLine(line) {
  const [id,...rest]=line.split(',').map(s=>s.trim());
  const bus=pciAddress(id??'');
  if(!bus||rest.length!==5) return null;
  const [mib,busy,mhz,celsius,watts]=rest.map(s=>/^\d+(\.\d+)?$/.test(s)?Number(s):undefined);
  return {bus,used:mib===undefined?undefined:mib*2**20,busy,mhz,celsius,watts};
}

// One process that prints a line per card every two seconds. Starting the
// utility for each reading would cost far more than the reading.
function nvidiaStream(onLine) {
  const bin=process.platform==='win32'?join(process.env.SystemRoot??'C:\\Windows','System32','nvidia-smi.exe'):'/usr/bin/nvidia-smi';
  const child=spawn(bin,['--query-gpu='+fields,'--format=csv,noheader,nounits','--loop-ms=2000'],{windowsHide:true,stdio:['ignore','pipe','ignore']});
  child.on('error',()=>{});
  child.unref();
  child.stdout.unref?.();
  createInterface({input:child.stdout}).on('line',line=>{
    const sample=nvidiaLine(line);
    if(sample) onLine(sample);
  });
  return ()=>child.kill();
}

const cpuTimes=()=>cpus().reduce((s,{times:t})=>{
  const all=t.user+t.nice+t.sys+t.idle+t.irq;
  return {busy:s.busy+all-t.idle,all:s.all+all};
},{busy:0,all:0});

// Clock ticks of 1/100 s, fields 14 and 15 after the parenthesised name.
async function processTicks(pid) {
  try {
    const s=await readFile('/proc/'+pid+'/stat','utf8');
    const f=s.slice(s.lastIndexOf(')')+2).split(' ');
    return Number(f[11])+Number(f[12]);
  } catch {return 0;}
}

// The cards that it can read. Intel cards offer no such file or program.
export const sampledCards=cards=>cards.flatMap(({index,deviceId,name})=>{
  const bus=pciAddress(deviceId??''),vendor=nvidiaName(name)?'nvidia':/AMD|Radeon/i.test(name)?'amd':null;
  return bus&&vendor?[{index,bus,vendor}]:[];
});

export class RunSampler {
  constructor({cards=[],pids=()=>[],everyMs=1000,nvidia=nvidiaStream,platform=process.platform}={}) {
    Object.assign(this,{cards,pids,everyMs,nvidia,platform,active:false,last:0});
    this.#clear();
  }
  #clear() {
    this.gpu=new Map(this.cards.map(c=>[c.index,[]]));
    this.cpu=[];this.own=[];this.free=[];
    this.before=undefined;
  }
  #add(card,sample) {
    if(this.active) this.gpu.get(card.index)?.push(sample);
  }
  begin() {
    this.#clear();
    this.active=true;
    this.touch();
    if(!this.timer) {
      this.timer=setInterval(()=>void this.#tick(),this.everyMs);
      this.timer.unref();
      if(this.cards.some(c=>c.vendor==='nvidia')) this.stopNvidia=this.nvidia(sample=>{
        const card=this.cards.find(c=>c.bus===sample.bus);
        if(card) this.#add(card,sample);
      });
    }
    void this.#tick();
  }
  touch() {this.last=performance.now();}
  async #tick() {
    // Leave the cards alone while a resident session waits for its next request.
    if(!this.active||this.busy||performance.now()-this.last>10000) return;
    this.busy=true;
    try {
      // An asynchronous tick can finish after a resident request has changed.
      // A short request with no fresh sample should say so.
      const wall=performance.now(),times=cpuTimes(),samples=this.gpu;
      if(this.platform==='linux') {
        // Sample independent cards on the same tick. A slow sensor on one
        // board should not delay starting the reads on all following boards.
        const cards=this.cards.filter(c=>c.vendor==='amd');
        const values=await Promise.all(cards.map(c=>amdSensors(c.root??amd(c.bus))));
        if(!this.active||samples!==this.gpu) return;
        cards.forEach((card,i)=>this.#add(card,values[i]));
      }
      let ticks;
      if(this.platform==='linux') ticks=(await Promise.all([process.pid,...this.pids()].map(processTicks))).reduce((a,b)=>a+b,0);
      if(!this.active||samples!==this.gpu) return;
      if(this.before&&times.all>this.before.times.all) {
        this.cpu.push(100*(times.busy-this.before.times.busy)/(times.all-this.before.times.all));
        // Share of the whole machine, as above.
        if(ticks!==undefined&&ticks>=this.before.ticks) this.own.push(1000*(ticks-this.before.ticks)/(wall-this.before.wall)/cpus().length);
      }
      this.before={wall,times,ticks};
      this.free.push(freemem());
    } finally {this.busy=false;}
  }
  finish() {
    this.active=false;
    const whole=n=>Number.isFinite(n)?Math.round(n):undefined;
    const gpus=Object.fromEntries(this.cards.map(({index})=>{
      const samples=this.gpu.get(index),of=key=>samples.map(s=>s[key]).filter(Number.isFinite),used=of('used');
      return [index,{usedBytes:used.length?{start:whole(used[0]),peak:whole(Math.max(...used)),end:whole(used.at(-1))}:null,
        coreMHz:spread(of('mhz')),celsius:spread(of('celsius')),watts:spread(of('watts')),busyPercent:spread(of('busy'))}];
    }));
    return {gpus,machine:{cpus:cpus().length,cpuPercent:spread(this.cpu),ownCpuPercent:spread(this.own),memoryBytes:totalmem(),
      freeMemoryBytes:this.free.length?{start:this.free[0],low:Math.min(...this.free),end:this.free.at(-1)}:null,samples:this.free.length}};
  }
  close() {
    this.active=false;
    clearInterval(this.timer);
    this.timer=undefined;
    this.stopNvidia?.();
    this.stopNvidia=undefined;
  }
}

// Counters of this one connection. Windows offers none without a slow query.
export function tcpLine(text) {
  text=' '+text.replace(/\s+/g,' ');
  const get=re=>{const m=re.exec(text);return m?Number(m[1]):null;};
  return {rttMs:get(/ rtt:([\d.]+)/),minRttMs:get(/ minrtt:([\d.]+)/),retransmits:get(/ retrans:\d+\/(\d+)/)??0,
    segments:get(/ data_segs_out:(\d+)/),outOfOrder:get(/ rcv_ooopack:(\d+)/)??0};
}
export async function tcpCounters(socket) {
  const {localPort,remotePort}=socket;
  if(process.platform!=='linux'||!localPort||!remotePort) return null;
  try {
    const {stdout}=await promisify(execFile)('ss',['-tinH','sport = :'+localPort+' and dport = :'+remotePort],{timeout:1000});
    const lines=stdout.split('\n').filter(l=>/(?:^|\s)rtt:/.test(l));
    return lines.length===1?tcpLine(lines[0]):null;
  } catch {return null;}
}
// Counts since an earlier reading. Round-trip times are the latest ones.
export function tcpSince(now,before) {
  if(!now||!before) return null;
  const less=key=>Number.isSafeInteger(now[key])&&Number.isSafeInteger(before[key])&&now[key]>=before[key]?now[key]-before[key]:null;
  return {rttMs:now.rttMs===null?null:round(now.rttMs),minRttMs:now.minRttMs===null?null:round(now.minRttMs),
    retransmits:less('retransmits'),segments:less('segments'),outOfOrder:less('outOfOrder')};
}
