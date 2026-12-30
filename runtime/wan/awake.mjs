// A sleeping Mac drops its connection. Keep it awake for as long as this process runs,
// on mains power also while the display is off. A closed lid still means sleep.
import {spawn} from 'node:child_process';

export function stayAwake(command,args=[],{platform=process.platform,run=spawn,pid=process.pid}={}) {
  const works=['--worker','--join'].includes(command)||(command==='flash'&&['connect','run','load','qualify'].includes(args[0]));
  if(platform!=='darwin'||!works||args.includes('--help')) return false;
  const child=run('/usr/bin/caffeinate',['-is','-w',String(pid)],{stdio:'ignore'});
  child.on('error',e=>console.error('This Mac may fall asleep: '+e.message));
  child.unref();
  return true;
}
