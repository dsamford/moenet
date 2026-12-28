// Disposable credentials exclusively for local loopback trials. No CA key is
// retained after issuing the requested coordinator and worker certificates.
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {mkdtemp,unlink,rmdir} from 'node:fs/promises';
import {join,resolve,dirname} from 'node:path';
import {tmpdir} from 'node:os';

const run=promisify(execFile);

async function findOpenSSL() {
  const candidates=['openssl'];
  if(process.platform==='win32') candidates.push('C:/Program Files/Git/usr/bin/openssl.exe');
  for(const exe of candidates) {
    try {
      const {stdout}=await run(exe,['version'],{windowsHide:true,timeout:5000});
      if(/^OpenSSL 3\./.test(stdout)) return exe;
    } catch {}
  }
  throw Error('Loopback TLS fixtures require OpenSSL 3');
}

export async function labTls(n,duplex=false) {
  if(!Number.isInteger(n)||n<1||n>28) throw Error('Expected 1..28 lab workers');
  if(typeof duplex!=='boolean') throw Error('Expected boolean duplex option');
  const exe=await findOpenSSL();
  const root=resolve(tmpdir());
  const dir=await mkdtemp(join(root,'moenet-lab-'));
  const files=new Set();
  let removed=false;
  async function close() {
    if(removed) return;
    if(dirname(dir)!==root || !dir.startsWith(join(root,'moenet-lab-')))
      throw Error('Unexpected lab directory');
    // Delete only files we issued. Never recurse into unexpected contents.
    for(const file of files) {
      if(dirname(file)!==dir) throw Error('Unexpected lab certificate path');
      try {await unlink(file);} catch(e) {if(e.code!=='ENOENT') throw e;}
      files.delete(file);
    }
    await rmdir(dir);
    removed=true;
  }
  async function issue(name,usage,serial) {
    const key=join(dir,name+'.key'),cert=join(dir,name+'.crt');
    files.add(key);
    files.add(cert);
    const extensions=usage
      ? ['-CA','lab-ca.crt','-CAkey','lab-ca.key','-addext','basicConstraints=critical,CA:FALSE',
         '-addext','extendedKeyUsage='+usage,'-addext','subjectAltName=DNS:'+name]
      : ['-addext','basicConstraints=critical,CA:TRUE,pathlen:0','-addext','keyUsage=critical,keyCertSign'];
    await run(exe,['req','-newkey','ec','-pkeyopt','ec_paramgen_curve:prime256v1',
      '-noenc','-x509','-days','1','-set_serial',String(serial),'-subj','/CN='+name,
      '-keyout',name+'.key','-out',name+'.crt',...extensions],
      {cwd:dir,windowsHide:true,timeout:15000});
    return {key,cert};
  }
  try {
    const authority=await issue('lab-ca',null,1);
    const ca=authority.cert,clientName='coordinator.example';
    const client={ca,...await issue(clientName,duplex?'clientAuth,serverAuth':'clientAuth',2)};
    const workers=[];
    for(let i=0;i<n;i++) {
      const name='worker-'+i+'.example';
      workers.push({ca,name,...await issue(name,duplex?'clientAuth,serverAuth':'serverAuth',3+i)});
    }
    await unlink(authority.key);
    files.delete(authority.key);
    return {client,workers,clientName,close};
  } catch(e) {
    await close();
    throw e;
  }
}
