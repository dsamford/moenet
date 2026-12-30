// Offline enrollment. Transfer only the two public JSON files through an
// authenticated channel. Linux needs Node alone. Windows signs both leaves.
import {
  X509Certificate,createHash,createPrivateKey,createPublicKey,generateKeyPairSync,randomBytes,sign,verify
} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {mkdir,readFile,writeFile,unlink,rmdir,stat,lstat,mkdtemp} from 'node:fs/promises';
import {join,resolve,dirname} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {parseArgs} from 'node:util';
import {siteConfig} from './gpu-plan.mjs';

const help=[
  'node tools/gpu-setup.mjs linux --out DIR --model-dir DIR --bind IP --host HOST --port N',
  '    [--advertise-port N] [--linux-devices Vulkan0,Vulkan1] [--windows-device Vulkan0]',
  'node tools/gpu-setup.mjs windows --out DIR --request FILE --model-dir DIR --head FILE',
  '    [--source-ip IP [--source-port N]] [--sha256 HEX]',
  'node tools/gpu-setup.mjs finish --out DIR --response FILE [--sha256 HEX]',
  '',
  'Use a new private output directory for each site. Transfer only request.json to Windows',
  'and response.json to Linux over an authenticated channel. Use --sha256 to pin each digest.',
  'Windows enrollment requires OpenSSL 3 or 4. Certificates last 30 days.'
].join('\n');

function argumentsFor(action,args) {
  const options={
    linux:['out','model-dir','bind','host','port','advertise-port','windows-device','linux-devices'],
    windows:['out','model-dir','head','request','source-ip','source-port','sha256'],
    finish:['out','response','sha256']
  };
  if(!Object.hasOwn(options,action)) throw Error(help);
  const {values}=parseArgs({args,options:Object.fromEntries(options[action].map(k=>[k,{type:'string'}]))});
  for(const k of options[action]) {
    if(values[k]===undefined&&['advertise-port','windows-device','linux-devices','source-ip','source-port','sha256'].includes(k))
      continue;
    if(!values[k]?.trim()) throw Error('Missing --'+k);
    if(k.endsWith('port')&&!/^\d{1,5}$/.test(values[k])) throw Error('Expected a numeric --'+k);
  }
  if(values['source-port']&&!values['source-ip']) throw Error('--source-port requires --source-ip');
  return values;
}

const sha=data=>createHash('sha256').update(data).digest('hex');
const json=obj=>JSON.stringify(obj,null,2)+'\n';
const write=(file,data)=>writeFile(file,data,{flag:'wx',mode:0o600});
const keyPair=()=>generateKeyPairSync('ec',{namedCurve:'prime256v1'});
const publicDer=key=>key.export({type:'spki',format:'der'}).toString('base64');
const privatePem=key=>key.export({type:'pkcs8',format:'pem'});

async function prepare(out) {
  await mkdir(dirname(out),{recursive:true,mode:0o700});
  await mkdir(out,{mode:0o700});
  await mkdir(join(out,'tls'),{mode:0o700});
}

async function transfer(file,expected) {
  const info=await stat(file);
  if(!info.isFile()||info.size>32768) throw Error('Expected a small enrollment JSON file');
  const raw=await readFile(file),digest=sha(raw);
  if(expected!==undefined&&expected.toLowerCase()!==digest) throw Error('Enrollment file SHA-256 mismatch');
  return {data:JSON.parse(raw),digest};
}

async function share(out,name,value) {
  const path=join(out,name),body=json(value);
  await write(path,body);
  console.log('Transfer only '+path+' through an authenticated channel.');
  console.log('SHA-256 '+sha(body));
}

const requestKind='moenet-gpu-request-v1',responseKind='moenet-gpu-response-v1';
function requestBytes({kind,linux,linuxDevices,windowsDevice,publicKey,hostname}) {
  return Buffer.from(JSON.stringify({kind,linux,linuxDevices,windowsDevice,publicKey,hostname}));
}

async function beginLinux(out,opts) {
  const {publicKey,privateKey}=keyPair();
  const linux={
    bind:{host:opts.bind,port:Number(opts.port)},
    advertise:{host:opts.host,port:Number(opts['advertise-port']??opts.port)}
  };
  const linuxDevices=(opts['linux-devices']??'Vulkan0').split(',');
  const windowsDevice=opts['windows-device']??'Vulkan0';
  const config={site:'linux',dir:resolve(opts['model-dir']),tls:join(out,'tls'),network:{linux},linuxDevices,windowsDevice};
  const {endpoint}=siteConfig(config);
  const request={kind:requestKind,linux,linuxDevices,windowsDevice,publicKey:publicDer(publicKey)};
  request.signature=sign('sha256',requestBytes(request),privateKey).toString('base64');
  await prepare(out);
  await write(endpoint.key,privatePem(privateKey));
  await write(join(out,'site.local.json'),json(config));
  await share(out,'request.json',request);
}

function verifyRequest(request,kind=requestKind) {
  if(request?.kind!==kind||typeof request.publicKey!=='string'||typeof request.signature!=='string')
    throw Error('Expected a Moenet Linux enrollment request');
  const key=createPublicKey({key:Buffer.from(request.publicKey,'base64'),format:'der',type:'spki'});
  if(key.asymmetricKeyDetails?.namedCurve!=='prime256v1'||publicDer(key)!==request.publicKey||
     !verify('sha256',requestBytes(request),key,Buffer.from(request.signature,'base64')))
    throw Error('Invalid Linux enrollment signature');
  return key;
}

function findOpenSSL() {
  const bundled=fileURLToPath(new URL('../bin/openssl.exe',import.meta.url));
  const conf=join(dirname(bundled),'openssl.cnf');
  const candidates=process.platform==='win32'?[bundled,'openssl','C:/Program Files/Git/usr/bin/openssl.exe']:['openssl'];
  for(const exe of candidates) {
    const env={...process.env};
    if(exe===bundled&&existsSync(conf)) env.OPENSSL_CONF=conf;
    try {
      const version=execFileSync(exe,['version'],{env,windowsHide:true,timeout:5000,encoding:'utf8',stdio:['ignore','pipe','ignore']});
      if(/^OpenSSL [34]\./.test(version)) return {exe,env};
    } catch {}
  }
  throw Error('Server enrollment requires OpenSSL 3 or 4 in the bundle, on PATH or in Git for Windows');
}

// The peer provides a public key, never extensions or an OpenSSL configuration.
const extensions=server=>[
  '[ca]','basicConstraints=critical,CA:true,pathlen:0','keyUsage=critical,keyCertSign','subjectKeyIdentifier=hash',
  ...['linux','coordinator'].flatMap(role=>[
    '['+role+']','basicConstraints=critical,CA:false','keyUsage=critical,digitalSignature',
    'extendedKeyUsage='+(role===server?'serverAuth':'clientAuth'),'subjectAltName=DNS:'+role+'.moenet.test',
    'subjectKeyIdentifier=hash','authorityKeyIdentifier=keyid:always'
  ])
].join('\n')+'\n';

async function issue({exe,env},out,{linux,coordinator,issuer=keyPair().privateKey,ca,server='linux'}) {
  const cwd=await mkdtemp(join(out,'.issuer-')),files=[];
  async function save(name,data) {
    const path=join(cwd,name);
    await write(path,data);
    files.push(path);
  }
  // Keep the temporary signing key encrypted and off the command line.
  // Online registration separately retains an issuer in the private server directory.
  const passphrase=randomBytes(32).toString('hex');
  function certificate(role) {
    const args=role==='ca'?['-key','issuer.key']:['-CA','ca.crt','-CAkey','issuer.key','-force_pubkey',role+'.pub'];
    return execFileSync(exe,['x509','-new','-sha256','-days',role==='ca'?'31':'30','-subj','/CN='+role+'.moenet.test',
      '-passin','stdin','-extfile','roles.cnf','-extensions',role,...args],{
      cwd,env,windowsHide:true,timeout:15000,input:passphrase+'\n',encoding:'utf8'
    }).replaceAll('\r','');
  }
  try {
    await save('roles.cnf',extensions(server));
    await save('issuer.key',issuer.export({type:'pkcs8',format:'pem',cipher:'aes-256-cbc',passphrase}));
    if(linux) await save('linux.pub',linux.export({type:'spki',format:'pem'}));
    if(coordinator) await save('coordinator.pub',coordinator.export({type:'spki',format:'pem'}));
    ca??=certificate('ca');
    await save('ca.crt',ca);
    return {ca,linux:linux&&certificate('linux'),coordinator:coordinator&&certificate('coordinator')};
  } finally {
    for(const file of files) await unlink(file);
    await rmdir(cwd);
  }
}

function checkLeaf(caPem,leafPem,role,key,server='linux') {
  const ca=new X509Certificate(caPem),leaf=new X509Certificate(leafPem);
  const name=role+'.moenet.test',usage='1.3.6.1.5.5.7.3.'+(role===server?'1':'2');
  if(!ca.ca||!ca.verify(ca.publicKey)||leaf.ca||!leaf.checkIssued(ca)||!leaf.verify(ca.publicKey)||
     ca.toString().trim()!==caPem.trim()||leaf.toString().trim()!==leafPem.trim()||
     leaf.subjectAltName!=='DNS:'+name||leaf.keyUsage?.length!==1||leaf.keyUsage[0]!==usage||
     !leaf.publicKey.equals(key)||[ca,leaf].some(cert=>Date.parse(cert.validFrom)>Date.now()||Date.parse(cert.validTo)<Date.now()))
    throw Error('Wrong key, certificate, issuer, validity or role for '+role);
}

async function enrollWindows(out,opts) {
  const {data,digest}=await transfer(opts.request,opts.sha256);
  const linuxKey=verifyRequest(data);
  const {linux,linuxDevices,windowsDevice}=data;
  const network={linux};
  if(opts['source-ip']) network.windows={bind:{host:opts['source-ip'],port:Number(opts['source-port']??0)}};
  const config={site:'windows',dir:resolve(opts['model-dir']),head:resolve(opts.head),
    tls:join(out,'tls'),network,linuxDevices,windowsDevice};
  const {endpoint}=siteConfig(config);
  const ssl=findOpenSSL();
  const {publicKey,privateKey}=keyPair();
  await prepare(out);
  const certs=await issue(ssl,out,{linux:linuxKey,coordinator:publicKey});
  checkLeaf(certs.ca,certs.coordinator,'coordinator',publicKey);
  checkLeaf(certs.ca,certs.linux,'linux',linuxKey);
  await write(endpoint.key,privatePem(privateKey));
  await write(endpoint.ca,certs.ca);
  await write(endpoint.cert,certs.coordinator);
  await write(join(out,'site.local.json'),json(config));
  await share(out,'response.json',{kind:responseKind,requestSha256:digest,ca:certs.ca,linux:certs.linux});
}

// The online route reverses the TLS roles. The server retains its local
// issuer key for explicit approvals. The caller authenticates enrollment
// messages and decides which individual worker identities are authorized.
const onlineKind='moenet-online-request-v1';

async function privateDir(dir) {
  await mkdir(dir,{recursive:true,mode:0o700});
  if(!(await lstat(dir)).isDirectory()) throw Error('Expected a private TLS directory');
}

export async function createAuthority(tlsDir) {
  const ssl=findOpenSSL();
  await privateDir(tlsDir);
  const keys=['ca.key','ca.crt','coordinator.key','coordinator.crt'];
  if(keys.some(k=>existsSync(join(tlsDir,k)))) throw Error('Refusing to overwrite server credentials');
  const issuer=keyPair().privateKey,{publicKey,privateKey}=keyPair();
  const certs=await issue(ssl,tlsDir,{issuer,coordinator:publicKey,server:'coordinator'});
  checkLeaf(certs.ca,certs.coordinator,'coordinator',publicKey,'coordinator');
  await write(join(tlsDir,'ca.key'),privatePem(issuer));
  await write(join(tlsDir,'ca.crt'),certs.ca);
  await write(join(tlsDir,'coordinator.key'),privatePem(privateKey));
  await write(join(tlsDir,'coordinator.crt'),certs.coordinator);
}

export async function createWorkerRequest(tlsDir,{linux,linuxDevices,hostname}) {
  const {privateKey,publicKey}=keyPair();
  const request={kind:onlineKind,linux,linuxDevices,publicKey:publicDer(publicKey)};
  if(hostname!==undefined) request.hostname=hostname;
  request.signature=sign('sha256',requestBytes(request),privateKey).toString('base64');
  verifyWorkerRequest(request);
  await privateDir(tlsDir);
  await write(join(tlsDir,'linux.key'),privatePem(privateKey));
  return request;
}

export function verifyWorkerRequest(request) {
  const {hostname,linux,linuxDevices}=request??{};
  const allowed=['kind','linux','linuxDevices','hostname','publicKey','signature'];
  if(!request||Object.keys(request).some(k=>!allowed.includes(k))) throw Error('Invalid worker enrollment fields');
  if(hostname!==undefined&&(typeof hostname!=='string'||hostname.length>253||
      !hostname.split('.').every(s=>/^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i.test(s))))
    throw Error('Invalid worker hostname');
  siteConfig({site:'linux',dir:'.',tls:'.',network:{linux},linuxDevices,windowsDevice:'Vulkan0',...(linuxDevices?.length>2&&{layerFiles:true})});
  return verifyRequest(request,onlineKind);
}

export async function approveWorker(tlsDir,request) {
  const linux=verifyWorkerRequest(request);
  const issuer=createPrivateKey(await readFile(join(tlsDir,'ca.key')));
  const ca=await readFile(join(tlsDir,'ca.crt'),'utf8');
  const certs=await issue(findOpenSSL(),tlsDir,{ca,issuer,linux,server:'coordinator'});
  checkLeaf(ca,certs.linux,'linux',linux,'coordinator');
  return {kind:responseKind,requestSha256:sha(requestBytes(request)),ca,linux:certs.linux};
}

export async function installWorker(tlsDir,request,response) {
  const pub=verifyWorkerRequest(request);
  if(response?.kind!==responseKind||response.requestSha256!==sha(requestBytes(request)))
    throw Error('Response belongs to a different worker enrollment');
  const key=createPrivateKey(await readFile(join(tlsDir,'linux.key')));
  if(!createPublicKey(key).equals(pub)) throw Error('Wrong private key for this worker');
  checkLeaf(response.ca,response.linux,'linux',pub,'coordinator');
  await installCertificates(tlsDir,response);
}

async function finishLinux(out,opts) {
  const {data}=await transfer(opts.response,opts.sha256);
  const request=await transfer(join(out,'request.json'));
  if(data?.kind!==responseKind||data.requestSha256!==request.digest)
    throw Error('Response belongs to a different Linux enrollment');
  const tls=join(out,'tls');
  if(!(await lstat(tls)).isDirectory()) throw Error('Expected the original TLS directory');
  const key=createPrivateKey(await readFile(join(tls,'linux.key')));
  const pub=createPublicKey(key);
  if(!verifyRequest(request.data).equals(pub)) throw Error('Wrong Linux key for this request');
  checkLeaf(data.ca,data.linux,'linux',pub);
  await installCertificates(tls,data);
}

async function installCertificates(tls,data) {
  const ca=join(tls,'ca.crt'),leaf=join(tls,'linux.crt');
  if(existsSync(ca)||existsSync(leaf)) throw Error('Refusing to overwrite existing certificates');
  await write(ca,data.ca);
  await write(leaf,data.linux);
}

export async function setupMain(args=process.argv.slice(2)) {
  if(args.includes('--help')) {console.log(help);return;}
  const [action,...rest]=args;
  const opts=argumentsFor(action,rest),out=resolve(opts.out);
  if(action==='linux') await beginLinux(out,opts);
  if(action==='windows') await enrollWindows(out,opts);
  if(action==='finish') await finishLinux(out,opts);
  console.log('Site configuration '+join(out,'site.local.json'));
}

if(process.argv[1]&&pathToFileURL(process.argv[1]).href===import.meta.url) {
  try {await setupMain();}
  catch(error) {console.error(error.message);process.exitCode=1;}
}
