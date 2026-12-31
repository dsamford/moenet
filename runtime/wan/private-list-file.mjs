// Files containing keyed expert lists are local to one account. Verify the
// open handle, so a later path lookup cannot select a different file.
import {spawnSync} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {closeSync,constants,fchmodSync,fstatSync,lstatSync,openSync,readFileSync,renameSync,unlinkSync,writeFileSync} from 'node:fs';
import {dirname,join,resolve} from 'node:path';

const maxBytes=2**24;
const failure=()=>Error('Private experts: cannot save a private list in this directory');
const invalid=()=>Error('Private experts: the list file is missing or too large, or is not a single regular file');
const unixAccess=()=>Error('Private experts: use a list owned by this account and run chmod 600 on it');
const winAccess=()=>Error('Private experts: a protected current-user-only ACL and Windows PowerShell are required');

// Windows PowerShell 5.1 uses .NET Framework's FileSecurity overload of
// FileStream. Supply a protected DACL at creation and verify it on that
// handle before copying a byte. The command line never contains user data.
const windowsFile=`
$ErrorActionPreference='Stop'
$user=[Security.Principal.WindowsIdentity]::GetCurrent().User
$writing=$env:MOENET_LIST_OPERATION -eq 'create'
$file=$env:MOENET_LIST_FILE
if ($writing) {
  $acl=[Security.AccessControl.FileSecurity]::new()
  $acl.SetOwner($user)
  $acl.SetAccessRuleProtection($true,$false)
  $acl.AddAccessRule([Security.AccessControl.FileSystemAccessRule]::new($user,'FullControl','Allow'))
  $stream=[IO.FileStream]::new($file,[IO.FileMode]::CreateNew,[Security.AccessControl.FileSystemRights]::FullControl,[IO.FileShare]::None,4096,[IO.FileOptions]::None,$acl)
} else {
  $stream=[IO.File]::OpenRead($file)
}
$ok=$false
try {
  $security=$stream.GetAccessControl()
  $sid=[Security.Principal.SecurityIdentifier]
  $rules=$security.GetAccessRules($true,$true,$sid)
  if (!$security.AreAccessRulesProtected -or !$security.GetOwner($sid).Equals($user) -or
      $rules.Count -ne 1 -or $rules[0].AccessControlType -ne 'Allow' -or
      $rules[0].IsInherited -or !$rules[0].IdentityReference.Equals($user)) { throw 'ACL' }
  if ($writing) {
    [Console]::OpenStandardInput().CopyTo($stream)
    $stream.Flush($true)
    $stream.Position=0
  }
  if ($stream.Length -gt ${maxBytes}) { throw 'size' }
  $stream.CopyTo([Console]::OpenStandardOutput())
  $ok=$true
} finally {
  $stream.Dispose()
  if ($writing -and !$ok) { [IO.File]::Delete($file) }
}`;

function windows(file,input) {
  const root=process.env.SystemRoot;
  if(!root) throw winAccess();
  const result=spawnSync(join(root,'System32/WindowsPowerShell/v1.0/powershell.exe'),
    ['-NoProfile','-NonInteractive','-Command',windowsFile],{
      windowsHide:true,timeout:30000,maxBuffer:maxBytes,input,
      env:{SystemRoot:root,MOENET_LIST_FILE:resolve(file),MOENET_LIST_OPERATION:input?'create':'read'}
    });
  if(result.error||result.status!==0) throw winAccess();
  return result.stdout;
}

function check(info) {
  if(!info?.isFile()||info.nlink!==1||info.size>maxBytes) throw invalid();
  if(process.platform!=='win32'&&(info.uid!==process.getuid()||(info.mode&0o077))) throw unixAccess();
}

export function readListFile(file) {
  check(lstatSync(file,{throwIfNoEntry:false}));
  if(process.platform==='win32') return windows(file).toString('utf8');
  const fd=openSync(file,constants.O_RDONLY|constants.O_NOFOLLOW|constants.O_NONBLOCK);
  try {
    check(fstatSync(fd));
    return readFileSync(fd,'utf8');
  } finally {closeSync(fd);}
}

// Same-directory replacement preserves the old file if preparation fails.
// A failed exclusive create never grants permission to clean up that path.
export function writeListFile(file,text) {
  const data=Buffer.from(text,'utf8');
  if(data.length>maxBytes) throw invalid();
  const temp=join(dirname(file),'.moenet-'+randomUUID()+'.tmp');
  let created=false;
  try {
    if(process.platform==='win32') {
      // Verify the bytes returned from the same protected handle before
      // replacing a list that may contain the owner's only copy of the key.
      const stored=windows(temp,data);
      created=true;
      if(!stored.equals(data)) throw winAccess();
    } else {
      const fd=openSync(temp,'wx',0o600);
      created=true;
      try {
        fchmodSync(fd,0o600);
        check(fstatSync(fd));
        writeFileSync(fd,data);
      } finally {closeSync(fd);}
    }
    renameSync(temp,file);
    created=false;
  } catch {
    throw process.platform==='win32'?winAccess():failure();
  } finally {
    if(created) try {unlinkSync(temp);} catch {}
  }
}
