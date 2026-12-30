// Exercise the scripts with a shell stand-in for the Apple toolchain. This
// checks the files scripts replace and publish, never Metal itself.
import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFile} from 'node:child_process';
import {mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {promisify} from 'node:util';
import {fileURLToPath} from 'node:url';

const run=promisify(execFile);
const backend=fileURLToPath(new URL('../runtime/backend/',import.meta.url));
test('Mac build preserves unrelated files, validates before installing, and archives only current checks',
  {skip:process.platform==='win32'&&'requires POSIX tools'},async t=>{
    const root=await mkdtemp(join(tmpdir(),'moenet-mac-build-'));
    t.after(()=>rm(root,{recursive:true,force:true}));
    const bin=join(root,'Developer Tools'),out=join(root,'cache'),sdk=join(root,'test SDK');
    for(const dir of [bin,join(sdk,'usr/include/c++/v1'),join(out,'log'),out+'.new'])
      await mkdir(dir,{recursive:true});
    const stored=[join(out,'unrelated'),join(out,'log','private.txt'),join(out+'.new','sibling')];
    for(const f of stored) await writeFile(f,'do not touch');
    const command=async(name,sh)=>writeFile(join(bin,name),'#!/bin/sh\nset -eu\n'+sh+'\n',{mode:0o755});
    await command('uname','case "$1" in -s) echo Darwin;; -m) echo arm64;; esac');
    await command('xcode-select','exit 0');
    await command('xcrun','echo "$SDKROOT"');
    await command('sysctl','echo test');
    await command('sw_vers','echo test');
    await command('shasum','echo test-hashes');
    await command('clang++',`case "$*" in *-fsyntax-only*) exit 1;; --version) echo test; exit;; esac
while [ "$#" -gt 0 ]; do
  case "$1" in
    -isystem) shift; test -d "$1";;
    -o) shift; file=$1;;
  esac
  shift
done
cat > "$file" <<'STUB'
#!/bin/sh
case "$*" in
  --devices) echo '{"paths":["simd","baseline"]}';;
  *--path*) exit 2;;
  *) if [ "$FAIL_CHECK" = 1 ]; then exit 1; fi; echo PASSED;;
esac
STUB
chmod +x "$file"`);
    const env={...process.env,PATH:bin+':'+process.env.PATH,CXX:join(bin,'clang++'),SDKROOT:sdk,NODE:'0',FAIL_CHECK:'1'};
    const build=()=>run('bash',[join(backend,'build-macos.sh'),out],{env});
    const worker=join(out,'moenet-segment-native');
    await writeFile(worker,'previous');
    await assert.rejects(build());
    assert.equal(await readFile(worker,'utf8'),'previous');
    env.FAIL_CHECK='0';
    await build();
    assert.match(await readFile(worker,'utf8'),/--devices/);
    await run('sh',[join(backend,'metal/check-mac.sh'),out],{env});
    const {stdout}=await run('tar',['-tzf',join(out,'metal-check.tar.gz')]);
    assert.match(stdout,/metal-full\.txt/);
    assert.doesNotMatch(stdout,/private|unrelated|\.raw/);
    for(const f of stored) assert.equal(await readFile(f,'utf8'),'do not touch');
  });
