#!/usr/bin/env python3
"""The licence texts of everything that is linked into the programs."""
import json, pathlib, subprocess, sys

target, features = sys.argv[1:]
crates, texts = {}, {}
for manifest, extra in ('controller', []), ('device', ['--features', features]):
    command = ['cargo', '+1.97.1', 'metadata', '--locked', '--offline', '--format-version=1', '--filter-platform', target,
               '--manifest-path', manifest + '/Cargo.toml', *extra]
    data = json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout)
    nodes = {n['id']: n for n in data['resolve']['nodes']}
    todo, seen = [data['resolve']['root']], set()
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        # Build scripts' and tests' dependencies aren't in the programs.
        todo += [d['pkg'] for d in nodes[i]['deps'] if any(k['kind'] is None for k in d['dep_kinds'])]
    crates.update({p['id']: p for p in data['packages'] if p['id'] in seen and p['source']})

def add(name, licence, files):
    for f in files:
        texts.setdefault(f.read_text(errors='replace').strip(), []).append(name)
    print(f'{name}: {licence}' + ('' if files else '. Without a text of its own, see the standard text below'))

print('These programs contain the following software. The licence texts follow.\n')
for p in sorted(crates.values(), key=lambda p: (p['name'], p['version'])):
    folder = pathlib.Path(p['manifest_path']).parent
    names = ('LICEN', 'COPYING', 'NOTICE', 'UNLICENSE')
    add(f"{p['name']} {p['version']}", p['license'] or 'see the text', sorted(f for f in folder.iterdir() if f.is_file() and f.name.upper().startswith(names)))
root = pathlib.Path(subprocess.run(['rustc', '+1.97.1', '--print', 'sysroot'], check=True, stdout=subprocess.PIPE, text=True).stdout.strip())
add('Rust standard library', 'MIT OR Apache-2.0', sorted((root / 'share/doc/rust').glob('LICENSE-*')) + sorted((root / 'share/doc/rust/licenses').glob('*')))
add('rustls-pure, adapted in moenet-tls', 'see the text', [pathlib.Path('tls/LICENSE-rustls-pure')])
if 'windows' in target:
    add('MinGW-w64 runtime and GCC support library', 'see the text', sorted(pathlib.Path('/usr/share/doc').glob('*mingw-w64*/copyright')))
if 'cuda' in features:
    print('NVIDIA libdevice: three mathematical functions, compiled for the card, under the CUDA Toolkit End User License Agreement')
for text, names in sorted(texts.items(), key=lambda t: t[1]):
    print('\n' + '=' * 78 + '\n' + ', '.join(sorted(set(names))) + '\n' + '=' * 78 + '\n' + text)
