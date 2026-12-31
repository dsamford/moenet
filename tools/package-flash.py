"""Create a matched pair of Flash experiment packages from reviewed inputs.

Use Python 3.13. See docs/flash-packages.md for the two-step procedure.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import posixpath
import re
import runpy
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
# Reuse the regular release's dependency pins, deterministic archive writer
# and native compatibility checks without invoking the Nano release target.
release = runpy.run_path(str(ROOT / "tools/package-binaries.py"))
git, sha = release["git"], release["sha"]
NODE = release["NODE"]
PINS = {p.relative_to(ROOT / ".cache").as_posix(): h for p, h in release["PINNED"].items()}
HOST = ("moenet-native-check", "moenet-segment-native", "moenet-vulkan-info")
# Keep the alternate decoder and its complete DLL set together. Never copy
# the build directory wholesale (it can contain vendor runtimes or symbols).
# The library for NVIDIA cards before Ampere. Included when its folder has it.
LEGACY = {"win32": "moenet_cuda_legacy.dll", "linux": "libmoenet_cuda_legacy.so"}
CUDA_COORDINATOR = ("moenet-decode.exe", "llama.dll", "ggml.dll", "ggml-base.dll",
                    "ggml-cpu.dll", "ggml-cuda.dll")
BIN = {
    "win32": [n+".exe" for n in HOST] + [
        "moenet_cpu.dll", "moenet_cuda.dll", "moenet-decode.exe", "llama.dll",
        "ggml-base.dll", "ggml-cpu.dll", "ggml.dll", "ggml-vulkan.dll"],
    "linux": [*HOST, "libmoenet_cpu.so", "libmoenet_cuda.so", "libmoenet_hip.so", "libmoenet_sycl.so"],
}
SOURCES = {
    "LICENSE", "THIRD_PARTY_NOTICES.md", "package.json", "docs/mistral-5-flash.md", "docs/flash-packages.md",
    "docs/gpu-telemetry.md", "docs/flash-compression.md", "tools/flash-compression.mjs",
    "docs/expert-coordinator.md",
    # Only the public model geometry belongs here. Hardware and activation profiles stay local.
    "docs/resident-experts.md", "tools/nano-profile.json", "tools/resident-planner.mjs",
    "tools/resident-demand.mjs", "runtime/wan/resident-experts.mjs",
    "runtime/wan/nano-split.mjs", "runtime/wan/nano-split-layout.mjs", "runtime/wan/expert-pool.mjs",
  "runtime/wan/flash-pools.mjs", "runtime/wan/resident-exact.mjs", "tools/resident-exact.mjs",
  "tools/expert-place.mjs", "docs/expert-pools.md",
  "runtime/wan/private-experts.mjs", "runtime/wan/flash-private-plan.mjs", "runtime/wan/nano-private-plan.mjs", "tools/private-experts.mjs", "docs/private-experts.md",
    "runtime/wan/private-prices.mjs", "runtime/wan/private-search.mjs", "tools/private-prices.mjs",
    "runtime/wan/private-list-file.mjs", "runtime/wan/private-quotes.mjs", "runtime/wan/nano-private-search.mjs",
    "tools/private-nano.mjs", "runtime/wan/placement-topology.mjs",
    "tools/gpu-cli.mjs", "packaging/moenet", "packaging/moenet.cmd",
    "examples/flash-lab.json", "examples/flash-mi50.json", "docs/mi50.md",
    "tools/flash-qualify.mjs", "tools/flash-plan.mjs", "tools/flash-trial.mjs",
    "tools/flash-split.mjs", "tools/watch-flash.mjs", "tools/verify-flash.mjs",
}


def snapshot(oid):
    # Only include the CLI entry points, their module closure and public docs.
    raw = git("archive", "--format=tar", oid, "--", "tools", "runtime", *sorted(SOURCES))
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        todo = list(SOURCES)
        while todo:
            path = todo.pop()
            if path in files:
                continue
            if not archive.getmember(path).isfile():
                raise SystemExit("Expected a tracked regular file: "+path)
            files[path] = data = archive.extractfile(path).read()
            if path.endswith(".mjs"):
                for rel in re.findall(r"""(?:\bfrom\s*|\bimport\s*\(?\s*)['"](\.[^'"]+\.mjs)['"]""", data.decode()):
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(path), rel))
                    if not target.startswith(("runtime/", "tools/")):
                        raise SystemExit("Unexpected module: "+target)
                    todo.append(target)
    return files


def checked(path, pin):
    if not path.is_file() or path.is_symlink() or sha(path) != PINS[pin]:
        raise SystemExit("Unverified dependency: "+pin)
    return path


def dependencies(cache, platform):
    files = {}
    for name, relative in [("llama.cpp", "LICENSE"), ("jsonhpp", "licenses/LICENSE-jsonhpp"),
                           ("shaderc", "licenses/LICENSE-shaderc")]:
        pin = "llama.cpp-b13735/"+relative
        files["notices/LICENSE-"+name] = checked(cache/pin, pin).read_bytes()
    if platform == "win32":
        pin = "release-deps/"+NODE+"-win-x64.zip"
        with zipfile.ZipFile(checked(cache/pin, pin)) as z:
            files["bin/node.exe"] = z.read(NODE+"-win-x64/node.exe")
            files["notices/LICENSE-node"] = z.read(NODE+"-win-x64/LICENSE")
    else:
        pin = "release-deps/"+NODE+"-linux-x64.tar.xz"
        with tarfile.open(checked(cache/pin, pin), "r:xz") as z:
            for src, dst in [("bin/node", "bin/node"), ("LICENSE", "notices/LICENSE-node")]:
                files[dst] = z.extractfile(NODE+"-linux-x64/"+src).read()
    return files


def binary(path, platform):
    if not path.is_file() or path.is_symlink():
        raise SystemExit("Missing native input: "+path.name)
    data = path.read_bytes()
    if platform == "win32":
        off = int.from_bytes(data[60:64], "little")
        if not data.startswith(b"MZ") or data[off:off+6] != b"PE\0\0\x64\x86":
            raise SystemExit("Expected x64 PE: "+path.name)
    elif not data.startswith(b"\x7fELF\x02\x01") or data[18:20] != b"\x3e\0":
        raise SystemExit("Expected x86_64 ELF: "+path.name)
    release["check_native"](path.name, data)
    markers = {
        "moenet-native-check": [b"--flash"],
        "moenet-segment-native": [b"MNB_MODEL", b"RDG4", b"mistral-5-flash-mxfp4"]+(
            [b"MOENET_HANDOFF_IN", b"MOENET_HANDOFF_OUT"] if platform == "linux" else []),
        "moenet-decode": [b"flashProtocol", b"MOENET_FLASH_FILL", b"mtpRows",
                          b"MOENET_FLASH_RESIDENT", b"flashLocalWarmupVersion"],
        "llama.dll": [b"moenet_flash_width", b"MOENET_PIPE", b"MOENET_MTP_REF",
                      b"moenet_flash_end_request"],
        "ggml-cuda.dll": [b"moenet_flash_draft_width", b"moenet_draft_open", b"moenet_draft_counts",
                          b"moenet_draft_take", b"moenet_draft_close"],
        "moenet_cuda.dll": [b"sm_120"],
        "libmoenet_cuda.so": [b"sm_86", b"sm_89"],
        "libmoenet_cuda_legacy.so": [b"sm_61"],
        "moenet_cuda_legacy.dll": [b"sm_61"],
        "libmoenet_hip.so": [b"gfx906", b"gfx1201"],
    }
    if any(m not in data for m in markers.get(path.name.removesuffix(".exe"), [])):
        raise SystemExit("Wrong Flash build: "+path.name)
    if path.name == "ggml-vulkan.dll":
        checked(path, "llama/ggml-vulkan.dll")
    return data


def hashes(files):
    return {path: hashlib.sha256(files[path]).hexdigest() for path in sorted(files)}


def dump(data):
    return (json.dumps(data, indent=2, sort_keys=True)+"\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / ".cache")
    p.add_argument("--coordinator", type=Path, metavar="BIN",
                   help="Also include the Windows Flash CUDA coordinator from BIN")
    for key in ["windows", "linux", "lock"]:
        p.add_argument("--"+key, type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true")
    mode.add_argument("--out", type=Path)
    args = p.parse_args()
    if git("status", "--porcelain", "--untracked-files=normal").strip():
        p.error("Commit the trial source before recording or packaging")
    oid = git("rev-parse", "HEAD").decode().strip()
    inputs = {os: {"bin/"+n: binary(folder/n, os) for n in BIN[os]+[LEGACY[os]]*(folder/LEGACY[os]).exists()}
              for os, folder in [("win32", args.windows), ("linux", args.linux)]}
    if args.coordinator is not None:
        inputs["win32"].update({"bin/cuda/"+n: binary(args.coordinator/n, "win32")
                                for n in CUDA_COORDINATOR})
    hip = checked(args.linux/"LICENSE-hip", "linux-native/LICENSE-hip")
    inputs["linux"]["notices/LICENSE-hip"] = hip.read_bytes()
    lock = {"source": oid, "binaries": {os: hashes(files) for os, files in inputs.items()}}
    if args.record:
        with args.lock.open("xb") as f:
            f.write(dump(lock))
        return
    if json.loads(args.lock.read_bytes()) != lock:
        p.error("Source or binary changed since input review")
    common = snapshot(oid)
    cmd = common.pop("packaging/moenet.cmd").replace(b"\r\n", b"\n")
    sh = common.pop("packaging/moenet").replace(b"\r\n", b"\n")
    launchers = {"win32": {"moenet.cmd": cmd.replace(b"\n", b"\r\n")}, "linux": {"moenet": sh}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        p.error("Use a new output directory")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        folder = Path(scratch)
        sums = ""
        for os, native in inputs.items():
            files = {**common, **launchers[os], **native, **dependencies(args.cache, os)}
            files["bundle.json"] = dump({"kind": "moenet-flash-trial-v1", "source": oid,
                                         "platform": os, "arch": "x64", "sha256": hashes(files)})
            name = "moenet-flash-"+oid[:12]+"-"+os+"-x64"
            output = release["package"](folder, name, files, os)
            sums += sha(output)+"  "+output.name+"\n"
        (folder/"SHA256SUMS").write_bytes(sums.encode())
        args.out.mkdir()
        for f in list(folder.iterdir()):
            f.rename(args.out/f.name)
        print(sums, end="")


if __name__ == "__main__":
    main()
