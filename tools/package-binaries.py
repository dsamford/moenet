"""Package portable GPU trial runtimes from a Git snapshot and pinned binary inputs.

Run python tools/package-binaries.py v0.1.0-alpha.12 after package-release.mjs.
For a local smoke test, add --preview to package the current staged Git tree.
Requires Python 3.13 and Windows tar.exe with Zstandard support.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import stat
import subprocess
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
DEPS = CACHE / "release-deps"
LLAMA = CACHE / "llama.cpp-b13735"
# Output folders of runtime/backend/build-linux.sh and runtime/backend/cuda/build.ps1.
LINUX_NATIVE = CACHE / "linux-native"
# Output folder of runtime/backend/sycl/build-linux.sh.
LINUX_SYCL = CACHE / "linux-sycl"
# Output folder of runtime/backend/cuda/build-linux.sh.
LINUX_CUDA = CACHE / "linux-cuda"
WINDOWS_NATIVE = CACHE / "windows-native"
# For NVIDIA cards before Ampere. The Windows file is optional, because it takes a second toolkit (build.ps1 -Legacy).
# There these cards are theoretically supported, but untested, and a package need not wait for a test.
WINDOWS_LEGACY = "moenet_cuda_legacy.dll"
LINUX_LEGACY = "libmoenet_cuda_legacy.so"
NODE = "node-v22.23.2"
TAG = re.compile(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[a-z]+\.[0-9]+)?")
OPENSSL = "mingw-w64-ucrt-x86_64-openssl-4.1.1-3-any.pkg.tar.zst"
PINNED = {
    DEPS / f"{NODE}-win-x64.zip": "1177b4137ba5adaa56354ae40f1080c7450e8ae09cecb47da459d1c52ac99f97",
    DEPS / f"{NODE}-linux-x64.tar.xz": "d60acfe00a2932254bb0ad20e01b0d74397a0875595de719654b214f4b03f307",
    DEPS / OPENSSL: "1359ca71bb15cabd8104a0421eaf88af72e3fbaec56c8789fcb28678908e9a12",
    CACHE / "llama/ggml-vulkan.dll": "ddc60c5606c6018e32703955d93fe917952d634b434ca2e53d364125042e34a3",
    CACHE / "linux-bundle-return/moenet-segment": "000a2cf50f38224e919a3d1f6b4bebd7381a594069644dcfc0682005735c16bb",
    CACHE / "linux-bundle-return/moenet-decode": "9105e1c45702eb4a2b758ca6d1b7aaf749e653067e3761fd11852f735f913a75",
    CACHE / "linux-bundle-return/moenet-vulkan-info": "6ebde4b9fd2357a011477928851447e0e0181d119211ac860036d3ee604408d0",
    # Any machine can reproduce these with runtime/backend/build-linux.sh.
    LINUX_NATIVE / "moenet-segment-native": "35068f36fbc98980a463d40b18b9f8450edb97c22681a4919507afb3f94289c6",
    LINUX_NATIVE / "moenet-native-check": "f6f8d1d8fb6a1b2c64dfb23668363d1c4e5d27e16480140a3283fe7d59794cfd",
    LINUX_NATIVE / "libmoenet_cpu.so": "9ec5db69fb5412b5df4448a28b0d38d3a2250012b1fa412419ce679e27a718b2",
    LINUX_NATIVE / "libmoenet_hip.so": "1fcf9fbb08851f31d3c1707769b81bba6d18c11c29ffbf736c98289ca90ba70d",
    LINUX_SYCL / "libmoenet_sycl.so": "31264d033401ae88cff1d90744918b8fb912c2aaee426b8da06616a3785418b9",
    LINUX_CUDA / "libmoenet_cuda.so": "340360706678cd745ddb35485f4ae44b86bba6a4f7e8eebb06ec98d6fb6beefa",
    LINUX_CUDA / LINUX_LEGACY: "2b544eb3f4f6b4e8385e87261288fa262c96c6a069a4ebef3467fd34037af269",
    LINUX_NATIVE / "LICENSE-hip": "b185aaa652b0bf066c37a0d6314ce4bf4521e4a3c9bf46edd2f6a777ac522223",
    LLAMA / "LICENSE": "94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d",
    LLAMA / "licenses/LICENSE-jsonhpp": "c0d068392ea65358b798b8c165103560f06e9e3b38c4ab4e2d8810a7b931af86",
    LLAMA / "licenses/LICENSE-shaderc": "41441f1c0fbb0da00f21c706a4a7ef1bc1e83327161520d59f7ae75eaef3b256",
}
WINDOWS_BUILD = (
    "moenet-decode.exe", "moenet-vulkan-info.exe", "moenet-segment.exe",
    "ggml-cpu.dll", "ggml-base.dll", "ggml.dll", "llama.dll",
)
NATIVE_BUILD = ("moenet-segment-native.exe", "moenet-native-check.exe", "moenet_cpu.dll", "moenet_cuda.dll")
# Never copy the working tree, caches or local configurations wholesale.
REQUIRED = {
    "LICENSE", "THIRD_PARTY_NOTICES.md", "package.json", "docs/gpu-quickstart.md", "docs/late-shaders.md",
    "docs/native-windows.md", "docs/native-backends.md", "docs/native-sycl.md", "docs/linux-vulkan.md", "docs/macos-worker.md", "docs/mi50.md", "docs/tesla-p40.md", "docs/layer-files.md", "docs/more-machines.md", "tools/link-check.mjs",
    "docs/elastic-host.md", "docs/mixed-gpu-placement.md",
    "packaging/moenet.cmd", "packaging/moenet", "runtime/text.mjs", "runtime/wan.mjs",
    "tools/compare-text.mjs", "tools/native-long.mjs", "tools/native-parity.mjs",
    "tools/paired-long.json", "tools/residential.json", "results/native-stage-16384.json",
    "tools/gpu-benchmark.mjs", "tools/gpu-quality.mjs",
    "tools/brief-renderer.mjs", "tools/compliant-handover.mjs", "tools/history-workloads.mjs", "tools/quality-cases.mjs", "tools/gpu-quality-suite.mjs", "docs/gpu-quality-suite.md",
    "tools/gpu-plan.mjs", "tools/gpu-sites.mjs", "tools/gpu-setup.mjs",
    "docs/gpu-return-comparison.md", "runtime/wan/wan-history.mjs", "tools/gpu-return-comparison.mjs",
    "docs/gpu-depth-experiments.md", "docs/gpu-telemetry.md",
    "tools/expert-report.mjs", "tools/expert-totals.mjs", "docs/expert-coordinator.md",
    "runtime/wan/resident-experts.mjs", "tools/resident-planner.mjs", "tools/resident-demand.mjs",
    "runtime/wan/nano-split.mjs", "runtime/wan/nano-split-layout.mjs", "runtime/wan/expert-pool.mjs",
  "runtime/wan/flash-pools.mjs", "runtime/wan/resident-exact.mjs", "tools/resident-exact.mjs",
  "runtime/wan/hierarchical-placement.mjs",
  "runtime/wan/border-cost.mjs", "docs/hierarchical-placement.md", "runtime/wan/placement-topology.mjs", "runtime/wan/flash-assignment.mjs", "runtime/wan/private-price-cost.mjs",
  "tools/expert-place.mjs", "docs/expert-pools.md",
  "runtime/wan/private-experts.mjs", "runtime/wan/flash-private-plan.mjs", "runtime/wan/nano-private-plan.mjs", "tools/private-experts.mjs",
  "runtime/wan/private-prices.mjs", "runtime/wan/private-search.mjs", "tools/private-prices.mjs", "docs/private-experts.md",
    "runtime/wan/private-list-file.mjs", "runtime/wan/private-quotes.mjs", "runtime/wan/nano-private-search.mjs",
    "tools/private-nano.mjs", "runtime/wan/placement-topology.mjs",
    "tools/expert-inspect.mjs", "tools/expert-profile.mjs", "tools/expert-pairs.mjs", "tools/expert-stability.mjs",
    "tools/nano-profile.json", "docs/resident-experts.md",
    "tools/gpu-cli.mjs", "tools/flash-trial.mjs", "tools/flash-qualify.mjs", "tools/gpu-registration.mjs", "runtime/wan/gpu-transfer.mjs",
    "tools/flash-peer-links.mjs", "tools/flash-discovery.mjs", "tools/flash-auto.mjs", "tools/flash-connect.mjs",
    "runtime/wan/wan-depth.mjs", "runtime/wan/wan-marginal.mjs", "runtime/wan/gpu-experiment.mjs", "runtime/wan/gpu-site.mjs", "runtime/wan/gpu-bin.mjs", "runtime/wan/gpu-env.mjs",
    "runtime/wan/gpu-discovery.mjs","runtime/wan/elastic-placement.mjs","runtime/wan/elastic-pool.mjs","runtime/wan/resident-memory.mjs","runtime/wan/gpu-native.mjs", "runtime/wan/gpu-cards.mjs", "runtime/wan/gpu-selftest.mjs", "runtime/wan/gpu-blocktest.mjs", "runtime/wan/run-report.mjs", "runtime/wan/run-sampler.mjs", "tools/gpu-report.mjs",
    "runtime/wan/wan-cost.mjs", "runtime/wan/cuda-coordinator.mjs", "docs/wan-cost.md", "docs/verified-ahead.md", "tools/wan-fit.mjs",
    "runtime/wan/lanes.mjs", "runtime/wan/gpu-memory.mjs", "runtime/wan/gpu-model.mjs", "runtime/wan/split.mjs",
    "runtime/wan/layer-files.mjs", "runtime/wan/layer-hashes.mjs", "tools/gpu-layers.mjs",
    "examples/gpu-windows.json", "examples/gpu-linux.json",
    "examples/gpu-windows-2gpu.json", "examples/gpu-linux-2gpu.json",
}
RUNTIME = re.compile(r"(?:tools/gpu-[a-z0-9-]+\.mjs|runtime/wan/[a-z0-9-]+\.mjs)")
PATCHES = {"compact-loader", "cpu-source", "cuda-draft-graph", "gpu-guard", "local-state", "patch", "segment-graph"}


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def snapshot(oid):
    paths = set(git("ls-tree", "-r", "--name-only", oid).decode().splitlines())
    if missing := REQUIRED - paths:
        raise SystemExit(f"Missing source files in snapshot: {sorted(missing)}")
    selected = REQUIRED | {p for p in paths if RUNTIME.fullmatch(p) and Path(p).stem not in PATCHES}
    data = git("archive", "--format=tar", oid, "--", *sorted(selected))
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as archive:
        for entry in archive:
            if entry.isfile():
                files[entry.name] = archive.extractfile(entry).read()
    if files.keys() != selected:
        raise SystemExit("Source snapshot does not match the regular file allowlist")
    # The quickstart becomes the package README. Keep the native guides next
    # to each other and adjust their links back to the relocated quickstart.
    files["README.md"] = files.pop("docs/gpu-quickstart.md")
    for guide in sorted(path for path in files if path.startswith("docs/") and path.endswith(".md")):
        files["README.md"] = files["README.md"].replace(b"](" + Path(guide).name.encode(), b"](" + guide.encode())
        files[guide] = files[guide].replace(b"](gpu-quickstart.md", b"](../README.md")
    # Keep references to source-only material pinned to the release commit.
    for page in ("gpu-placement.md", "expert-layers.md", "gpu-sites.md"):
        local = b"](" + page.encode()
        remote = f"](https://github.com/dsamford/moenet/blob/{oid}/docs/{page}".encode()
        files["docs/mixed-gpu-placement.md"] = files["docs/mixed-gpu-placement.md"].replace(local, remote)
    files["notices/LICENSE-llama.cpp"] = (LLAMA / "LICENSE").read_bytes()
    for name in ("jsonhpp", "shaderc"):
        files[f"notices/LICENSE-{name}"] = (LLAMA / f"licenses/LICENSE-{name}").read_bytes()
    return files


# The JS advertises 16 rows. Reject stale native components before bundling
# them, even when the previous worker already supports shader diagnostics.
def check_native(name, data):
    required = {
        "moenet-decode.exe": (b"MOENET_GPU_NAME", b"costPolicyVersion", b"extendPolicyVersion", b"trueAheadVersion", b"MOENET_RETURN_HEAD", b"invalid replay batch", b"MOENET_WARMUP", b"MOENET_PIPELINE", b"warmup", b"MOENET_GPU_ROWS", b"MOENET_GPU_DRAFTS"),
        # The whole engine is in the program on Linux.
        "moenet-decode": (b"MOENET_GPU_NAME", b"costPolicyVersion", b"extendPolicyVersion", b"trueAheadVersion", b"MOENET_RETURN_HEAD", b"invalid replay batch", b"MOENET_WARMUP", b"MOENET_PIPELINE", b"warmup", b"MOENET_GPU_ROWS", b"MOENET_GPU_DRAFTS", b"MOENET_MTP_REF", b"MOENET_PIPE"),
        "moenet-segment.exe": (b"MOENET_GPU_NAME", b"MOENET_LAYER_FILES", b"MOENET_SEND_AHEAD", b"MOENET_TAIL_GGUF", b"MOENET_GPU_ROWS", b"MOENET_GPU_DRAFTS",),
        "llama.dll": (b"moenet_returns_head", b"moenet_submit", b"moenet_collect", b"moenet_phase", b"moenet_seed_prefix_rows", b"moenet_layers"),
        "moenet-segment-native": (b"MOENET_LAYER_FILES", b"MOENET_SEND_AHEAD", b"--devices", b"MOENET_TAIL_GGUF", b"MOENET_GPU_MEMORY"),
        "moenet-segment-native.exe": (b"MOENET_LAYER_FILES", b"MOENET_SEND_AHEAD", b"--devices", b"MOENET_TAIL_GGUF", b"MOENET_GPU_MEMORY"),
        # The launcher matches cards by the location function. NVFP4 experts need the FP4 path.
        "libmoenet_hip.so": (b"mnb_device_location",),
        # The search path lets it find a runtime installed by Intel's package.
        "libmoenet_sycl.so": (b"mnb_device_location", b"/opt/intel/oneapi/umf/", b"zeInitDrivers"),
        "moenet_cuda.dll": (b"mnb_device_location", b"fp4"),
        "libmoenet_cuda.so": (b"mnb_device_location", b"fp4"),
        "moenet_cuda_legacy.dll": (b"mnb_device_location", b"cuda_legacy", b"sm_61"),
        "libmoenet_cuda_legacy.so": (b"mnb_device_location", b"cuda_legacy", b"sm_61"),
        "moenet-segment": (b"MOENET_SEND_AHEAD", b"MOENET_TAIL_GGUF", b"MOENET_GPU_SHADERS", b"MOENET_GPU_ROWS", b"MOENET_GPU_DRAFTS", b"MOENET_LAYER_FILES", b"MOENET_GPU_NAME"),
    }
    for marker in required.get(name, ()):
        if marker not in data:
            raise SystemExit(f"Rebuild {name} for the current GPU protocol (missing {marker.decode()})")


def windows(files):
    release = CACHE / "wan-build/bin/Release"
    native = NATIVE_BUILD + (WINDOWS_LEGACY,) * (WINDOWS_NATIVE / WINDOWS_LEGACY).exists()
    if WINDOWS_LEGACY not in native:
        print(f"Without {WINDOWS_LEGACY}: this Windows package cannot use NVIDIA cards before Ampere")
    for name in WINDOWS_BUILD + native:
        data = ((WINDOWS_NATIVE if name in native else release) / name).read_bytes()
        offset = int.from_bytes(data[60:64], "little")
        if not data.startswith(b"MZ") or data[offset:offset + 6] != b"PE\0\0\x64\x86":
            raise SystemExit(f"Expected x64 PE file: {name}")
        check_native(name, data)
        files["bin/" + name] = data
    files["bin/ggml-vulkan.dll"] = (CACHE / "llama/ggml-vulkan.dll").read_bytes()
    with zipfile.ZipFile(DEPS / f"{NODE}-win-x64.zip") as z:
        files["bin/node.exe"] = z.read(f"{NODE}-win-x64/node.exe")
        files["notices/LICENSE-node"] = z.read(f"{NODE}-win-x64/LICENSE")
    for name in ("bin/openssl.exe", "bin/libcrypto-4-x64.dll", "bin/libssl-4-x64.dll",
                 "etc/ssl/openssl.cnf", "share/licenses/openssl/LICENSE"):
        dest = "notices/LICENSE-openssl" if name.endswith("/LICENSE") else "bin/" + Path(name).name
        files[dest] = subprocess.check_output(["tar.exe", "-xOf", DEPS / OPENSSL, "ucrt64/" + name])


def linux(files):
    for name in ("moenet-segment", "moenet-decode", "moenet-vulkan-info"):
        files["bin/" + name] = (CACHE / "linux-bundle-return" / name).read_bytes()
    for name in ("moenet-segment-native", "moenet-native-check", "libmoenet_cpu.so", "libmoenet_hip.so"):
        files["bin/" + name] = (LINUX_NATIVE / name).read_bytes()
    # Intel's runtime is not bundled: its licence sets terms for passing it on. docs/native-sycl.md has the installation.
    files["bin/libmoenet_sycl.so"] = (LINUX_SYCL / "libmoenet_sycl.so").read_bytes()
    for name in ("libmoenet_cuda.so", LINUX_LEGACY):
        files["bin/" + name] = (LINUX_CUDA / name).read_bytes()
    files["notices/LICENSE-hip"] = (LINUX_NATIVE / "LICENSE-hip").read_bytes()
    for name in ("moenet-segment", "moenet-decode", "moenet-segment-native", "libmoenet_hip.so", "libmoenet_sycl.so", "libmoenet_cuda.so", LINUX_LEGACY):
        check_native(name, files["bin/" + name])
    # Stream past npm, headers and all other entries. Never extract a tarball onto disk.
    wanted = {f"{NODE}-linux-x64/bin/node": "bin/node", f"{NODE}-linux-x64/LICENSE": "notices/LICENSE-node"}
    with tarfile.open(DEPS / f"{NODE}-linux-x64.tar.xz", mode="r|xz") as archive:
        for entry in archive:
            if entry.name in wanted and entry.isfile():
                files[wanted.pop(entry.name)] = archive.extractfile(entry).read()
                if not wanted:
                    break
    if wanted:
        raise SystemExit(f"Missing Node files: {list(wanted)}")


def payload(common, platform, version, oid):
    files = common.copy()
    cmd = files.pop("packaging/moenet.cmd")
    sh = files.pop("packaging/moenet")
    if platform == "win32":
        files["moenet.cmd"] = cmd.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        windows(files)
    else:
        files["moenet"] = sh.replace(b"\r\n", b"\n")
        linux(files)
    if not all(files.values()):
        raise SystemExit("Empty payload file")
    manifest = {
        "version": version, "platform": platform, "arch": "x64", "commit": oid,
        "sha256": {name: hashlib.sha256(files[name]).hexdigest() for name in sorted(files)},
    }
    files["bundle.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    return files


def entries(root, files):
    for name in sorted(files):
        executable = name in ("moenet", "moenet.cmd") or (name.startswith("bin/") and not name.endswith(".cnf"))
        yield f"{root}/{name}", files[name], 0o755 if executable else 0o644


def package(folder, root, files, platform):
    if platform == "win32":
        path = folder / (root + ".zip")
        with zipfile.ZipFile(path, "x") as archive:
            for name, data, mode in entries(root, files):
                entry = zipfile.ZipInfo(name)  # Fixed 1980 timestamp, no host paths.
                entry.create_system = 3
                entry.external_attr = (stat.S_IFREG | mode) << 16
                archive.writestr(entry, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    else:
        path = folder / (root + ".tar.gz")
        with path.open("xb") as raw, gzip.GzipFile("", "wb", 6, raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
                for name, data, mode in entries(root, files):
                    entry = tarfile.TarInfo(name)
                    entry.mode, entry.size = mode, len(data)
                    archive.addfile(entry, io.BytesIO(data))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", nargs="?", help="Release tag, e.g. v0.1.0-alpha.12")
    parser.add_argument("--preview", action="store_true", help="Use the staged tree and a fresh cache directory")
    args = parser.parse_args()
    tag = args.tag
    if tag is not None and not TAG.fullmatch(tag):
        parser.error("Invalid tag")
    if args.preview:
        oid = git("write-tree").decode().strip()
    else:
        if not tag:
            parser.error("Specify a release tag or use --preview")
        oid = git("rev-parse", "--verify", "refs/tags/" + tag + "^{commit}").decode().strip()
        if oid != git("rev-parse", "HEAD").decode().strip():
            raise SystemExit("Check out the tag to package")
    for path, digest in PINNED.items():
        if sha(path) != digest:
            raise SystemExit(f"SHA-256 mismatch: {path}")
    common = snapshot(oid)
    version = json.loads(common["package.json"])["version"]
    if not TAG.fullmatch("v" + version) or (tag is not None and tag != "v" + version):
        raise SystemExit("Package version mismatch")
    tag = "v" + version
    if args.preview:
        output = Path(tempfile.mkdtemp(prefix="binary-preview-", dir=CACHE))
        checksums = b""
    else:
        output = ROOT / "dist" / tag
        checksums = (output / "SHA256SUMS").read_bytes()
        expected = []
        for suffix in ("zip", "tar.gz"):
            source = output / f"moenet-{tag}-source.{suffix}"
            expected.append(f"{sha(source)}  {source.name}\n")
        if checksums != "".join(expected).encode():
            raise SystemExit("Expected verified source-only SHA256SUMS from package-release.mjs")
    print(output, flush=True)
    # Stage both archives before publishing either into the release directory.
    with tempfile.TemporaryDirectory(dir=output) as staging:
        folder = Path(staging)
        archives = []
        for platform, label in (("win32", "windows"), ("linux", "linux")):
            path = package(folder, f"moenet-{tag}-{label}-x64", payload(common, platform, version, oid), platform)
            if (output / path.name).exists():
                raise SystemExit(f"Refusing to overwrite {path.name}")
            line = f"{sha(path)}  {path.name}\n"
            print(line, end="", flush=True)
            checksums += line.encode()
            archives.append(path)
        sums = folder / "SHA256SUMS"
        sums.write_bytes(checksums)
        for path in archives:
            path.rename(output / path.name)
        sums.replace(output / sums.name)


if __name__ == "__main__":
    main()
