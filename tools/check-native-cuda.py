"""Run the standalone Windows CUDA checks and preserve every line for review."""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

CHECKER = "moenet-native-check.exe"


def cases(fp4):
    for path in (["cuda", "fp4"] if fp4 else ["cuda"]):
        for size in ["small", "full"]:
            args = ["--backend", "cuda"]
            if size == "small":
                args.append("--small")
            if path == "fp4":
                args.extend(["--path", "fp4"])
            yield f"{path}-{size}", args


def verdict(name, code, log):
    if code != 0:
        return f"checker exited {code}"
    if not re.search(r"(?:^|\n)PASSED: 0 of [1-9]\d* checks failed\Z", log.rstrip()):
        return "missing final pass count"
    fp4 = name.startswith("fp4-")
    for path in (["fp4", "matrix"] if fp4 else ["matrix", "dot", "baseline"]):
        if f"path {path}: passed" not in log.splitlines():
            return f"missing pass for {path}"
    if fp4:
        # The fixture covers 16 x 16 codes with 127 x 127 scales. Reject a truncated sweep.
        if "emulated" in log.lower() or not re.search(
            r"FP4 test: 4129024 products of every pair of codes and scales exact, sums within 1e-6, scale rows (in order|exchanged)\s*$",
            log, re.MULTILINE,
        ):
            return "missing native FP4 product check"
    return "passed"


def report(out, runs):
    # Keep build output and paths out of the handoff. Review even the raw checker
    # output before sharing, since a runtime error may include local paths.
    with (out / "checks.txt").open("w", encoding="utf-8", newline="\n") as combined:
        for row in runs:
            raw = (out / (row["name"] + ".txt")).read_text(encoding="utf-8", errors="replace")
            row["verdict"] = verdict(row["name"], row["exit"], raw)
            print(">", CHECKER, *row["args"], file=combined)
            print(raw, end="" if raw.endswith("\n") else "\n", file=combined)
            print(f'Exit {row["exit"]}, {row["seconds"]:.3f} s, {row["verdict"]}\n', file=combined)
    (out / "runs.json").write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary_dir", type=Path)
    parser.add_argument("out", type=Path, help="new directory under results/local")
    parser.add_argument("--fp4", action="store_true", help="also run both sm_120a hardware checks")
    parser.add_argument("--device", type=int)
    parser.add_argument("--threads", type=int, help="CPU reference threads")
    opt = parser.parse_args()
    extra = []
    for key, minimum in [("device", 0), ("threads", 1)]:
        value = getattr(opt, key)
        if value is not None:
            if value < minimum:
                parser.error(f"--{key} must be at least {minimum}")
            extra += [f"--{key}", str(value)]
    root = opt.binary_dir.resolve()
    hashes = {}
    for name in (CHECKER, "moenet_cpu.dll", "moenet_cuda.dll"):
        binary = root / name
        if not binary.is_file():
            parser.error(f"Missing {binary}")
        hashes[name] = hashlib.sha256(binary.read_bytes()).hexdigest()
    out = opt.out
    if out.exists():
        parser.error("choose a fresh output directory")
    out.mkdir(parents=True)
    (out / "binaries.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
    runs = []
    for name, flags in cases(opt.fp4):
        args = flags + extra
        print(">", CHECKER, *args, flush=True)
        path = out / (name + ".txt")
        start = time.monotonic()
        with path.open("xb") as stream:
            result = subprocess.run([str(root / CHECKER), *args], cwd=root,
                                    stdout=stream, stderr=subprocess.STDOUT)
        elapsed = round(time.monotonic() - start, 3)
        runs.append(dict(name=name, args=args, exit=result.returncode, seconds=elapsed))
        report(out, runs)
        print(name, runs[-1]["verdict"], elapsed, "s", flush=True)
        if result.returncode not in (0, 1, 2, 3) or re.search(
            r"launch timeout|timed out|driver reset|device lost|device-side assert|illegal memory access|display driver stopped",
            path.read_text(encoding="utf-8", errors="replace"), re.IGNORECASE,
        ):
            raise SystemExit("Stopped after a possible GPU/driver fault. Inspect the raw log before retrying.")
    return int(any(row["verdict"] != "passed" for row in runs))


if __name__ == "__main__":
    raise SystemExit(main())
