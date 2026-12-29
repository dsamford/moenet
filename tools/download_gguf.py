"""Fetch a pinned Nano text model. Requires Python 3.11+ and curl."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

MODELS = {
    "iq2": ("unsloth", "230bd63684ec5070de38c6feecec8ce2767de429", "UD-IQ2_XXS",
            26760020512, "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839"),
    "mxfp4": ("ggml-org", "f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b", "MXFP4",
              53382640032, "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347"),
}
BLOCK = 64 * 1024**2
LICENSE = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md"
CURL = ["curl", "-fsSL", "--proto", "=https", "--connect-timeout", "25", "--max-time", "240"]


def fetch(i, size, url):
    start = i * BLOCK
    end = min(size, start + BLOCK)
    for attempt in range(6):
        result = subprocess.run(CURL + ["-r", f"{start}-{end-1}", "--max-filesize",
                                        str(end-start), url], stdout=subprocess.PIPE)
        if result.returncode == 0 and len(result.stdout) == end-start:
            return i, result.stdout
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not read block {i}")


def download(root, workers, profile="iq2"):
    org, revision, quant, size, digest = MODELS[profile]
    name = f"NemoChonk-Nano-95B-A7B-Preview-{quant}.gguf"
    url = f"https://huggingface.co/{org}/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/{revision}/{name}"
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    partial = root / (name + ".partial")
    ledger = root / (name + ".blocks")
    if not target.exists():
        info = set()
        total = (size+BLOCK-1)//BLOCK
        if partial.exists() and ledger.exists():
            end = partial.stat().st_size
            info = {int(i) for i in ledger.read_text().split() if i.isdecimal()}
            info = {i for i in info if i < total and min((i+1)*BLOCK, size) <= end}
        if shutil.disk_usage(root).free < (total-len(info))*BLOCK + 2**30:
            raise RuntimeError("Insufficient space")
        notice = subprocess.check_output(CURL + [LICENSE])
        if b"Mistral" not in notice or b"ermission" not in notice:
            raise RuntimeError("Model license could not be retrieved")
        (root / "MISTRAL-LICENSE.md").write_bytes(notice)
        if not partial.exists() and ledger.exists():
            ledger.write_text("")
        pending = iter(i for i in range(total) if i not in info)
        before, start = len(info), time.monotonic()
        with partial.open("r+b" if partial.exists() else "xb") as dst, ledger.open("a") as log, ThreadPoolExecutor(workers) as pool:
            # Bound the number of buffered blocks, even on slow or retried requests.
            jobs = [pool.submit(fetch, i, size, url) for _, i in zip(range(workers), pending)]
            while jobs:
                task = next((j for j in jobs if j.done()), jobs[0])
                jobs.remove(task)
                i, data = task.result()
                dst.seek(i * BLOCK)
                dst.write(data)
                dst.flush()
                log.write(f"{i}\n")
                log.flush()
                info.add(i)
                if (len(info)-before) % 10 == 0 or len(info) == total:
                    speed = (len(info)-before)*BLOCK/(time.monotonic()-start)/1e6
                    print(f"{len(info)}/{total} blocks, {speed:.1f} MB/s", flush=True)
                nxt = next(pending, None)
                if nxt is not None:
                        jobs.append(pool.submit(fetch, nxt, size, url))
    source = target if target.exists() else partial
    print("Verifying", source, flush=True)
    with source.open("rb") as f:
        if source.stat().st_size != size or hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise RuntimeError("Model size or SHA-256 mismatch. Do not run this file.")
    if source == partial:
        partial.rename(target)
    # Store Python can redirect LocalAppData writes. Show a path Node can open.
    print("Verified", digest, target.resolve(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA", Path.home()/".cache")) / "Moenet" / "models")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--profile", choices=MODELS, default="iq2")
    args = parser.parse_args()
    download(args.dir, args.workers, args.profile)
