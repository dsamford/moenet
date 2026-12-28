"""Fetch the pinned text-only comparison model. Requires Python 3.11+ and curl."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

NAME = "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
URL = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf"
DIGEST = "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839"
SIZE = 26760020512
BLOCK = 64 * 1024**2
LICENSE = "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/001e8a39c5a0559a4da5683056bcc5547f0a2a18/LICENSE.md"
CURL = ["curl", "-fsSL", "--proto", "=https", "--connect-timeout", "25", "--max-time", "240"]


def fetch(i):
    start = i * BLOCK
    end = min(SIZE, start + BLOCK)
    for attempt in range(6):
        result = subprocess.run(CURL + ["-r", f"{start}-{end-1}", "--max-filesize",
                                        str(end-start), URL], stdout=subprocess.PIPE)
        if result.returncode == 0 and len(result.stdout) == end-start:
            return i, result.stdout
        time.sleep(2**attempt)
    raise RuntimeError(f"Could not read block {i}")


def download(root, workers):
    root.mkdir(parents=True, exist_ok=True)
    target = root / NAME
    partial = root / (NAME + ".partial")
    ledger = root / (NAME + ".blocks")
    if not target.exists():
        info = set()
        total = (SIZE+BLOCK-1)//BLOCK
        if partial.exists() and ledger.exists():
            end = partial.stat().st_size
            info = {int(i) for i in ledger.read_text().split() if i.isdecimal()}
            info = {i for i in info if i < total and min((i+1)*BLOCK, SIZE) <= end}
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
            jobs = [pool.submit(fetch, i) for _, i in zip(range(workers), pending)]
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
                    jobs.append(pool.submit(fetch, nxt))
    source = target if target.exists() else partial
    print("Verifying", source, flush=True)
    with source.open("rb") as f:
        if source.stat().st_size != SIZE or hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise RuntimeError("Model size or SHA-256 mismatch. Do not run this file.")
    if source == partial:
        partial.rename(target)
    print("Verified", DIGEST, target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path(os.environ.get("LOCALAPPDATA", Path.home()/".cache")) / "Moenet" / "models")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    download(args.dir, args.workers)
