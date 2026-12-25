"""Optional local judge setup for Windows x64 and CUDA 12.4. Downloads ~3.30 GB."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
from pathlib import Path
import shutil
import time
from urllib.request import urlopen, Request
import zipfile

BASE = Path(__file__).resolve().parent / "local_judge"
RELEASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13649/"
MODEL = "Qwen3-4B-Q4_K_M.gguf"
FILES = {
    MODEL: ("https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/main/",
            "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
            2497280256),
    "cudart-llama-bin-win-cuda-12.4-x64.zip":
        (RELEASE, "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6", 391443627),
    "llama-b13649-bin-win-cuda-12.4-x64.zip":
        (RELEASE, "50b4244995f05c3a1d98750f0a5f78230a2de045b295508a45c60aba71be17ab", 409746822),
}


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {path}")


def fetch_one(chunk):
    path, url, start, end, size = chunk
    for trial in range(5):
        offset = start + (path.stat().st_size if path.exists() else 0)
        if offset == end:
            return
        req = Request(url, headers={"Range": f"bytes={offset}-{end-1}"})
        try:
            with urlopen(req, timeout=60) as resp:
                if resp.headers.get("Content-Range") != f"bytes {offset}-{end-1}/{size}":
                    raise ValueError("Download needs a server that supports HTTP byte ranges")
                with path.open("ab") as fp:
                    shutil.copyfileobj(resp, fp, 512 * 1024)
            if path.stat().st_size == end - start:
                return
        except (OSError, IncompleteRead):
            time.sleep(2 + trial)
    raise OSError(f"Could not download {path}. Re-run to resume.")


def prepare(name, jobs, mirror):
    base, sha, n = FILES[name]
    if name == MODEL and mirror == "modelscope":
        base = "https://www.modelscope.cn/models/Qwen/Qwen3-4B-GGUF/resolve/master/"
    path = BASE / name
    if path.exists():
        check(path, sha)
    else:
        step = 4 * 1024 * 1024
        chunks = [(BASE / f"{name}.{start}.part", base + name, start, min(start + step, n), n)
                  for start in range(0, n, step)]
        with ThreadPoolExecutor(jobs) as pool:
            for i, _ in enumerate(pool.map(fetch_one, chunks), start=1):
                print(name, i, "/", len(chunks), flush=True)
        assembled = BASE / (name + ".tmp")
        with assembled.open("wb") as dest:
            for piece, *_ in chunks:
                with piece.open("rb") as src:
                    shutil.copyfileobj(src, dest)
        check(assembled, sha)
        assembled.replace(path)
        for piece, *_ in chunks:
            piece.unlink()
    if name.endswith(".zip"):
        with zipfile.ZipFile(path) as archive:
            archive.extractall(BASE / "bin")
    print("Verified", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=6, choices=range(1, 25))
    parser.add_argument("--mirror", choices=["huggingface", "modelscope"], default="huggingface")
    args = parser.parse_args()
    BASE.mkdir(exist_ok=True)
    for name in FILES:
        prepare(name, args.jobs, args.mirror)
