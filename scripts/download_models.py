"""Fetch the model files the agent needs, verifying SHA-256 for each one.

    python scripts/download_models.py            # everything (~4.6 GB)
    python scripts/download_models.py --only 2b  # smaller VLM + speech model
"""
import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"
UA = {"User-Agent": "model-downloader/1.0"}
HF = {
    "4b": ("Qwen/Qwen3-VL-4B-Instruct-GGUF",
           ["Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"]),
    "2b": ("Qwen/Qwen3-VL-2B-Instruct-GGUF",
           ["Qwen3VL-2B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"]),
}
STT_TAG = "https://api.github.com/repos/k2-fsa/sherpa-onnx/releases/tags/asr-models"
STT = "sherpa-onnx-streaming-zipformer-en-kroko-2025-08-06"


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, size, digest):
    if dest.exists() and dest.stat().st_size == size and sha256(dest) == digest:
        print(f"ok      {dest.name}", flush=True)
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(8):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                mode = "ab" if r.status == 206 else "wb"
                with open(part, mode) as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
        except OSError as e:
            print(f"retry   {dest.name}: {e}", flush=True)
    if sha256(part) != digest:
        part.unlink()
        raise SystemExit(f"checksum mismatch for {dest.name}; run again")
    part.replace(dest)
    print(f"fetched {dest.name} ({size / 1e9:.2f} GB, sha256 verified)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(HF), help="fetch just one vision model")
    args = ap.parse_args()
    MODELS.mkdir(exist_ok=True)

    asset = next(a for a in get_json(STT_TAG)["assets"] if a["name"] == STT + ".tar.bz2")
    if not (MODELS / "stt" / STT / "tokens.txt").exists():
        tar = MODELS / asset["name"]
        fetch(asset["browser_download_url"], tar, asset["size"], asset["digest"].split(":")[1])
        with tarfile.open(tar) as t:
            t.extractall(MODELS / "stt", filter="data")
        tar.unlink()
    print(f"ok      {STT}", flush=True)

    for key in [args.only] if args.only else HF:
        repo, files = HF[key]
        tree = {f["path"]: f for f in get_json(f"https://huggingface.co/api/models/{repo}/tree/main")}
        for name in files:
            fetch(f"https://huggingface.co/{repo}/resolve/main/{name}", MODELS / name,
                  tree[name]["size"], tree[name]["lfs"]["oid"])


if __name__ == "__main__":
    main()
