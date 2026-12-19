"""Start llama.cpp's server with the settings the agent expects.

    python scripts/serve_model.py            # 4B model
    python scripts/serve_model.py --size 2b  # faster, less accurate

Finds llama-server on PATH, in ~/llama.cpp, or wherever LLAMA_SERVER points.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

MODELS = Path(__file__).resolve().parent.parent / "models"


def command(size="4b", port=8091):
    home = Path.home() / "llama.cpp"
    exe = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server") or next(
        (str(p) for p in (home / "llama-server.exe", home / "llama-server") if p.exists()), None)
    if not exe:
        sys.exit("llama-server not found. Install llama.cpp or set LLAMA_SERVER to its path.")
    name = f"Qwen3VL-{size.upper()}-Instruct"
    return [exe, "-m", str(MODELS / f"{name}-Q4_K_M.gguf"), "--mmproj", str(MODELS / f"mmproj-{name}-Q8_0.gguf"),
            "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", "4096", "-np", "1", "-fa", "on"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", choices=["2b", "4b"], default="4b")
    ap.add_argument("--port", type=int, default=8091)
    args = ap.parse_args()
    sys.exit(subprocess.call(command(args.size, args.port)))
