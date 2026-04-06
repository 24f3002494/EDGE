#!/usr/bin/env python3
"""
download_minilm.py
------------------
Downloads the MiniLM-L6-v2 ONNX model (~23 MB) into assets/models/.
Run once before `flutter pub get`.

Usage:
    python download_minilm.py
"""

import os
import urllib.request

URL = (
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/"
    "resolve/main/onnx/model.onnx"
)
DEST = os.path.join("assets", "models", "minilm.onnx")


def download():
    os.makedirs(os.path.dirname(DEST), exist_ok=True)

    if os.path.exists(DEST):
        print(f"Already exists: {DEST} — skipping download.")
        return

    print(f"Downloading MiniLM ONNX model to {DEST} …")

    def progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, downloaded * 100 // total_size)
            mb = downloaded / 1_000_000
            total_mb = total_size / 1_000_000
            print(f"\r  {pct}%  {mb:.1f} MB / {total_mb:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(URL, DEST, reporthook=progress)
    print(f"\nDone → {DEST}")


if __name__ == "__main__":
    download()