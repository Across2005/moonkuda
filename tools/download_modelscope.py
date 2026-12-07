"""Download GGUF shards from ModelScope with resume + size verification.

Usage:
  python tools/download_modelscope.py --manifest tools/moe_download_manifest.json

Manifest format:
  {"files": [{"model": "owner/name", "path": "dir/file.gguf", "size": <bytes>, "out": "local-name.gguf"}]}
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

CHUNK = 8 * 1024 * 1024


def download_one(model, path, size, out_path, max_retries=20):
    url = f"https://www.modelscope.cn/models/{model}/resolve/master/{path}"
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = out.stat().st_size if out.exists() else 0
    if done == size:
        print(f"  SKIP {out.name}: already complete ({size/1024**3:.2f} GB)", flush=True)
        return True
    if done > size:
        print(f"  WARN {out.name}: local {done} > remote {size}, restarting", flush=True)
        out.unlink()
        done = 0

    mode = "ab" if done > 0 else "wb"
    retries = 0
    last_report = time.time()
    with open(out, mode) as f:
        while done < size:
            end = min(done + CHUNK - 1, size - 1)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={done}-{end}"},
            )
            try:
                r = urllib.request.urlopen(req, timeout=60)
                data = r.read()
                if not data:
                    raise IOError("empty chunk")
                f.write(data)
                f.flush()
                done += len(data)
                retries = 0
                now = time.time()
                if now - last_report > 20:
                    pct = 100.0 * done / size
                    print(f"  {out.name}: {pct:.1f}% ({done/1024**3:.2f}/{size/1024**3:.2f} GB)", flush=True)
                    last_report = now
            except Exception as e:
                retries += 1
                if retries > max_retries:
                    print(f"  FAIL {out.name}: {e}", flush=True)
                    return False
                print(f"  retry {out.name} @{done/1024**3:.2f}GB ({retries}/{max_retries}): {str(e)[:80]}", flush=True)
                time.sleep(min(2 ** (retries - 1), 30))
    actual = out.stat().st_size
    if actual != size:
        print(f"  FAIL {out.name}: size {actual} != {size}", flush=True)
        return False
    print(f"  OK {out.name}: {size/1024**3:.2f} GB", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args()
    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    ok = True
    for item in man["files"]:
        if not download_one(item["model"], item["path"], item["size"], item["out"]):
            ok = False
    print("DOWNLOAD:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
