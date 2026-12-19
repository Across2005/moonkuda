"""Parallel ranged download from ModelScope with chunk parts + verification.

Same manifest format as download_modelscope.py. Each file is split into fixed
chunks downloaded into `<out>.parts/chunk_NNNNN.part` concurrently, then
concatenated in order to `<out>`. Interrupted downloads resume by skipping
complete chunk files.

Usage:
  python tools/download_modelscope_parallel.py --manifest <manifest.json> [--workers 8] [--chunk-mb 16]
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0"


def fetch_chunk(url, start, end, part_path, max_retries=30):
    size = end - start + 1
    if os.path.exists(part_path) and os.path.getsize(part_path) == size:
        return size
    last_err = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                status = getattr(r, "status", 200)
                data = r.read()
            if status != 206:
                raise IOError(f"expected 206 got {status}")
            if len(data) != size:
                raise IOError(f"short read {len(data)} != {size}")
            tmp = part_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, part_path)
            return size
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** min(attempt, 5), 30))
    raise IOError(f"chunk {start}-{end} failed: {last_err}")


def download_one(item, workers, chunk_bytes):
    model, path, remote_size, out_path = (
        item["model"],
        item["path"],
        int(item["size"]),
        item["out"],
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == remote_size:
        print(f"  SKIP {out.name}: already complete ({remote_size/1024**3:.2f} GB)", flush=True)
        return True
    if out.exists():
        print(f"  remove partial {out.name} ({out.stat().st_size} B)", flush=True)
        out.unlink()
    parts_dir = Path(str(out) + ".parts")
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://www.modelscope.cn/models/{model}/resolve/master/{path}"
    n_chunks = (remote_size + chunk_bytes - 1) // chunk_bytes
    tasks = []
    for i in range(n_chunks):
        start = i * chunk_bytes
        end = min(start + chunk_bytes - 1, remote_size - 1)
        part = parts_dir / f"chunk_{i:05d}.part"
        tasks.append((i, start, end, str(part)))
    print(
        f"  {out.name}: {remote_size/1024**3:.2f} GB, {n_chunks} chunks, workers={workers}",
        flush=True,
    )
    done_bytes = 0
    t0 = time.time()
    last_report = time.time()
    ok = True
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(fetch_chunk, url, start, end, part): (i, end - start + 1)
            for (i, start, end, part) in tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            i, sz = futs[fut]
            try:
                got = fut.result()
                done_bytes += got
            except Exception as e:
                print(f"  FAIL {out.name} chunk {i}: {e}", flush=True)
                ok = False
                for other in futs:
                    other.cancel()
                break
            now = time.time()
            if now - last_report > 15:
                mbps = done_bytes / max(now - t0, 1e-3) / 1024**2
                pct = 100.0 * done_bytes / remote_size
                print(
                    f"  {out.name}: {pct:.1f}% ({done_bytes/1024**3:.2f}/{remote_size/1024**3:.2f} GB) {mbps:.2f} MB/s",
                    flush=True,
                )
                last_report = now
    if not ok:
        return False
    # Concatenate chunks in order.
    tmp_out = str(out) + ".assembling"
    with open(tmp_out, "wb") as w:
        for (i, start, end, part) in tasks:
            with open(part, "rb") as r:
                while True:
                    buf = r.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    w.write(buf)
    if os.path.getsize(tmp_out) != remote_size:
        print(f"  FAIL {out.name}: assembled size mismatch", flush=True)
        return False
    os.replace(tmp_out, out)
    shutil.rmtree(parts_dir, ignore_errors=True)
    elapsed = time.time() - t0
    print(
        f"  OK {out.name}: {remote_size/1024**3:.2f} GB in {elapsed:.1f}s ({remote_size/max(elapsed,1e-3)/1024**2:.2f} MB/s)",
        flush=True,
    )
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=16)
    args = ap.parse_args()
    man = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    ok = True
    for item in man["files"]:
        if not download_one(item, args.workers, args.chunk_mb * 1024 * 1024):
            ok = False
            break
    print("DOWNLOAD:", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
