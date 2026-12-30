#!/usr/bin/env python3
"""Probe the user's host environment for MoonBit engine development.

Usage:
    python3 scripts/host_probe.py [--json] [--disk-path PATH]

Prints OS, CPU, RAM, NVIDIA GPU (via nvidia-smi), VRAM total/free, disk usage,
and MoonBit tool versions. No build is run and no file is modified. The output
is intended to be recorded in the session scratch/evidence before deciding on
a GPU/CPU execution path or making hardware-ceiling claims.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, timeout=8):
    try:
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except Exception as e:  # noqa: BLE001
        return -1, "", str(e)


def query_gpu():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    fields = "name,memory.total,memory.free,driver_version"
    rc, out, err = run(
        [
            exe,
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        return [{"error": err or "nvidia-smi returned no output"}]
    gpus = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 4:
            continue
        mem_total_mib = int(float(parts[1]))
        mem_free_mib = int(float(parts[2]))
        gpus.append(
            {
                "name": parts[0],
                "vram_total_mib": mem_total_mib,
                "vram_free_mib": mem_free_mib,
                "vram_total_gib": round(mem_total_mib / 1024.0, 2),
                "vram_free_gib": round(mem_free_mib / 1024.0, 2),
                "driver_version": parts[3],
            }
        )
    return gpus


def query_memory():
    # Windows GlobalMemoryStatusEx
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return {
                    "ram_total_gib": round(stat.ullTotalPhys / (1024**3), 2),
                    "ram_available_gib": round(stat.ullAvailPhys / (1024**3), 2),
                }
        except Exception:  # noqa: BLE001
            pass
    # Linux /proc/meminfo
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                k, _, rest = line.partition(":")
                val = rest.strip().split()
                if val and val[0].isdigit():
                    info[k] = int(val[0]) * 1024
        if "MemTotal" in info:
            return {
                "ram_total_gib": round(info["MemTotal"] / (1024**3), 2),
                "ram_available_gib": round(
                    info.get("MemAvailable", info.get("MemFree", 0)) / (1024**3), 2
                ),
            }
    except Exception:  # noqa: BLE001
        pass
    # macOS sysctl fallback
    rc, out, _ = run(["sysctl", "-n", "hw.memsize"])
    if rc == 0 and out.isdigit():
        return {
            "ram_total_gib": round(int(out) / (1024**3), 2),
            "ram_available_gib": None,
        }
    return {"ram_total_gib": None, "ram_available_gib": None}


def query_moon():
    out = {}
    exe = shutil.which("moon")
    out["moon_found"] = bool(exe)
    if exe:
        rc, so, se = run([exe, "--version"])
        out["moon_version"] = (so or se).splitlines()[0] if (so or se) else ""
    exe2 = shutil.which("moonc")
    if exe2:
        rc2, so2, se2 = run([exe2, "-v"])
        out["moonc_version"] = (so2 or se2).splitlines()[0] if (so2 or se2) else ""
    return out


def disk_info(path):
    try:
        p = Path(path).resolve()
        while not p.exists() and p != p.parent:
            p = p.parent
        usage = shutil.disk_usage(str(p))
        return {
            "path": str(p),
            "total_gib": round(usage.total / (1024**3), 2),
            "free_gib": round(usage.free / (1024**3), 2),
            "used_gib": round(usage.used / (1024**3), 2),
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def collect(disk_path):
    return {
        "os": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_model": platform.processor() or "",
        "memory": query_memory(),
        "gpus": query_gpu(),
        "disk": disk_info(disk_path),
        "moon": query_moon(),
    }


def print_markdown(info):
    print("# Host profile")
    print(f"- OS: {info['os']} ({info['machine']})")
    print(f"- Python: {info['python']}")
    print(f"- CPU: {info['cpu_count']} logical cores {info['cpu_model']}")
    mem = info["memory"]
    print(
        f"- RAM: total={mem.get('ram_total_gib')} GiB "
        f"available={mem.get('ram_available_gib')} GiB"
    )
    gpus = info.get("gpus") or []
    if not gpus:
        print("- GPU: none detected (CPU sim path; GPU performance claims not applicable)")
    for g in gpus:
        if "error" in g:
            print(f"- GPU probe error: {g['error']}")
        else:
            print(
                f"- GPU: {g['name']} VRAM {g['vram_total_gib']} GiB "
                f"(free {g['vram_free_gib']} GiB), driver {g['driver_version']}"
            )
    d = info.get("disk", {})
    if "error" in d:
        print(f"- Disk probe error: {d['error']}")
    else:
        print(
            f"- Disk ({d['path']}): total={d['total_gib']} GiB "
            f"free={d['free_gib']} GiB"
        )
    moon = info.get("moon", {})
    print(
        f"- MoonBit: found={moon.get('moon_found')} "
        f"moon={moon.get('moon_version', '')!r} "
        f"moonc={moon.get('moonc_version', '')!r}"
    )
    print()
    print("Record this profile before making hardware-ceiling or optimization decisions.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--disk-path", default=os.getcwd())
    args = ap.parse_args()
    info = collect(args.disk_path)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
    else:
        print_markdown(info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
