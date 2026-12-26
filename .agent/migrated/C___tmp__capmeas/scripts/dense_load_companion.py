#!/usr/bin/env python3
"""Self-owned concurrent memory load for dense-MVS environment benchmarks.

Allocates touched system RAM and CUDA device memory, prints READY, and sleeps
until its own process is stopped. It never kills, suspends or throttles other
processes. Stop only the PID this script prints (or the PID written to the
ready file), for example from PowerShell: Stop-Process -Id <pid>.

    python scripts/dense_load_companion.py --ram-mib 256 --vram-mib 1024 \
        --ready-file C:/tmp/capenv/ready_load.txt

CUDA memory uses the driver API through ctypes (nvcuda.dll on Windows,
libcuda.so.1 elsewhere) so no ML framework import is needed.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ram-mib", type=int, default=256)
    ap.add_argument("--vram-mib", type=int, default=1024)
    ap.add_argument("--ready-file", default="")
    a = ap.parse_args()

    ram_bytes = max(0, a.ram_mib) * 1024 * 1024
    ram = ctypes.create_string_buffer(ram_bytes) if ram_bytes else None
    if ram is not None:
        ctypes.memset(ram, 0x5A, ram_bytes)

    lib = None
    ctx = None
    ptr = None
    if a.vram_mib > 0:
        lib = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
        lib.cuInit.argtypes = [ctypes.c_uint]
        lib.cuInit.restype = ctypes.c_int
        lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        lib.cuDeviceGet.restype = ctypes.c_int
        lib.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        lib.cuCtxCreate_v2.restype = ctypes.c_int
        lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        lib.cuMemAlloc_v2.restype = ctypes.c_int
        lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        lib.cuMemsetD8_v2.restype = ctypes.c_int

        if lib.cuInit(0) != 0:
            raise SystemExit("CUDA driver init failed")
        dev = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(dev), 0) != 0:
            raise SystemExit("CUDA device lookup failed")
        ctx = ctypes.c_void_p()
        if lib.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) != 0:
            raise SystemExit("CUDA context creation failed")
        ptr = ctypes.c_uint64()
        nbytes = a.vram_mib * 1024 * 1024
        if lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes) != 0:
            raise SystemExit("CUDA memory allocation failed")
        if lib.cuMemsetD8_v2(ptr, 0x5A, nbytes) != 0:
            raise SystemExit("CUDA memory touch failed")

    message = f"pid={os.getpid()} ram_mib={a.ram_mib} vram_mib={a.vram_mib}"
    if a.ready_file:
        Path(a.ready_file).parent.mkdir(parents=True, exist_ok=True)
        Path(a.ready_file).write_text(message + "\n", encoding="utf-8")
    print(f"READY {message}", flush=True)
    try:
        while True:
            time.sleep(60)
    finally:
        if ptr is not None and lib is not None:
            lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
            lib.cuMemFree_v2(ptr)
        if ctx is not None and lib is not None:
            lib.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
            lib.cuCtxDestroy_v2(ctx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
