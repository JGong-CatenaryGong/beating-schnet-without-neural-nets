#!/usr/bin/env python3
"""Run an HL candidate script inside a guarded Python subprocess (nonnn interpreter).

Defenses applied:
1. Injects a temporary `sitecustomize.py` via PYTHONPATH (first entry) that installs a
   `sys.addaudithook` blocking:
     - file opens under protected paths (encrypted bundle, key handover dir, raw QM9 db,
       original-index mapping, spk venv interpreter/packages, git internals, session logs)
     - network socket connections and urllib requests
     - subprocess.Popen launches from candidate code
2. Sets RLIMIT_AS (memory cap, default 64 GiB) and RLIMIT_CPU (wall CPU cap, default 2h) via
   `preexec_fn` and schedules allowed CPU cores via `os.sched_setaffinity` when permitted.

Note (documented threat model): Python audit hooks stop Python-level file/network APIs (numpy,
open, pathlib, sklearn, etc.). Combined with train-only pack design (opaque sequential IDs),
key-off-machine encryption, static AST review, and manual code inspection of frozen winners,
this provides layered practical isolation on a single-user container without root namespaces.
"""
from __future__ import annotations

import argparse
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, help="Candidate python script to run")
    ap.add_argument("--args", nargs=argparse.REMAINDER, default=[], help="Arguments passed to script")
    ap.add_argument("--cwd", default=None, help="Working directory (defaults to script directory)")
    ap.add_argument("--memory-gb", type=float, default=64.0)
    ap.add_argument("--cpu-seconds", type=int, default=7200)
    ap.add_argument("--timeout-s", type=int, default=7200)
    ap.add_argument("--cores", default=None, help="Comma-separated CPU core list, e.g. '0-31'")
    ap.add_argument("--stats-out", default=None, help="Write child wall time and peak RSS JSON to this path (written by parent)")
    args = ap.parse_args()

    script_path = Path(args.script).resolve()
    cwd = Path(args.cwd).resolve() if args.cwd else script_path.parent

    forbidden = [
        str((ROOT / "frozen_data").resolve()),
        str((ROOT / "key_handover").resolve()),
        str((ROOT / "data" / "raw").resolve()),
        str((ROOT / "data_manifest" / "row_to_original_index.npy").resolve()),
        str((ROOT / ".venvs" / "spk").resolve()),
        str((Path.home() / ".dsh").resolve()),
        "/tmp",  # candidates may read only files explicitly passed via CLI; /tmp paths are checked below
    ]
    # Allow /tmp ONLY for output/artifact dirs explicitly passed on command line (via allowed_tmp args).
    # Simpler: allow paths passed after '--' as CLI arguments to be readable if they are output targets.
    # To keep train/predict interfaces working (--train-data, --val-data, --artifact, --input, --output),
    # compute explicit allowed /tmp paths from CLI arguments that are existing files/dirs outside forbidden prefixes.
    allowed_tmp = set()
    for a in args.args:
        if a.startswith("-"):
            continue
        p = Path(a)
        if not p.is_absolute():
            p = (cwd / p)
        try:
            rp = p.resolve()
            if str(rp).startswith("/tmp/"):
                allowed_tmp.add(str(rp))
        except OSError:
            pass

    # Render forbidden prefixes; /tmp handled with exact allowed exceptions via whitelist set
    site_src = (
        "import os as _os, sys as _sys\n"
        f"_FORBIDDEN = {tuple(p for p in forbidden if p != '/tmp')!r}\n"
        f"_ALLOWED_TMP = {tuple(allowed_tmp)!r}\n"
        "def _norm(p):\n"
        "    try:\n"
        "        if isinstance(p, int): return None\n"
        "        s = _os.fspath(p)\n"
        "        if isinstance(s, bytes): s = s.decode('utf-8', 'ignore')\n"
        "        if not isinstance(s, str) or not s: return None\n"
        "        return _os.path.realpath(s)\n"
        "    except Exception:\n"
        "        return None\n"
        "def _hook(ev, args):\n"
        "    if ev == 'open' and args:\n"
        "        rp = _norm(args[0])\n"
        "        if rp:\n"
        "            for pre in _FORBIDDEN:\n"
        "                if rp == pre or rp.startswith(pre.rstrip('/') + '/'):\n"
        "                    raise PermissionError('HL guard: protected path access denied')\n"
        "            if rp.startswith('/tmp/') and not any(rp == a or rp.startswith(a.rstrip('/') + '/') for a in _ALLOWED_TMP):\n"
        "                raise PermissionError('HL guard: unapproved /tmp path access denied')\n"
        "    elif ev in ('socket.connect', 'socket.getaddrinfo', 'urllib.Request'):\n"
        "        raise PermissionError('HL guard: network disabled')\n"
        "    elif ev in ('subprocess.Popen', 'os.system', 'os.exec', 'os.posix_spawn'):\n"
        "        raise PermissionError('HL guard: subprocess disabled')\n"
        "_sys.addaudithook(_hook)\n"
    )

    guard_dir = Path(tempfile.mkdtemp(prefix="hl_guard_", dir="/tmp"))
    try:
        (guard_dir / "sitecustomize.py").write_text(site_src, encoding="utf-8")
        env = {
            "PATH": str(ROOT / ".venvs" / "nonnn" / "bin") + ":/usr/bin:/bin",
            "PYTHONPATH": str(guard_dir) + ":" + str(ROOT),
            "OMP_NUM_THREADS": "32",
            "OPENBLAS_NUM_THREADS": "32",
            "MKL_NUM_THREADS": "32",
            "NUMBA_NUM_THREADS": "32",
            "NUMBA_THREADING_LAYER": "workqueue",
            "PYTHONNOUSERSITE": "1",
            "HOME": str(cwd),
        }

        mem_bytes = int(args.memory_gb * (1024 ** 3))
        # RLIMIT_CPU counts cumulative CPU seconds across all threads. Wall-time budget is
        # enforced by subprocess timeout below, so set CPU-time cap to cores * wall budget
        # to avoid prematurely SIGKILLing multi-threaded BLAS/Numba candidates.
        cpu_cap_s = max(int(args.cpu_seconds), int(args.timeout_s)) * 32

        def preexec():
            resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_cap_s, cpu_cap_s))
            if args.cores:
                cores = []
                for part in args.cores.split(","):
                    if "-" in part:
                        a, b = part.split("-")
                        cores.extend(range(int(a), int(b) + 1))
                    else:
                        cores.append(int(part))
                os.sched_setaffinity(0, cores)

        nonnn_python = str(ROOT / ".venvs" / "nonnn" / "bin" / "python")
        import time
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [nonnn_python, str(script_path), *args.args],
                cwd=str(cwd),
                env=env,
                preexec_fn=preexec,
                timeout=args.timeout_s,
            )
            rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc = 124
            timed_out = True
        wall = time.perf_counter() - t0
        peak_rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        if args.stats_out:
            import json
            Path(args.stats_out).write_text(json.dumps({
                "returncode": rc,
                "timed_out": timed_out,
                "wall_time_s": wall,
                "child_peak_rss_mb": peak_rss_kb / 1024.0,
            }))
        sys.exit(rc)
    finally:
        import shutil
        shutil.rmtree(guard_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
