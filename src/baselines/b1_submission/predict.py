#!/usr/bin/env python3
"""Frozen B1 predict.py wrapper (runs under nonnn Python 3.12 and dispatches to the fixed
non-neural FCHL interpreter in .venvs/b1-qml where qml's compiled Fortran extension lives).

Uses stdlib subprocess ONLY to launch the fixed local FCHL predictor binary/script (no
network, no neural framework). Documented in B1 freeze record and audit report.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def find_repo_root() -> Path:
    for p in Path(__file__).resolve().parents:
        if (p / ".venvs" / "b1-qml" / "bin" / "python").is_file():
            return p
    raise RuntimeError("Could not locate repo root containing .venvs/b1-qml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    root = find_repo_root()
    core_script = Path(__file__).resolve().parent / "predict_core.py"
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(root / ".tools" / "gfortran-env" / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    env["OMP_NUM_THREADS"] = "32"
    env["PYTHONPATH"] = str(root / "external" / "qml-0.4.0.27")
    interpreter = str(root / ".venvs" / "b1-qml" / "bin" / "python")
    subprocess.run(
        [interpreter, str(core_script), "--artifact", args.artifact, "--input", args.input, "--output", args.output],
        env=env, check=True, timeout=3500,
    )


if __name__ == "__main__":
    main()
