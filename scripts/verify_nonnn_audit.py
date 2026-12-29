#!/usr/bin/env python3
"""Static non-neural source and artifact audit (assists, never replaces, manual review).

Checks a candidate directory's *.py files for:
  - banned deep-learning imports: torch, torchvision, pytorch_lightning, tensorflow, keras,
    sklearn.neural_network, schnetpack
  - network modules: socket, urllib, http, requests, aiohttp, ftplib
  - subprocess / dynamic execution: subprocess, os.system (reported for review)
  - model artifacts: absence of *.pt, *.pth, *.ckpt, *.pkl, *.pickle; *.npz arrays are loaded
    and verified numeric (object arrays are disallowed -> no pickled Python objects).

Usage:
  python scripts/verify_nonnn_audit.py --dir <submission_dir> [--json-out <path>]
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np

BANNED_IMPORT_ROOTS = {
    "torch", "torchvision", "pytorch_lightning", "tensorflow", "keras", "schnetpack",
    "socket", "urllib", "requests", "aiohttp", "ftplib", "http",
}
WARN_MODULES = {"subprocess"}
BANNED_SKLEARN_SUBMODULES = {"sklearn.neural_network", "sklearn.mlp"}


def audit_dir(d: Path) -> dict:
    py_files = sorted(d.rglob("*.py"))
    # exclude audit/self-test scripts if needed? No: frozen submissions should only contain model scripts.
    findings = []
    for f in py_files:
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in BANNED_IMPORT_ROOTS or alias.name in BANNED_SKLEARN_SUBMODULES:
                        findings.append({"file": str(f.relative_to(d)), "line": node.lineno, "issue": f"banned import {alias.name}"})
                    if root in WARN_MODULES:
                        findings.append({"file": str(f.relative_to(d)), "line": node.lineno, "severity": "warning", "issue": f"review import {alias.name}"})
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORT_ROOTS or node.module in BANNED_SKLEARN_SUBMODULES:
                    findings.append({"file": str(f.relative_to(d)), "line": node.lineno, "issue": f"banned import from {node.module}"})
                if root in WARN_MODULES:
                    findings.append({"file": str(f.relative_to(d)), "line": node.lineno, "severity": "warning", "issue": f"review import from {node.module}"})
            elif isinstance(node, ast.Attribute):
                if node.attr in ("system", "popen") and isinstance(node.value, ast.Name) and node.value.id == "os":
                    findings.append({"file": str(f.relative_to(d)), "line": node.lineno, "severity": "warning", "issue": f"os.{node.attr} call"})

    artifact_files = []
    total_artifact_bytes = 0
    for p in sorted(d.rglob("*")):
        if not p.is_file():
            continue
        total_artifact_bytes += p.stat().st_size
        ext = p.suffix.lower()
        if ext in (".pt", ".pth", ".ckpt", ".pkl", ".pickle"):
            findings.append({"file": str(p.relative_to(d)), "issue": f"forbidden checkpoint/pickle artifact {ext}"})
        elif ext == ".npz":
            with np.load(p, allow_pickle=False) as z:
                for k in z.files:
                    arr = z[k]
                    if arr.dtype.hasobject:
                        findings.append({"file": str(p.relative_to(d)), "issue": f"object-dtype array in {k}"})
        artifact_files.append(str(p.relative_to(d)))

    hard_errors = [x for x in findings if x.get("severity") != "warning"]
    return {
        "directory": str(d),
        "py_files_scanned": len(py_files),
        "artifact_total_bytes": total_artifact_bytes,
        "hard_errors": hard_errors,
        "warnings": [x for x in findings if x.get("severity") == "warning"],
        "auto_audit_passed": len(hard_errors) == 0,
        "manual_review_still_required": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    rep = audit_dir(Path(args.dir).resolve())
    out = json.dumps(rep, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(out, encoding="utf-8")
    print(out)
    raise SystemExit(0 if rep["auto_audit_passed"] else 1)


if __name__ == "__main__":
    main()
