#!/usr/bin/env python3
"""Pre-flight gate checker before launching HL pilot or formal HL sessions (G0+G3 security checks)."""
from __future__ import annotations

import os
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    checks = []

    # 1. Key custody: no .hex key files under key_handover (or key_handover removed)
    key_dir = ROOT / "key_handover"
    keys_left = list(key_dir.rglob("*")) if key_dir.exists() else []
    keys_left = [str(p) for p in keys_left if p.is_file()]
    checks.append(("No decryption key files on machine (key_handover empty or removed)", len(keys_left) == 0, str(keys_left)))

    # 2. Plaintext full-dataset files sealed away
    must_be_absent = [
        "data/raw/qm9.db",
        "data/raw/gdb9.sdf",
        "data/raw/gdb9.sdf.csv",
        "data/raw/trained_schnet_models.zip",
        "data_manifest/row_to_original_index.npy",
        ".cache/downloads/pyg_qm9_v3.zip",
        ".cache/downloads/deepchem_qm9.zip",
    ]
    present_raw = [rel for rel in must_be_absent if (ROOT / rel).exists()]
    checks.append(("All full-dataset QM9 plaintext files sealed into encrypted archive", len(present_raw) == 0, str(present_raw)))

    # 3. Encrypted archive integrity
    sm = json.loads((ROOT / "data_manifest" / "split_manifest.json").read_text())
    eval_enc = ROOT / "frozen_data" / "eval_bundle.enc"
    eval_sha_ok = eval_enc.exists() and sha256_file(eval_enc) == sm["encrypted_eval_bundle_sha256"]
    checks.append(("eval_bundle.enc SHA-256 matches manifest", eval_sha_ok, sm["encrypted_eval_bundle_sha256"]))

    raw_seal_manifest_p = ROOT / "data_manifest" / "raw_assets_seal_manifest.json"
    raw_enc_ok = False
    if raw_seal_manifest_p.exists():
        rsm = json.loads(raw_seal_manifest_p.read_text())
        raw_enc = ROOT / rsm["archive"]
        raw_enc_ok = raw_enc.exists() and sha256_file(raw_enc) == rsm["archive_sha256"]
    checks.append(("raw_assets_sealed.tar.enc SHA-256 matches seal manifest", raw_enc_ok, str(raw_seal_manifest_p)))

    # 4. Train pack hash matches frozen manifest
    tp_path = ROOT / "search" / "shared_data" / "train_molecules.npz"
    tp_ok = tp_path.exists() and sha256_file(tp_path) == sm["train_pack_sha256"]
    checks.append(("HL train_molecules.npz SHA-256 matches frozen manifest", tp_ok, sm["train_pack_sha256"]))

    # 5. nonnn environment has no torch / neural frameworks
    nonnn_py = str(ROOT / ".venvs" / "nonnn" / "bin" / "python")
    code = "import importlib.util;print('torch' if importlib.util.find_spec('torch') else 'no_torch')"
    out = subprocess.run([nonnn_py, "-c", code], capture_output=True, text=True).stdout.strip()
    checks.append(("nonnn interpreter has NO torch installed", out == "no_torch", out))

    # 6. Protocol configs committed and clean working tree for tracked protocol files
    proto_files = [
        str((ROOT / "configs/benchmark_task.yaml").resolve()),
        str((ROOT / "configs/hl_protocol.yaml").resolve()),
        str((ROOT / "docs/deviations_from_official.md").resolve()),
    ]
    env = dict(os.environ)
    env["HOME"] = str(ROOT / ".tools" / "git-home")
    env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    env["PATH"] = str(ROOT / ".tools/gitenv/bin") + ":" + env.get("PATH", "")
    res = subprocess.run(
        [str(ROOT / ".tools/gitenv/bin/git"), "diff", "--quiet", "HEAD", "--", *proto_files],
        cwd=str(ROOT), env=env, capture_output=True,
    )
    checks.append(("Frozen protocol files match git HEAD (committed)", res.returncode == 0, f"git diff rc={res.returncode}"))

    all_ok = True
    print("=== HL Pre-flight Gate Checks ===")
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            all_ok = False
        print(f"[{status}] {name} :: {detail}")
    report = {
        "all_passed": all_ok,
        "checks": [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks],
    }
    out_p = ROOT / "data_manifest" / "hl_preflight_check.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("Report written to", out_p)
    raise SystemExit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
