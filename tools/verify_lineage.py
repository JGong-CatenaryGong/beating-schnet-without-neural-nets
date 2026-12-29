#!/usr/bin/env python3
"""Offline audit: verify archived code bundle SHA-256s against frozen lineage/submissions.jsonl."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads((ROOT / "snapshot_manifest.json").read_text())
    rows = [json.loads(l) for l in (ROOT / "lineage" / "submissions.jsonl").read_text().splitlines() if l.strip()]
    formal = [r for r in rows if r.get("mode") == "formal"]
    ok_n, missing, bad = 0, [], []
    for r in formal:
        sid = r["submission_id"]
        sdir = ROOT / "lineage" / "snapshots" / sid
        if not sdir.is_dir():
            missing.append(sid)
            continue
        files = sorted(p for p in sdir.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        hashes = {str(p.relative_to(sdir)): sha256_file(p) for p in files}
        h = hashlib.sha256()
        for k in sorted(hashes):
            h.update(k.encode() + b"\0" + hashes[k].encode() + b"\n")
        if h.hexdigest() != r["code_sha256"]:
            bad.append(sid)
        else:
            ok_n += 1
    print(f"Formal submissions in frozen lineage: {len(formal)}")
    print(f"Archived snapshots verified byte-for-byte vs code_sha256: {ok_n}")
    print(f"Missing snapshot dirs: {len(missing)} {missing if missing else ''}")
    print(f"Hash mismatches: {len(bad)} {bad if bad else ''}")
    # Verify winner model code in models/ equals lineage record
    mf_codes = {m["refitted_from_formal_submission_id"]: m["code_bundle_sha256"] for m in manifest["models"] if "refitted_from_formal_submission_id" in m}
    sub_map = {r["submission_id"]: r["code_sha256"] for r in formal}
    for sid, csha in mf_codes.items():
        if sid in sub_map:
            assert sub_map[sid] == csha, f"Frozen model {sid} code hash differs from lineage!"
    print("All HL frozen winner code_bundle_sha256 values match their lineage records (pre-fitted baseline B0 excluded from formal lineage check).")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
