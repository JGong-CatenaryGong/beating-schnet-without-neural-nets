#!/usr/bin/env python3
"""Export Route B fixed partitions and seal external evaluation data.

Outputs:
  1. search/shared_data/train_molecules.npz  (HL-readable, train_idx ONLY)
     - mol_id: 0..N_train-1 (pack-internal sequential IDs; original QM9 gdb indices are
       deliberately NOT exposed so test membership cannot be inferred by set complement)
     - z_flat, pos_flat, offsets, y_u0_ev (eV, via official schnetpack loader)
     - cv_fold: frozen 5-fold CV assignments generated from train pack only
     - atomref_train: per-element reference energies fitted ONLY on train labels
  2. frozen_data/eval_bundle.enc  (AES-256-GCM encrypted)
     - Contains val_idx and test_idx (characterized subset) geometries, labels, original
       QM9 indices, and SHA-256 bindings to split & manifests.
     - Decryption key written once to key_handover/EVAL_KEY.hex (must be moved off-machine
       and deleted locally before Stage 3 / formal HL search).
  3. data_manifest/split_manifest.json and data_manifest/split.sha256
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "schnetpack" / "src"))

from schnetpack.data import AtomsDataFormat, load_dataset  # noqa: E402
import schnetpack.properties as structure  # noqa: E402

CV_SEED = 20261228
N_CV_FOLDS = 5


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pack(db_ds, rows: np.ndarray):
    """Read selected db rows via official loader and pack into flat arrays."""
    z_chunks, pos_chunks, y_list = [], [], []
    offsets = [0]
    z_key = structure.Z if hasattr(structure, "Z") else "_atomic_numbers"
    r_key = structure.R if hasattr(structure, "R") else "_positions"
    for r in rows.tolist():
        d = db_ds[int(r)]
        z = d[z_key].numpy().astype(np.int16).reshape(-1)
        pos = d[r_key].numpy().astype(np.float64)
        y = float(d["energy_U0"].reshape(-1)[0])
        assert z.ndim == 1 and pos.shape == (len(z), 3)
        z_chunks.append(z)
        pos_chunks.append(pos)
        y_list.append(y)
        offsets.append(offsets[-1] + len(z))
    return (
        np.concatenate(z_chunks).astype(np.int16),
        np.concatenate(pos_chunks).astype(np.float64),
        np.array(offsets, dtype=np.int64),
        np.array(y_list, dtype=np.float64),
    )


def fit_atomrefs(z_flat, offsets, y) -> dict[int, float]:
    n_mol = len(y)
    counts = np.zeros((n_mol, 100), dtype=np.float64)
    for i in range(n_mol):
        zs = z_flat[offsets[i]:offsets[i + 1]]
        for z in np.unique(zs):
            counts[i, z] = np.sum(zs == z)
    elems = sorted(np.unique(z_flat).tolist())
    idx = [int(e) for e in elems]
    coef, *_ = np.linalg.lstsq(counts[:, idx], y, rcond=None)
    return {int(e): float(c) for e, c in zip(elems, coef)}


def main():
    public_zip = ROOT / "data" / "raw" / "trained_schnet_models.zip"
    if not public_zip.exists():
        raise FileNotFoundError(f"Missing public model zip: {public_zip}")

    import zipfile
    with zipfile.ZipFile(public_zip) as z:
        split_bytes = z.read("trained_schnet_models/qm9_energy_U0/split.npz")
        best_bytes = z.read("trained_schnet_models/qm9_energy_U0/best_model")
        args_json = z.read("trained_schnet_models/qm9_energy_U0/args.json")

    with zipfile.ZipFile(io.BytesIO(split_bytes)) as nz:
        tr_raw = np.load(io.BytesIO(nz.read("train_idx.npy")))
        va_raw = np.load(io.BytesIO(nz.read("val_idx.npy")))
        te_raw = np.load(io.BytesIO(nz.read("test_idx.npy")))

    assert len(tr_raw) == 100_000 and len(va_raw) == 10_000 and len(te_raw) == 23_885
    assert not (set(tr_raw.tolist()) & set(va_raw.tolist()))
    assert not (set(tr_raw.tolist()) & set(te_raw.tolist()))
    assert not (set(va_raw.tolist()) & set(te_raw.tolist()))
    assert set(tr_raw.tolist()) | set(va_raw.tolist()) | set(te_raw.tolist()) == set(range(133_885))

    row_to_orig = np.load(ROOT / "data_manifest" / "row_to_original_index.npy")
    raw_to_row = np.full(133_885, -1, dtype=np.int64)
    raw_to_row[row_to_orig] = np.arange(len(row_to_orig), dtype=np.int64)

    def filter_char(raw_arr):
        rows = raw_to_row[raw_arr]
        kept = rows >= 0
        return rows[kept].astype(np.int64), raw_arr[kept].astype(np.int64)

    train_rows, train_orig = filter_char(tr_raw)
    val_rows, val_orig = filter_char(va_raw)
    test_rows, test_orig = filter_char(te_raw)

    # Verify exact partition of all 130,831 characterized molecules
    assert len(train_rows) + len(val_rows) + len(test_rows) == len(row_to_orig) == 130_831
    assert not (set(train_rows.tolist()) & set(val_rows.tolist()))
    assert not (set(train_rows.tolist()) & set(test_rows.tolist()))
    assert not (set(val_rows.tolist()) & set(test_rows.tolist()))
    assert (set(train_rows.tolist()) | set(val_rows.tolist()) | set(test_rows.tolist())) == set(range(len(row_to_orig)))

    print(f"Filtered Route B partitions: train={len(train_rows)}, val={len(val_rows)}, test={len(test_rows)}")

    # Load U0 in eV via official schnetpack loader
    db_ds = load_dataset(
        str(ROOT / "data" / "raw" / "qm9.db"),
        AtomsDataFormat.ASE,
        load_properties=["energy_U0"],
        property_units={"energy_U0": "eV"},
        distance_unit="Ang",
    )

    z_tr, p_tr, off_tr, y_tr = extract_pack(db_ds, train_rows)
    z_va, p_va, off_va, y_va = extract_pack(db_ds, val_rows)
    z_te, p_te, off_te, y_te = extract_pack(db_ds, test_rows)

    # Train-only atom reference fit
    atomref = fit_atomrefs(z_tr, off_tr, y_tr)
    (ROOT / "data_manifest" / "atom_reference_train_only.json").write_text(
        json.dumps(atomref, indent=2), encoding="utf-8"
    )

    # Frozen 5-fold CV assignment on train pack only
    rng = np.random.default_rng(CV_SEED)
    n_tr = len(y_tr)
    perm = rng.permutation(n_tr)
    folds = np.empty(n_tr, dtype=np.int64)
    folds[perm] = np.arange(n_tr) % N_CV_FOLDS

    shared_dir = ROOT / "search" / "shared_data"
    shared_dir.mkdir(parents=True, exist_ok=True)
    train_pack_path = shared_dir / "train_molecules.npz"
    # mol_id intentionally sequential 0..N-1 (no original QM9 gdb index exposed)
    np.savez(
        train_pack_path,
        mol_id=np.arange(n_tr, dtype=np.int64),
        z_flat=z_tr,
        pos_flat=p_tr,
        offsets=off_tr,
        y_u0_ev=y_tr,
        cv_fold=folds,
        atomref=np.array([atomref[k] for k in sorted(atomref)], dtype=np.float64),
        atomref_elements=np.array(sorted(atomref), dtype=np.int16),
    )
    train_pack_sha = sha256_file(train_pack_path)

    # Build encrypted evaluation bundle in memory
    bundle_arrays = {
        "val_z_flat": z_va,
        "val_pos_flat": p_va,
        "val_offsets": off_va,
        "val_y_u0_ev": y_va,
        "test_z_flat": z_te,
        "test_pos_flat": p_te,
        "test_offsets": off_te,
        "test_y_u0_ev": y_te,
        "meta_json": np.array(json.dumps({
            "protocol": "route-b-v1",
            "train_pack_sha256": train_pack_sha,
            "train_counts": len(y_tr),
            "val_counts": len(y_va),
            "test_counts": len(y_te),
        }).encode("utf-8")),
    }
    buf = io.BytesIO()
    np.savez(buf, **bundle_arrays)
    plaintext = buf.getvalue()

    key = AESGCM.generate_key(bit_length=256)
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, b"route-b-eval-bundle-v1")
    enc_path = ROOT / "frozen_data" / "eval_bundle.enc"
    enc_path.parent.mkdir(parents=True, exist_ok=True)
    enc_path.write_bytes(nonce + ciphertext)
    enc_sha = sha256_file(enc_path)

    key_dir = ROOT / "key_handover"
    key_dir.mkdir(parents=True, exist_ok=True)
    key_path = key_dir / "EVAL_KEY.hex"
    key_path.write_text(key.hex() + "\n", encoding="utf-8")
    os.chmod(key_path, 0o600)

    split_sha = sha256_bytes(split_bytes)
    (ROOT / "data_manifest" / "split.sha256").write_text(split_sha + "\n", encoding="utf-8")

    manifest = {
        "protocol_version": "route-b-v1",
        "public_split_npz_sha256": split_sha,
        "public_best_model_sha256": sha256_bytes(best_bytes),
        "public_args_json": json.loads(args_json.decode("utf-8")),
        "counts": {"train": int(len(y_tr)), "val": int(len(y_va)), "test": int(len(y_te)), "total": int(len(row_to_orig))},
        "cv": {"n_folds": N_CV_FOLDS, "seed": CV_SEED},
        "train_pack_path": str(train_pack_path.relative_to(ROOT)),
        "train_pack_sha256": train_pack_sha,
        "train_pack_sha256_file": "data_manifest/train_pack.sha256",
        "encrypted_eval_bundle": str(enc_path.relative_to(ROOT)),
        "encrypted_eval_bundle_sha256": enc_sha,
        "encryption": "AES-256-GCM, 12-byte nonce prepended, aad='route-b-eval-bundle-v1'",
        "key_custody_note": "Key temporarily in key_handover/EVAL_KEY.hex. Move off-machine and delete local copy BEFORE Stage 3 / formal HL search.",
    }
    (ROOT / "data_manifest" / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "data_manifest" / "train_pack.sha256").write_text(train_pack_sha + "\n", encoding="utf-8")

    # Atomic reference fit sanity check: residual MAE on train
    counts = np.zeros((n_tr, 100), dtype=np.float64)
    for i in range(n_tr):
        zs = z_tr[off_tr[i]:off_tr[i + 1]]
        for z in np.unique(zs):
            counts[i, z] = np.sum(zs == z)
    baseline_pred = counts @ np.array([atomref.get(z, 0.0) for z in range(100)])
    baseline_mae = float(np.mean(np.abs(y_tr - baseline_pred)))
    print(f"Train-only atomref linear baseline MAE on train: {baseline_mae:.4f} eV (expected order ~1-2 eV before learning)")
    print("HL train-only pack SHA-256:", train_pack_sha)
    print("Encrypted eval bundle SHA-256:", enc_sha)
    print("KEY FILE:", key_path)


if __name__ == "__main__":
    main()
