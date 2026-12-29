#!/usr/bin/env python3
"""Prepare local QM9 ASE database and manifest from verified mirror files.

Why this script exists (documented in docs/deviations_from_official.md):
  figshare download endpoints return AWS WAF challenges (HTTP 202 x-amzn-waf-action:
  challenge, or HTTP 403) for this host's egress IP, so schnetpack.datasets.QM9's
  default figshare download URL cannot be fetched directly here.

Sources used instead (exact same QM9 B3LYP/6-31G(2df,p) dataset):
  - DeepChem MoleculeNet QM9 archive (`qm9.zip`, md5/sha256 recorded):
      `gdb9.sdf` (molecule geometries in Angstrom, 4 decimal places, title `gdb_i`)
      `gdb9.sdf.csv` (property table; column `u0` in Hartree, full float64 decimal strings)
  - PyG preprocessed `qm9_v3.pt` (used ONLY as an independent cross-check of original
    raw indices `idx` in 0..133884 and to cross-verify z, pos, U0 on all 130,831 rows).

Database built with schnetpack.data.create_dataset (ASE format, U0 stored in Ha, distances
in Ang), identical layout to what `schnetpack.datasets.QM9` builds natively. Labels read
back via schnetpack's official `load_dataset(..., property_units={'energy_U0':'eV'})`.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from ase.data import atomic_numbers

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "schnetpack" / "src"))

from schnetpack.data import AtomsDataFormat, create_dataset, load_dataset  # noqa: E402
from schnetpack.units import convert_units  # noqa: E402
import schnetpack.properties as structure  # noqa: E402

U0_KEY = "energy_U0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sdf_stream(fileobj) -> tuple[str, list[str], list[list[float]]]:
    """Parse next molecule block from a binary SDF stream; returns (None,[],[]) at EOF."""
    title_b = fileobj.readline()
    if not title_b:
        return None, [], []
    title = title_b.decode("utf-8").strip()
    fileobj.readline()  # program line
    fileobj.readline()  # comment line
    counts = fileobj.readline().decode("utf-8")
    n_atoms = int(counts[0:3])
    symbols = []
    coords = []
    for _ in range(n_atoms):
        line = fileobj.readline().decode("utf-8")
        coords.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
        symbols.append(line[31:34].strip())
    # advance until M  END and $$$$
    while True:
        line = fileobj.readline()
        if not line:
            raise EOFError("Unexpected EOF in SDF property block")
        s = line.decode("utf-8", errors="ignore").strip()
        if s == "$$$$":
            break
    return title, symbols, coords


def main():
    downloads = ROOT / ".cache" / "downloads"
    dc_zip_path = downloads / "deepchem_qm9.zip"
    pyg_zip_path = downloads / "pyg_qm9_v3.zip"
    raw_dir = ROOT / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir = ROOT / "data_manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract SDF + CSV into data/raw for provenance & hashing
    with zipfile.ZipFile(dc_zip_path) as z:
        for name in ("gdb9.sdf", "gdb9.sdf.csv", "QM9_README"):
            target = raw_dir / name
            if not target.exists() or target.stat().st_size != z.getinfo(name).file_size:
                with z.open(name) as src, open(target, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
        with z.open("gdb9.sdf.csv") as f:
            rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8"))
            hdr = next(rdr)
            csv_rows = [r for r in rdr if r]

    u0_col = hdr.index("u0")
    print(f"CSV rows (all): {len(csv_rows)}, u0 column index: {u0_col}")

    # 2. Load PyG cross-check arrays and original raw indices
    with zipfile.ZipFile(pyg_zip_path) as zp:
        pyg_data = torch.load(zp.open("qm9_v3.pt"), map_location="cpu", weights_only=False)
    pyg_idx = np.array([int(d["idx"]) for d in pyg_data], dtype=np.int64)
    assert len(pyg_idx) == 130_831
    assert np.all(np.diff(pyg_idx) > 0), "PyG original indices should be strictly increasing"
    valid_raw_idx = pyg_idx  # 0-based indices in 0..133884

    unchar_0based = np.setdiff1d(np.arange(133_885, dtype=np.int64), valid_raw_idx)
    assert len(unchar_0based) == 3_054
    (manifest_dir / "uncharacterized_1based.txt").write_text(
        "".join(f"{int(i) + 1}\n" for i in unchar_0based), encoding="utf-8"
    )

    # Filter CSV rows to non-uncharacterized by original 0-based index from mol_id ('gdb_k' -> k-1)
    csv_orig_idx = np.array([int(r[0].split("_")[1]) - 1 for r in csv_rows], dtype=np.int64)
    assert np.all(np.diff(csv_orig_idx) == 1), "CSV mol_id should enumerate 0..133884 sequentially"

    # 3. Build ASE db via schnetpack create_dataset on tmpfs /tmp (avoids slow per-transaction
    # fsync on btrfs), then copy once into data/raw/qm9.db
    import shutil
    import tempfile
    build_dir = Path(tempfile.mkdtemp(prefix="qm9_ase_build_", dir="/tmp"))
    build_db = build_dir / "qm9.db"
    db_path = raw_dir / "qm9.db"
    if db_path.exists():
        db_path.unlink()
    for extra in (db_path.with_suffix(".db-journal"), db_path.with_suffix(".db-wal")):
        if extra.exists():
            extra.unlink()
    ha_to_ev = float(convert_units("Ha", "eV"))
    dataset = create_dataset(
        datapath=str(build_db),
        format=AtomsDataFormat.ASE,
        distance_unit="Ang",
        property_unit_dict={U0_KEY: "Ha"},
    )

    u0_ha_all = []
    pos_list_all = []
    z_list_all = []
    batch_prop = []
    max_pos_diff_pyg = 0.0
    max_u0_diff_pyg_ev = 0.0

    pyg_ptr = 0
    csv_map = {int(o): r for o, r in zip(csv_orig_idx, csv_rows)}

    with open(raw_dir / "gdb9.sdf", "rb") as f:
        for expected_raw in range(133_885):
            title, symbols, coords = parse_sdf_stream(f)
            assert title is not None, f"SDF ended early at {expected_raw}"
            # Keep only characterized molecules using monotonic pointer (O(1) per row)
            if pyg_ptr >= len(valid_raw_idx) or expected_raw != int(valid_raw_idx[pyg_ptr]):
                continue
            pyg_d = pyg_data[pyg_ptr]
            assert int(pyg_d["idx"]) == expected_raw
            assert title == pyg_d["name"] == f"gdb_{expected_raw + 1}"
            r = csv_map[expected_raw]
            assert r[0] == title

            z_arr = np.array([atomic_numbers[s] for s in symbols], dtype=np.int64)
            pos_arr = np.array(coords, dtype=np.float64)
            pyg_z = pyg_d["z"].numpy()
            pyg_pos = pyg_d["pos"].numpy().astype(np.float64)
            assert np.array_equal(z_arr, pyg_z), f"z mismatch at raw idx {expected_raw}"

            u0_ha = float(r[u0_col])
            pyg_u0_ev = float(pyg_d["y"][0, 7])
            max_pos_diff_pyg = max(max_pos_diff_pyg, float(np.max(np.abs(pos_arr - pyg_pos))))
            max_u0_diff_pyg_ev = max(max_u0_diff_pyg_ev, abs(u0_ha * 27.211386246 - pyg_u0_ev))

            z_list_all.append(z_arr.astype(np.int16))
            pos_list_all.append(pos_arr)
            u0_ha_all.append(u0_ha)
            batch_prop.append({
                structure.Z: z_arr,
                structure.R: pos_arr,
                structure.cell: np.zeros((3, 3), dtype=np.float64),
                structure.pbc: np.zeros(3, dtype=bool),
                U0_KEY: np.array([u0_ha], dtype=np.float64),
            })
            pyg_ptr += 1
            if len(batch_prop) >= 10_000:
                dataset.add_systems(property_list=batch_prop)
                batch_prop = []

    if batch_prop:
        dataset.add_systems(property_list=batch_prop)

    assert pyg_ptr == 130_831, f"Expected 130,831 characterized systems, got {pyg_ptr}"
    # Ensure connection closed before copying file
    del dataset
    import gc
    gc.collect()
    shutil.copyfile(build_db, db_path)
    shutil.rmtree(build_dir, ignore_errors=True)
    print(f"ASE db written: {db_path} ({db_path.stat().st_size:,} bytes)")
    print(f"Cross-check vs PyG: max |pos diff| = {max_pos_diff_pyg:.2e} A, max |U0 diff (eV)| = {max_u0_diff_pyg_ev:.4f} eV")

    # 4. Verify official schnetpack loader with property_units={'energy_U0':'eV'}
    ld = load_dataset(
        str(db_path),
        AtomsDataFormat.ASE,
        load_properties=[U0_KEY],
        property_units={U0_KEY: "eV"},
        distance_unit="Ang",
    )
    sample0 = ld[0]
    print("Loaded keys from official loader:", {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k, v in sample0.items()})
    u0_ev_db = np.array([float(ld[i][U0_KEY].reshape(-1)[0]) for i in range(200)])
    expected0 = np.array(u0_ha_all[:200]) * ha_to_ev
    assert np.allclose(u0_ev_db, expected0, atol=1e-10), np.max(np.abs(u0_ev_db - expected0))

    u0_ev_all = np.array(u0_ha_all, dtype=np.float64) * ha_to_ev
    orig_idx_path = manifest_dir / "row_to_original_index.npy"
    np.save(orig_idx_path, valid_raw_idx)

    manifest = {
        "dataset": "QM9 (B3LYP/6-31G(2df,p)) characterized subset",
        "num_rows": len(valid_raw_idx),
        "storage_db": str(db_path.relative_to(ROOT)),
        "db_sha256": sha256_file(db_path),
        "row_to_original_index_sha256": sha256_file(orig_idx_path),
        "raw_index_convention": "0-based index i in 0..133884 corresponding to file dsgdb9nsd_{i+1:06d}.xyz / gdb_{i+1}",
        "u0_storage_unit": "Ha",
        "u0_export_unit": "eV",
        "ha_to_ev_factor_schnetpack": ha_to_ev,
        "coordinates_source": "gdb9.sdf (4 decimal places in Angstrom, exact decimal values in float64)",
        "source_archives": {
            "deepchem_qm9.zip": {
                "url": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip",
                "sha256": sha256_file(dc_zip_path),
            },
            "pyg_qm9_v3.zip": {
                "url": "https://data.pyg.org/datasets/qm9_v3.zip",
                "sha256": sha256_file(pyg_zip_path),
            },
        },
        "crosscheck_vs_pyg": {
            "max_abs_pos_diff_angstrom": max_pos_diff_pyg,
            "max_abs_u0_diff_ev_vs_pyg_float32": max_u0_diff_pyg_ev,
        },
        "u0_ev_min_max_median": [float(u0_ev_all.min()), float(u0_ev_all.max()), float(np.median(u0_ev_all))],
    }
    (manifest_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("dataset_manifest.json written.")


if __name__ == "__main__":
    main()
