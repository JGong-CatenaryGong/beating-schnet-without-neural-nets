#!/usr/bin/env python3
"""Download official public SchNet trained models zip (contains target best_model and official split.npz)."""
import hashlib, urllib.request, zipfile
from pathlib import Path

URL = "https://www.quantum-machine.org/datasets/trained_schnet_models.zip"
EXPECTED_MODEL_SHA = "ca567abbd43b5d0740a558d708761e232cf6d5e732f3ec498bc608e67105c62d"


def main():
    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    zp = out / "trained_schnet_models.zip"
    if not zp.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, zp)
    with zipfile.ZipFile(zp) as z:
        ck = z.read("trained_schnet_models/qm9_energy_U0/best_model")
    sha = hashlib.sha256(ck).hexdigest()
    assert sha == EXPECTED_MODEL_SHA, f"best_model sha mismatch: {sha}"
    print(f"Verified best_model SHA-256: {sha}")
    print(f"Official split.npz present: {'trained_schnet_models/qm9_energy_U0/split.npz' in zipfile.ZipFile(zp).namelist()}")


if __name__ == "__main__":
    main()
