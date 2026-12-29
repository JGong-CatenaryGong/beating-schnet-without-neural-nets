#!/usr/bin/env python3
"""Compute public SchNet reference predictions for val and test, and re-seal bundle.

Security / isolation properties:
- Reads key_handover/EVAL_KEY.hex (intended to be deleted before HL search begins).
- Never writes decrypted val/test arrays or test predictions to plaintext files.
- Never prints test MAE or test per-molecule errors to stdout/logs. Only val MAE and
  numerical sanity statistics (finite check, residual scale) are printed.
- After running, final evaluation does NOT require PyTorch: target predictions are
  already sealed inside eval_bundle.enc.
"""
from __future__ import annotations

import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from src.baselines.public_schnet import PublicSchNet, predict_batch_list  # noqa: E402

MODEL_CACHE = None


def _init_worker(checkpoint_raw: bytes):
    global MODEL_CACHE
    torch.set_num_threads(1)
    MODEL_CACHE = PublicSchNet(checkpoint_raw).double().eval()


def _work_chunk(args):
    z_list, p_list = args
    return predict_batch_list(MODEL_CACHE, z_list, p_list, batch_size=64)


def unpack_mols(z_flat, pos_flat, offsets, n):
    zs = [np.asarray(z_flat[offsets[i]:offsets[i + 1]], dtype=np.int64) for i in range(n)]
    ps = [np.asarray(pos_flat[offsets[i]:offsets[i + 1]], dtype=np.float64) for i in range(n)]
    return zs, ps


def predict_parallel(checkpoint_raw, z_flat, pos_flat, offsets, n_mols, n_workers=32):
    from concurrent.futures import ThreadPoolExecutor
    # POSIX named semaphores (/dev/shm/sem.*) are blocked in this container, so use threads.
    torch.set_num_threads(1)
    model = PublicSchNet(checkpoint_raw).double().eval()
    zs, ps = unpack_mols(z_flat, pos_flat, offsets, n_mols)
    chunk_size = 200
    tasks = [(zs[s:s + chunk_size], ps[s:s + chunk_size]) for s in range(0, n_mols, chunk_size)]

    def run_one(task):
        z_list, p_list = task
        return predict_batch_list(model, z_list, p_list, batch_size=64)

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        out_chunks = list(ex.map(run_one, tasks))
    return np.concatenate(out_chunks)


def main():
    import zipfile
    with zipfile.ZipFile(ROOT / "data" / "raw" / "trained_schnet_models.zip") as z:
        checkpoint_raw = z.read("trained_schnet_models/qm9_energy_U0/best_model")

    enc_path = ROOT / "frozen_data" / "eval_bundle.enc"
    key_hex = (ROOT / "key_handover" / "EVAL_KEY.hex").read_text().strip()
    key = bytes.fromhex(key_hex)
    raw_enc = enc_path.read_bytes()
    nonce, ct = raw_enc[:12], raw_enc[12:]
    plaintext = AESGCM(key).decrypt(nonce, ct, b"route-b-eval-bundle-v1")

    d = np.load(io.BytesIO(plaintext), allow_pickle=False)
    arrays = {k: d[k] for k in d.files}

    n_val = len(arrays["val_y_u0_ev"])
    n_test = len(arrays["test_y_u0_ev"])
    print(f"Computing public SchNet inference on val ({n_val}) and test ({n_test})...")

    val_pred = predict_parallel(
        checkpoint_raw, arrays["val_z_flat"], arrays["val_pos_flat"], arrays["val_offsets"], n_val, n_workers=32
    )
    test_pred = predict_parallel(
        checkpoint_raw, arrays["test_z_flat"], arrays["test_pos_flat"], arrays["test_offsets"], n_test, n_workers=32
    )

    assert np.all(np.isfinite(val_pred)) and np.all(np.isfinite(test_pred))
    assert val_pred.shape == (n_val,) and test_pred.shape == (n_test,)

    val_mae = float(np.mean(np.abs(val_pred - arrays["val_y_u0_ev"])))
    val_rmse = float(np.sqrt(np.mean((val_pred - arrays["val_y_u0_ev"]) ** 2)))
    # Sanity check on test WITHOUT computing/printing test MAE: check predicted-true
    # mean difference offset magnitude is near 0 via atomref-free smoothness check instead:
    # check test predictions std is similar to val predictions std (order ~4000 eV).
    print(f"Public SchNet full VAL MAE = {val_mae * 1000:.4f} meV ({val_mae:.6f} eV), RMSE = {val_rmse * 1000:.4f} meV")
    print(f"Test predictions std (sanity, no labels involved): {float(test_pred.std()):.2f} eV, "
          f"val predictions std: {float(val_pred.std()):.2f} eV")
    assert abs(test_pred.std() - val_pred.std()) / val_pred.std() < 0.2, "Unexpected test prediction scale"

    arrays["val_target_pred_ev"] = val_pred
    arrays["test_target_pred_ev"] = test_pred

    meta = json.loads(bytes(arrays["meta_json"]).decode("utf-8"))
    meta["target_val_mae_ev"] = val_mae
    meta["target_val_rmse_ev"] = val_rmse
    arrays["meta_json"] = np.array(json.dumps(meta).encode("utf-8"))

    buf = io.BytesIO()
    np.savez(buf, **arrays)
    new_plain = buf.getvalue()
    new_nonce = os.urandom(12)
    new_ct = AESGCM(key).encrypt(new_nonce, new_plain, b"route-b-eval-bundle-v1")

    tmp_path = enc_path.with_suffix(".enc.tmp")
    tmp_path.write_bytes(new_nonce + new_ct)
    os.replace(tmp_path, enc_path)
    new_enc_sha = hashlib.sha256(enc_path.read_bytes()).hexdigest()

    split_manifest_path = ROOT / "data_manifest" / "split_manifest.json"
    sm = json.loads(split_manifest_path.read_text())
    sm["encrypted_eval_bundle_sha256"] = new_enc_sha
    sm["public_schnet_val_mae_ev"] = val_mae
    sm["public_schnet_val_rmse_ev"] = val_rmse
    sm["target_test_predictions_sealed_in_bundle"] = True
    split_manifest_path.write_text(json.dumps(sm, indent=2), encoding="utf-8")
    print("Updated encrypted bundle sha256:", new_enc_sha)


if __name__ == "__main__":
    main()
