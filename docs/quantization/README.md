# Track 2 Post-Hoc Quantization & Compression Study (Documentation)

Files:
- `quant_study_results.json` — **verbatim** output of the original train-only study (3,000 training molecules; no test/val access during the study; frozen model untouched).
- `README_zh_original.md` — **verbatim** Chinese study notes from `quant_experiment_track2/README.md` (local path references in that file refer to the original workspace directory).
- `../fp32_quant_test_check.json` — **post-study full-test verification** of the recommended 1.03 MB FP32-weight compact model on all 23,380 `test_idx` and 9,748 `val_idx` molecules (executed after all HL search permanently ended).

## Important label clarification for `quant_study_results.json`

The JSON's legacy list key `lossless_size_estimates_mb` groups four container formats for size comparison only — **they are NOT all lossless**:

1. Uncompressed FP64 + int64 (`13.864 MB`) — original format (exact).
2. `np.savez_compressed` on unchanged FP64 + int64 arrays (`1.799 MB`) — **strictly lossless** (`predict.py` `diff = 0.0`).
3. `cm` int32 + weights FP32 (`1.033 MB`) — **near-lossless**: weights stored as FP32, loaded and computed in FP64 by official `predict.py`. Full-test MAE `9.216267 meV` vs FP64 `9.216272 meV` (MAE change `−0.000005 meV`).
4. `cm` uint16 + BF16 weights (`0.663 MB`) — **lossy and unusable**: BF16 weights alone degrade MAE by `+47.7 meV` on the sample. Do not cite `0.66 MB` as a viable model size.

## Size-vs-MAE Pareto figure (full locked-test evaluation)

`quant_pareto_points.json` contains the exact on-disk `np.savez_compressed` container sizes and locked-test MAEs plotted in README's quantization section (`docs/figures/quantization_size_vs_mae_pareto.png`). `mixed_fp16_quant_test_check.json` (in `docs/`) records full-test verification of the 0.80 MB mixed `wa` FP16 / `wt` FP32 drop-in model run directly with unmodified `predict.py`.

Reproduce the figure from the bundled JSON:

```bash
python scripts/make_quant_pareto.py
```

## Reproduce the train-only study from this repository

Download training data first (`python tools/fetch_final_assets.py --with-train`, or pass `--train-data /path/to/train_molecules.npz`), plus frozen weights in `final_candidates/track2_formal_040_seed0/artifact/model.npz`, then run:

```bash
python scripts/run_quant_study_track2.py --train-data train_molecules.npz --n-mols 3000
```

It writes `results_quant/quant_study_results.json` (same schema and numbers as the bundled JSON; internal cross-check verifies baseline forward pass equals `predict.py` to `0.0 meV`).
