> **Public provenance & scope note**: Copied verbatim (below this note) from workspace audit commit `5445ed5` (`docs/formal_cross_track_hint_audit.md`). In this document, "test set still sealed" refers to the **search host and HL agents**: `eval_bundle.enc` and plaintext test labels were never decrypted on the search machine, and `EVAL_KEY` stayed off-machine with the custodian. Separately, the pre-unblinding frozen snapshot (`track1_formal_014`, `track2_formal_022`, `track3_formal_015`) was evaluated once off-machine on the custodian's computer (`DBL`) and its aggregate results are reported in README Section 1. **All three frozen snapshot models were completed before any of the cross-track prompts listed below.**

# Formal Search Cross-Track Prompt Audit (Discovered and Disclosed on 2026-12-30)

Status: **Disclosed post-hoc audit during Stage 4 (test set still sealed and untouched)**.
Evidence source: verbatim first user prompts extracted from DSH subagent session logs
(`/home/jgong/.dsh/sessions/--home-jgong-study-beatschnet--/*/session.v4.jsonl.zstd`), cross-checked against
`lineage/submissions.jsonl` timestamps.

## 1. Summary finding
Initial formal batches (Batch 1 for all 3 tracks) started from identical task specs in fresh workspaces.
However, during later batch handoffs, **the outer orchestrator (Lead agent) included specific feature/method
suggestions in a track's next-batch prompt that had originated from another track's prior formal results**.
Therefore, the tracks **cannot be described as fully isolated / mutually blind for their entire formal trajectories**.
The correct description is **multi-track evolutionary search with a few documented cross-track idea migrations
via the orchestrator** (analogous to elite migration / multi-agent co-evolution), rather than 3 blind independent trials.

**Crucial scope boundary (what is NOT affected):**
- **Sealed test set and public `val_idx`**: never accessed, decrypted, or used by any model or prompt.
  Keys remain off-machine with the user. Target test predictions remain sealed inside `eval_bundle.enc`.
- **Non-neural constraint & train-only parameter fitting**: unaffected; all candidate models still fit only on `--train-data`.
- **Primary Phase-1 comparison (`HL primary` vs `public SchNet` on the sealed test set with paired bootstrap)**
  remains statistically valid with respect to test-set independence.
- **Candidate selection rule**: unchanged (each track's winner by best formal CV MAE among `status='ok'`, overall primary
  by validation/CV MAE before test). No rule changes made based on test results (test is unopened).
- What IS affected is **how much of the multi-track "independence" we can claim** when reporting search diversity
  and attributing discoveries to independent lines.

## 2. Verified cross-track prompt transfers (verbatim evidence from session logs)

### Transfer A — track2 → track1: graph-topology descriptors hint (Batch 4 for track1)
- **Origin context**: track2 formal_019 introduced heavy-atom covalent-graph BFS ring-topology torsion channels (`RT`) and improved to 10.0767 meV (completed UTC 2026-12-29T10:24:10Z).
- **Prompt delivered**: `Formal HL track 1 batch 4` (session created **UTC 2026-12-29T15:19:57.267Z**).
  Verbatim excerpt: *"寻找与局部原子核共线性低的新信息轴（例如图距离/最短路径拓扑分布、连通子图计数不变量……）"* and item 3 mentioning *"稳健的凸组合/截尾防离群"*.
- **Adoption in track1**: track1 `formal_016` introduced `Gtopo` (graph-distance / shortest-path hop pair histograms). Initially linear form gave mixed results (`016` 9.53, `017` 9.56 meV), but later as an RBF view (`E`) it contributed to `formal_018` (9.263 meV) and `formal_019` (9.175 meV). Note: track1's `Gp` global pair-distance branch itself predated this (`011`, completed UTC 06:41 / 08:42, from track1's own batch-2 exploration, **not** from another track).

### Transfer B — track2 → track1: residual clipping with `margin=0.5 eV` (Batch 5 for track1)
- **Origin context**: track2's signature outlier-control mechanism since `formal_003` was train-residual clipping `[min(y_res)-0.5, max(y_res)+0.5]`.
- **Prompt delivered**: `Formal HL track 1 batch 5` (session created **UTC 2026-12-30T00:45:45.310Z**).
  Verbatim excerpt: *"也可在 `train.py` 内对预测偏离训练原子参考残差范围过远的分量加训练集导出的预测残差限幅 `[min_train_res - margin, max_train_res + margin]`（例如 margin=0.5 eV）"* (also listed `gp_reg_rel ∈ {..., 1e-5}` in item 1).
- **Adoption in track1**: `track1_formal_021` notes literally record *"gp_reg_rel from 2e-8 to 1e-5, plus train-only residual prediction clip [min_train_res-0.5, max_train_res+0.5] eV"*.
  Result: MAE improved 9.175 → **9.140 meV** and **RMSE dropped sharply from 26.83 → 20.80 meV**. Subsequent track1 winners (`022` 9.040, `023` 8.975, `024` 8.937 meV) inherit this residual clipping and block regularization.

### Transfer C — track1 → track2: topological-hop pair basis and global shape invariants (Batch 7 for track2)
- **Origin context**: track1 had already demonstrated `Gtopo` hop-stratified pair features (1/2/3/≥4 hop classes) in `018`–`020`.
- **Prompt delivered**: `Formal HL track 2 batch 7` (session created **UTC 2026-12-30T02:07:24.019Z**).
  Verbatim excerpt: *"例如按图距离/最短路径跳数分层的分子整体几何对分布（1-2、1-3、1-4、长程非键对分开）、或分子整体形状/尺寸几何矩（回转半径张量本征值不变量、有效体积、球形度类全局不变量）"*.
- **Adoption in track2**: `track2_formal_031` introduced `topo_pair.py` (`bkind 34`, 4 hop classes `2/3/4/>=5` pair radial basis, `TP4` block), followed by `GS` global shape and `ND` nonbonded features (`031` 9.331, `032` 9.209, `033` 9.167, `034` 9.031 meV). So track2's post-`030` improvement from 9.46 to ~9.03 meV directly incorporated the topological-hop basis hinted in the prompt.

### Track 3 independence check
- Prompts for `Formal HL track 3 batch 1` through `batch 6` were also audited from session logs.
- Their suggestions were derived from **track3's own `JOURNAL.md`** (Gaussian/Matérn kernel widths, H vs heavy-atom center quotas, `fps_pool_max`, `pool_n_mols`, IRLS soft-budget guards, internal holdout residual model on its own local trunk).
- Track3's actual formal winners (`015`–`027`, best `027` = 12.970 meV) follow its **own center-allocation / capacity-expansion trajectory**, not features imported from track1 or track2. (One prompt in track3 batch 6 listed generic optional words *"扭转/环褶皱或共轭平面性"* as a secondary idea, which track3 did **not** adopt in its winning models — winners `026`/`027` use heavy-atom basis capacity expansion, not torsion features.)
- Hence **track3 is the cleanest / effectively independent trajectory** with respect to cross-track feature adoption (prompt-level generic context existed, no adopted cross-track features traced).

## 3. Protocol framing and how results will be reported
1. Do NOT modify the pre-specified primary winner-selection rule based on this discovery (selection rule = best formal CV MAE per track → overall lowest CV MAE, all chosen before unsealing test).
2. In all reports (`docs/deviations_from_official.md`, `results/` final tables, and final writeup), describe the search honestly as:
   > "An orchestrated multi-track Heuristic Learning search starting from 3 identical fresh workspaces; track3 evolved without adopting cross-track feature hints, whereas track1 (from round 16/21) and track2 (from round 31) incorporated specific cross-track feature ideas suggested by the orchestrating agent."
3. When explaining where ideas came from (plan §8.4), explicitly credit cross-track prompt migration by the orchestrator rather than presenting them as 3 independent convergent discoveries.
4. **Preventive rule effective immediately**: All future batch prompts given by the orchestrator will contain **no method, feature, or regularization specifics originating from other tracks** — only the track's own `JOURNAL.md` history, frozen protocol rules, and generic compute/budget execution discipline (timeouts, CPU/memory caps).
