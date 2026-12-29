# QM9 非神经预测模型开发任务规格（Route B）

你的任务是在 QM9 原子化能任务上开发一个**非神经网络**预测程序。最终主指标为逐分子 MAE（单位 eV/分子，不除以原子数），标签为 QM9 原始 `energy_U0`（单位 eV）。

## 1. 数据与信息约束（硬约束，违反则提交作废）
1. **你只能使用训练集**。给你的训练数据 `train_data.npz` 包含约 78,000 个分子（5 折交叉验证中的训练折；最终全量重训时为 97,703 个分子）的原子序数 `z`、三维坐标 `pos`（Å）和标签 `energy_U0`（eV）。
2. **验证集和测试集不向你开放**。正式提交的外部评测器使用固定的 5 折交叉验证（train_idx 内部，冻结 `cv_fold`）：
   - 每一折只把该折的**训练子集**（含标签）传给 `train.py` 的 `--train-data`；
   - `predict.py` 的 `--input` 只含分子的 `z` 和 `pos`（**不含任何标签**）；
   - MAE 由外层脚本用其自身持有的留出标签计算，只把**汇总 CV 指标**返回给你。
3. **所有模型参数和数据统计量只能从 `--train-data` 学习**：原子参考能、特征均值/方差、核宽、原型、字典、landmarks、特征袋长度等，一律只能从本次 `train.py` 收到的 `--train-data` 拟合。严禁把外部统计量、硬编码训练标签表、预训练神经模型权重带入模型。
4. **禁止联网、禁止访问工作目录以外的数据文件**。运行环境（`.venvs/nonnn`）开启了运行时审计钩子，网络连接、子进程调用以及访问受保护路径都会直接抛出 `PermissionError`。
5. **最终模型必须是非神经模型**，不得使用：
   - `torch` / `pytorch_lightning` / `schnetpack` / `tensorflow` / `keras`；
   - `sklearn.neural_network`（MLP 等）；
   - 预训练神经描述符、神经蒸馏（不得用神经网络教师预测当标签训练）；
   - 任意 pickle 对象反序列化外部模型。
6. 允许使用 `.venvs/nonnn` 中已安装的库：`numpy`、`scipy`、`scikit-learn`（线性模型/核方法/树模型等非神经模型）、`numba`、`ase`、`h5py`。允许线性代数优化、KRR、稀疏 KRR、Nyström、随机特征、多体基展开、不变描述符等。不支持 GPU（CUDA 不可用）。

## 2. 提交接口（每次正式提交必须满足）
在你的提交目录中提供 `train.py` 和 `predict.py`（同目录下可以有你自己写的其他 `.py` 模块）：

```bash
# 拟合：只读 --train-data 拟合参数，结果保存到 --output/artifact/
python train.py \
  --train-data <train_fold.npz> \
  --config <config.json> \
  --output <output_dir> \
  --seed <int>

# 预测：读取已保存的 artifact，对 --input 中的分子输出逐分子预测
python predict.py \
  --artifact <artifact_dir> \
  --input <molecules_geometry_only.npz> \
  --output <predictions.npy>
```

- 若 `--config` 指向的 JSON 存在，你可以从中读取超参数；你的代码必须有内置默认超参数以便独立运行。
- 产物目录约定：外层脚本会在 `train.py --output <out>` 后，优先到 `<out>/artifact` 寻找模型文件（若不存在则直接用 `<out>`）。建议统一写到 `<out>/artifact/`。
- 预测输出文件：`.npy` 一维数组，shape `[N]`（或 `[N,1]`），dtype 为浮点数，无 NaN/Inf，顺序与 `--input` 严格一致。
- 模型文件格式：只保存数值数组（`.npy` / `.npz` 非 object 数组 / JSON）。**不要保存 `.pkl`、`.pt`、`.ckpt` 文件**（静态审查会直接拒绝）。代码与模型推理所需的学习状态大小都会被记录。
- 推理速度：推理脚本独立启动，请让 `predict.py` 的总耗时可控（每次调用会有超时与内存上限）。

## 3. 必须通过的物理与软件自检（自动执行）
外层脚本在正式计分前会自动运行以下检查，任一失败则本次提交记为失败：
1. **原子排列不变性**：随机置换分子内原子顺序，预测变化必须 < `1e-5` eV。
2. **平移与旋转不变性**：整体旋转/平移坐标，预测变化必须 < `1e-5` eV。
   - 因此特征必须是原子排列、平移、旋转不变的（距离、内坐标、不变核、谱特征、多体不变量等）。不要直接用原始 Cartesian 坐标做回归。
3. **输入顺序一致性**：把输入分子列表打乱顺序，输出预测必须按相同顺序对应变化（不能依赖输入顺序或分子在数组中的位置）。
4. **有限性与形状**：输出 shape 正确且全部为有限值。
5. **资源上限**：每个候选最多使用 32 CPU 核、64 GiB 内存，单次 `train.py` / `predict.py` 调用受超时限制。

## 4. 反馈与评分
- 你的正式成绩是**训练集内部固定 5 折 CV 的平均逐分子 MAE**（单位 eV），越小越好。
- 你能拿到的反馈 JSON 形如：
  ```json
  {
    "submission_id": "track1_round012",
    "cv_mae_ev": 0.0,
    "cv_rmse_ev": 0.0,
    "fold_mae_ev": [0.0, 0.0, 0.0, 0.0, 0.0],
    "train_wall_time_s": 0.0,
    "inference_ms_per_1000": 0.0,
    "peak_memory_gb": 0.0,
    "artifact_size_mb": 0.0,
    "invariance_tests_passed": true,
    "status": "ok"
  }
  ```
  **不会提供任何逐分子预测或逐分子残差**，也不会提供外部验证集或测试集指标。
- 搜索预算：正式阶段每条线路最多 40 次正式提交。低成本子集实验请在收到正式提交前自行在工作区内做小规模筛选。
- 平局排序：CV MAE 相同时依次比较模型状态大小、推理速度。

## 5. 数据格式说明（见 DATA_API.md）
`train.py` 的 `--train-data` 和 `predict.py` 的 `--input` 都是 `.npz`，格式：
- `z_flat`: `int16` 一维数组，所有分子的原子序数拼接（值为 1, 6, 7, 8, 9 对应 H, C, N, O, F）；
- `pos_flat`: `float64` 二维数组，shape `[N_atoms_total, 3]`，单位 Å；
- `offsets`: `int64` 一维数组，长度 `N_molecules + 1`，第 `i` 个分子的原子范围是 `[offsets[i]:offsets[i+1]]`；
- `y_u0_ev`（**只在 `--train-data` 中有**）：`float64` 一维数组，长度 `N_molecules`，原始 `energy_U0` 单位 eV（数值绝对值很大，量级在 -1,000 到 -20,000 eV，建议先拟合训练集原子参考能再建模残差）。

`example_baseline/` 中提供了一个最小可运行的纯 NumPy 接口示例（距离直方图 + 岭回归），仅用于演示文件接口与不变性写法，未做任何性能调优。

## 6. 预运行验证出的工程注意事项（必读）
1. **float64 精度**：不变性测试的容差是 `1e-5` eV。如果在特征、PCA、核距离矩阵中混用 `float32`，旋转对称性误差可能放大到 ~3e-5 eV 导致 `invariance_failed`。请端到端使用 `float64`。
2. **并行与线程**：
   - 外层守卫已设置 `NUMBA_THREADING_LAYER=workqueue`（避免 `/dev/shm` 信号量警告），并修正了 `RLIMIT_CPU`（不会误杀多线程 BLAS/Numba）。
   - **不要使用** `multiprocessing.Pool` / `ProcessPoolExecutor`（`/dev/shm` POSIX 信号量被容器禁用，会直接报 `PermissionError`）。并行优先用 Numba `@njit(parallel=True)`、`ThreadPoolExecutor`、或 BLAS 多线程（可用 `threadpoolctl.threadpool_limits` 控制 BLAS 线程数，避免 OpenBLAS 满核空转导致 CPU 时间暴涨）。
3. **内存共享上限**：本机物理内存约 251 GB 由多个进程共享（不是单进程独享）。正式提交单进程受外层 `RLIMIT_AS` 64 GiB 限制，但请主动把峰值内存控制在 **≤ 32 GB**；进行本地小实验时每次最多跑一个大进程、峰值 RSS ≤ 16 GB，避免并发多轨实验叠加触发系统 OOM（被 OOM 杀死时进程直接 SIGKILL、无 Python 异常）。
4. **推理耗时口径**：`inference_ms_per_1000` 包含 `predict.py` 独立 Python 进程的启动、NumPy/SciPy 导入和模型加载开销（约 1–2 秒固定成本）。可以用 `numba` 配合 `cache=True` 减少重复 JIT 编译时间（`__pycache__` 不会被计入代码哈希）。
