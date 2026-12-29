"""B0: Bag of Bonds (BoB) + Laplacian Kernel Ridge Regression (Nystrom approximation).

Non-neural reference baseline. Runs in .venvs/nonnn (NumPy/SciPy/Numba only; NO PyTorch).

Feature convention (frozen for B0):
- Element set learned from training molecules only (QM9: H, C, N, O, F).
- Diagonal bags (one per element z): values `0.5 * z**2.4` for each atom of type z,
  sorted descending.
- Off-diagonal bags (for each unordered pair za <= zb): Coulomb values `Za*Zb/r_ij`
  over all i in za, j in zb (za < zb) or all i < j (za == zb), sorted descending.
- Bag order: [diag_Ze for e in elements] + [pair_Za_Zb for a<=b in lexicographic order].
- Bag lengths L_bag are fitted ONLY on training molecules (max bag size in train).
  transform() pads with 0.0 (smaller than all positive Coulomb values) and truncates
  excess values beyond L_bag after descending sort; overflow counts are reported.

Model:
- Atomic reference energies fitted by least squares on fit-set labels only, plus
  residual mean offset on fit-set. Laplacian kernel exp(-||x-x'||_1 / sigma) with
  Nystrom landmarks drawn ONLY from fit-set rows (fixed seed). Solves SPD system:
  (C^T C + reg_lambda * n * W + eps * I) beta = C^T y_res, prediction K(x,L) @ beta.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg
from numba import njit, prange


@njit(cache=True, inline="always")
def _pair_bag_id(a, b, n_elem):
    # upper triangle of a<=b enumerated row-major: (0,0),(0,1)...,(0,E-1),(1,1),...
    tri_offset = a * n_elem - (a * (a - 1)) // 2 + (b - a)
    return n_elem + tri_offset


@njit(cache=True)
def _compute_max_bag_lengths(z_comp, n_mol, offsets, n_elem):
    max_diag = np.zeros(n_elem, dtype=np.int64)
    n_pair = (n_elem * (n_elem + 1)) // 2
    max_pair = np.zeros(n_pair, dtype=np.int64)
    for i in range(n_mol):
        s, e = offsets[i], offsets[i + 1]
        cnt = np.zeros(n_elem, dtype=np.int64)
        for a in range(s, e):
            cnt[z_comp[a]] += 1
        for a in range(n_elem):
            if cnt[a] > max_diag[a]:
                max_diag[a] = cnt[a]
            for b in range(a, n_elem):
                p = _pair_bag_id(a, b, n_elem) - n_elem
                v = cnt[a] * cnt[b] if a < b else (cnt[a] * (cnt[a] - 1)) // 2
                if v > max_pair[p]:
                    max_pair[p] = v
    return max_diag, max_pair


@njit(parallel=True, cache=True)
def _extract_bob(z_real, z_comp, pos, offsets, n_elem, max_diag, max_pair, out_cols):
    n_mol = len(offsets) - 1
    n_bags = n_elem + (n_elem * (n_elem + 1)) // 2
    max_len = np.empty(n_bags, dtype=np.int64)
    for a in range(n_elem):
        max_len[a] = max_diag[a]
    for a in range(n_elem):
        for b in range(a, n_elem):
            max_len[_pair_bag_id(a, b, n_elem)] = max_pair[a * n_elem - (a * (a - 1)) // 2 + (b - a)]

    bag_col = np.zeros(n_bags, dtype=np.int64)
    c_off = 0
    for b in range(n_bags):
        bag_col[b] = c_off
        c_off += max_len[b]

    out = np.zeros((n_mol, c_off), dtype=np.float64)
    over_count = np.zeros(n_bags, dtype=np.int64)

    for i in prange(n_mol):
        s, e = offsets[i], offsets[i + 1]
        local_buf = np.zeros((n_bags, 512), dtype=np.float64)
        cnt = np.zeros(n_bags, dtype=np.int64)
        for a in range(s, e):
            ec = int(z_comp[a])
            zr = float(z_real[a])
            v = 0.5 * (zr ** 2.4)
            c0 = cnt[ec]
            if c0 < 512:
                local_buf[ec, c0] = v
            cnt[ec] = c0 + 1
        for a in range(s, e):
            ea = int(z_comp[a])
            za = float(z_real[a])
            for b in range(a + 1, e):
                eb = int(z_comp[b])
                zb = float(z_real[b])
                bag_id = _pair_bag_id(ea, eb, n_elem) if ea <= eb else _pair_bag_id(eb, ea, n_elem)
                dx = pos[a, 0] - pos[b, 0]
                dy = pos[a, 1] - pos[b, 1]
                dz = pos[a, 2] - pos[b, 2]
                r = np.sqrt(dx * dx + dy * dy + dz * dz)
                c0 = cnt[bag_id]
                if c0 < 512:
                    local_buf[bag_id, c0] = (za * zb) / r
                cnt[bag_id] = c0 + 1

        for b in range(n_bags):
            total = cnt[b]
            cap = 512 if total > 512 else total
            arr = local_buf[b, :cap].copy()
            arr.sort()
            ml = max_len[b]
            keep = ml if cap > ml else cap
            for k in range(keep):
                out[i, bag_col[b] + k] = arr[cap - 1 - k]

    # Exact overflow counts computed deterministically without races
    over_exact = np.zeros(n_bags, dtype=np.int64)
    for i in range(n_mol):
        s, e = offsets[i], offsets[i + 1]
        ec_cnt = np.zeros(n_elem, dtype=np.int64)
        for a in range(s, e):
            ec_cnt[z_comp[a]] += 1
        for a in range(n_elem):
            if ec_cnt[a] > max_diag[a]:
                over_exact[a] += 1
            for b in range(a, n_elem):
                v = ec_cnt[a] * ec_cnt[b] if a < b else (ec_cnt[a] * (ec_cnt[a] - 1)) // 2
                if v > max_pair[a * n_elem - (a * (a - 1)) // 2 + (b - a)]:
                    over_exact[_pair_bag_id(a, b, n_elem)] += 1

    return out, over_exact


@njit(parallel=True, fastmath=True, cache=True)
def laplacian_kernel(X, L, sigma):
    n = X.shape[0]
    m = L.shape[0]
    d = X.shape[1]
    K = np.empty((n, m), dtype=np.float64)
    inv_s = 1.0 / sigma
    for i in prange(n):
        xi = X[i]
        for j in range(m):
            lj = L[j]
            s = 0.0
            for k in range(d):
                s += abs(xi[k] - lj[k])
            K[i, j] = np.exp(-s * inv_s)
    return K


class BoBTransformer:
    def __init__(self):
        self.elements = None

    def _prepare(self, z_list, pos_list):
        elems = sorted({int(v) for arr in z_list for v in np.asarray(arr).tolist()})
        self.elements = elems
        zmap = {z: i for i, z in enumerate(elems)}
        z_real = np.concatenate([np.asarray(z, dtype=np.int64) for z in z_list])
        z_comp = np.array([zmap[int(v)] for v in z_real], dtype=np.int64)
        offsets = np.zeros(len(z_list) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(z) for z in z_list])
        return z_real, z_comp, offsets, np.concatenate(pos_list, axis=0).astype(np.float64)

    def fit(self, z_list, pos_list):
        self._z_real, self._z_comp, offsets, pos_flat = self._prepare(z_list, pos_list)
        self.max_diag, self.max_pair = _compute_max_bag_lengths(
            self._z_comp, len(z_list), offsets, len(self.elements)
        )
        del self._z_real, self._z_comp
        elems = self.elements
        n_elem = len(elems)
        self.bag_names_ = [f"diag_Z{e}" for e in elems] + [
            f"pair_Z{elems[a]}_Z{elems[b]}"
            for a in range(n_elem) for b in range(a, n_elem)
        ]
        self.feature_dim_ = int(self.max_diag.sum() + self.max_pair.sum())
        return self

    def transform(self, z_list, pos_list):
        elems = self.elements
        zmap = {z: i for i, z in enumerate(elems)}
        z_real = np.concatenate([np.asarray(z, dtype=np.int64) for z in z_list])
        if not all(int(v) in zmap for v in z_real):
            raise ValueError("Input contains element not seen in training fit")
        z_comp = np.array([zmap[int(v)] for v in z_real], dtype=np.int64)
        offsets = np.zeros(len(z_list) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([len(z) for z in z_list])
        pos_flat = np.concatenate(pos_list, axis=0).astype(np.float64)
        out, over = _extract_bob(
            z_real, z_comp, pos_flat, offsets, len(elems),
            self.max_diag, self.max_pair, self.feature_dim_
        )
        self.last_overflow_ = over
        return out, over

    def fit_transform(self, z_list, pos_list):
        self.fit(z_list, pos_list)
        return self.transform(z_list, pos_list)


def compute_atomrefs(z_list, y):
    elems = sorted({int(v) for arr in z_list for v in np.asarray(arr).tolist()})
    counts = np.zeros((len(y), len(elems)), dtype=np.float64)
    for i, z in enumerate(z_list):
        for v in np.asarray(z).tolist():
            counts[i, elems.index(int(v))] += 1
    coef, *_ = np.linalg.lstsq(counts, np.asarray(y, dtype=np.float64), rcond=None)
    return dict(zip(elems, coef.tolist()))


def predict_atomref(z_list, atomref):
    return np.array([sum(atomref[int(z)] for z in arr) for arr in z_list], dtype=np.float64)


class NystromLaplacianKRR:
    def __init__(self, sigma: float, reg_lambda: float, n_landmarks: int = 8000, seed: int = 20261228, eps: float = 1e-8):
        self.sigma = float(sigma)
        self.reg_lambda = float(reg_lambda)
        self.n_landmarks = int(n_landmarks)
        self.seed = int(seed)
        self.eps = float(eps)

    def fit(self, X, y_res):
        n = X.shape[0]
        m = min(self.n_landmarks, n)
        rng = np.random.default_rng(self.seed)
        land_idx = np.sort(rng.choice(n, size=m, replace=False))
        L = np.ascontiguousarray(X[land_idx], dtype=np.float64)
        self.landmarks_ = L
        C = laplacian_kernel(np.ascontiguousarray(X, dtype=np.float64), L, self.sigma)
        W = laplacian_kernel(L, L, self.sigma)
        G = C.T @ C
        G += (self.reg_lambda * n) * W
        G[np.diag_indices_from(G)] += self.eps
        b = C.T @ y_res
        self.beta_ = scipy.linalg.solve(G, b, assume_a="pos", overwrite_a=True)
        return self

    def predict(self, X, chunk_size: int = 4096) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)
        for s in range(0, X.shape[0], chunk_size):
            xc = np.ascontiguousarray(X[s:s + chunk_size], dtype=np.float64)
            out[s:s + len(xc)] = laplacian_kernel(xc, self.landmarks_, self.sigma) @ self.beta_
        return out


def bob_from_frozen(elements, max_diag, max_pair):
    t = BoBTransformer()
    t.elements = list(elements)
    t.max_diag = np.asarray(max_diag, dtype=np.int64)
    t.max_pair = np.asarray(max_pair, dtype=np.int64)
    n_elem = len(t.elements)
    t.bag_names_ = [f"diag_Z{e}" for e in t.elements] + [
        f"pair_Z{t.elements[a]}_Z{t.elements[b]}"
        for a in range(n_elem) for b in range(a, n_elem)
    ]
    t.feature_dim_ = int(t.max_diag.sum() + t.max_pair.sum())
    return t
