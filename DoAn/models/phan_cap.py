"""Gom cụm phân cấp tự viết (average linkage / UPGMA) bằng NumPy thuần."""

from __future__ import annotations

import numpy as np


def ma_tran_khoang_cach_euclid(X: np.ndarray) -> np.ndarray:
    """Tính ma trận khoảng cách Euclid đối xứng M x M từ M véc-tơ đầu vào."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X phải là ma trận 2D, nhận shape={X_arr.shape}")
    norm_sq = np.sum(X_arr * X_arr, axis=1, keepdims=True)
    d2 = np.maximum(norm_sq + norm_sq.T - 2.0 * (X_arr @ X_arr.T), 0.0)
    D = np.sqrt(d2)
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def gom_cum_phan_cap(D: np.ndarray) -> np.ndarray:
    """Gom cụm phân cấp theo liên kết trung bình (UPGMA), trả về linkage matrix (M-1, 4)."""
    D_arr = np.asarray(D, dtype=np.float64)
    if D_arr.ndim != 2 or D_arr.shape[0] != D_arr.shape[1]:
        raise ValueError(f"Ma trận khoảng cách D phải vuông, nhận shape={D_arr.shape}")
    m = D_arr.shape[0]
    if m < 2:
        raise ValueError("Cần ít nhất 2 phần tử để gom cụm phân cấp.")
    if not np.allclose(D_arr, D_arr.T, atol=1e-8):
        raise ValueError("Ma trận khoảng cách D phải đối xứng.")
    if np.any(D_arr < -1e-12):
        raise ValueError("Ma trận khoảng cách D không được chứa giá trị âm.")

    tong_nut = 2 * m - 1
    kc = np.full((tong_nut, tong_nut), np.inf, dtype=np.float64)
    kc[:m, :m] = np.maximum(0.5 * (D_arr + D_arr.T), 0.0)
    np.fill_diagonal(kc, np.inf)

    kich_thuoc = np.zeros(tong_nut, dtype=np.int64)
    kich_thuoc[:m] = 1
    dang_hoat_dong = list(range(m))
    lien_ket = np.zeros((m - 1, 4), dtype=np.float64)

    for buoc in range(m - 1):
        sub_kc = kc[np.ix_(dang_hoat_dong, dang_hoat_dong)]
        i_triu, j_triu = np.triu_indices(len(dang_hoat_dong), k=1)
        vi_tri_min = int(np.argmin(sub_kc[i_triu, j_triu]))
        idx_a = dang_hoat_dong[int(i_triu[vi_tri_min])]
        idx_b = dang_hoat_dong[int(j_triu[vi_tri_min])]
        if idx_a > idx_b:
            idx_a, idx_b = idx_b, idx_a

        d_min = float(kc[idx_a, idx_b])
        cum_moi = m + buoc
        kt_a = int(kich_thuoc[idx_a])
        kt_b = int(kich_thuoc[idx_b])
        kt_moi = kt_a + kt_b
        kich_thuoc[cum_moi] = kt_moi

        lien_ket[buoc, 0] = float(idx_a)
        lien_ket[buoc, 1] = float(idx_b)
        lien_ket[buoc, 2] = d_min
        lien_ket[buoc, 3] = float(kt_moi)

        con_lai = [c for c in dang_hoat_dong if c not in (idx_a, idx_b)]
        for c in con_lai:
            d_moi = (kt_a * kc[idx_a, c] + kt_b * kc[idx_b, c]) / float(kt_moi)
            kc[cum_moi, c] = d_moi
            kc[c, cum_moi] = d_moi

        con_lai.append(cum_moi)
        dang_hoat_dong = sorted(con_lai)

    return lien_ket
