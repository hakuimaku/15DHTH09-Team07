"""Giảm chiều dữ liệu PCA tự viết qua SVD trên float32 bằng NumPy."""

from __future__ import annotations

import numpy as np


class PCATuViet:
    """Phân tích thành phần chính (PCA) tự viết qua phân rã giá trị kỳ dị SVD."""

    def __init__(self, so_chieu: int | None = None, dtype: np.dtype | type | str = np.float32) -> None:
        if so_chieu is not None and int(so_chieu) < 1:
            raise ValueError(f"so_chieu phải >= 1 hoặc None, nhận {so_chieu}")
        self.so_chieu = int(so_chieu) if so_chieu is not None else None
        self.dtype = np.dtype(dtype)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.cumulative_variance_ratio_: np.ndarray | None = None
        self.n_samples_: int = 0
        self.n_features_: int = 0

    def fit(self, X_train: np.ndarray) -> PCATuViet:
        """Học trung bình và không gian thành phần chính chỉ từ X_train."""
        X_arr = np.asarray(X_train, dtype=self.dtype)
        if X_arr.ndim != 2:
            raise ValueError(f"X_train phải là ma trận 2D, nhận shape={X_arr.shape}")
        n, p = X_arr.shape
        rank_toi_da = min(n, p)
        if self.so_chieu is not None and self.so_chieu > rank_toi_da:
            raise ValueError(
                f"so_chieu={self.so_chieu} vượt quá min(n_samples, n_features)={rank_toi_da}"
            )

        self.n_samples_ = n
        self.n_features_ = p
        self.mean_ = np.mean(X_arr, axis=0, dtype=np.float64).astype(self.dtype)
        X_c = (X_arr - self.mean_).astype(self.dtype, copy=False)

        _, S, Vt = np.linalg.svd(X_c, full_matrices=False)

        ev_all = (S.astype(np.float64) ** 2) / float(max(n - 1, 1))
        tong_pv = float(ev_all.sum())
        evr_all = (ev_all / tong_pv) if tong_pv > 0.0 else np.zeros_like(ev_all)

        k_luu = rank_toi_da if self.so_chieu is None else self.so_chieu
        self.components_ = Vt[:k_luu].astype(self.dtype, copy=False)
        self.singular_values_ = S[:k_luu].astype(self.dtype, copy=False)
        self.explained_variance_ = ev_all[:k_luu].astype(self.dtype)
        self.explained_variance_ratio_ = evr_all[:k_luu].astype(self.dtype)
        self.cumulative_variance_ratio_ = np.cumsum(evr_all[:k_luu]).astype(self.dtype)
        return self

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        """Chiếu dữ liệu X xuống k thành phần chính đầu tiên."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCATuViet chưa được gọi fit.")
        X_arr = np.asarray(X, dtype=self.dtype)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_:
            raise ValueError(
                f"Số chiều không khớp: kỳ vọng {self.n_features_}, nhận shape={X_arr.shape}"
            )
        k_toi_da = self.components_.shape[0]
        k_dung = k_toi_da if k is None else int(k)
        if not (1 <= k_dung <= k_toi_da):
            raise ValueError(f"k phải thuộc [1, {k_toi_da}], nhận k={k_dung}")
        return ((X_arr - self.mean_) @ self.components_[:k_dung].T).astype(self.dtype, copy=False)

    def fit_transform(self, X_train: np.ndarray, k: int | None = None) -> np.ndarray:
        """Khớp trên X_train và trả về tọa độ chiếu."""
        return self.fit(X_train).transform(X_train, k=k)

    def inverse_transform(self, Z: np.ndarray, k: int | None = None) -> np.ndarray:
        """Dựng lại dữ liệu về không gian gốc từ tọa độ Z."""
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCATuViet chưa được gọi fit.")
        Z_arr = np.asarray(Z, dtype=self.dtype)
        if Z_arr.ndim != 2:
            raise ValueError(f"Z phải là ma trận 2D, nhận shape={Z_arr.shape}")
        k_dung = Z_arr.shape[1] if k is None else int(k)
        if k_dung != Z_arr.shape[1]:
            raise ValueError(f"Tham số k={k_dung} không khớp số cột của Z ({Z_arr.shape[1]}).")
        if not (1 <= k_dung <= self.components_.shape[0]):
            raise ValueError(f"Số chiều Z={k_dung} vượt quá số thành phần đã lưu ({self.components_.shape[0]}).")
        return (Z_arr @ self.components_[:k_dung] + self.mean_).astype(self.dtype, copy=False)
