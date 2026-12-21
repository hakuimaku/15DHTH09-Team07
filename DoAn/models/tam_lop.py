"""Bộ phân lớp tâm lớp gần nhất (Nearest Centroid) và độ đo đa lớp tự viết bằng NumPy."""

from __future__ import annotations

import numpy as np


class BoPhanLopTamLop:
    """Bộ phân lớp tâm lớp gần nhất theo khoảng cách Euclid tự viết bằng NumPy."""

    def __init__(self) -> None:
        self.classes_: np.ndarray | None = None
        self.centroids_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> BoPhanLopTamLop:
        """Tính tâm lớp cho từng nhãn tăng dần từ tập huấn luyện."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train)
        if X_arr.ndim != 2:
            raise ValueError(f"X_train phải là ma trận 2D, nhận shape={X_arr.shape}")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("y_train phải là véc-tơ 1D cùng số mẫu với X_train.")

        self.classes_ = np.unique(y_arr)
        tam = [X_arr[y_arr == lop].mean(axis=0) for lop in self.classes_]
        self.centroids_ = np.stack(tam, axis=0).astype(np.float64, copy=False)
        return self

    def decision_distances(self, X: np.ndarray) -> np.ndarray:
        """Tính ma trận bình phương khoảng cách Euclid tới từng tâm lớp."""
        if self.classes_ is None or self.centroids_ is None:
            raise RuntimeError("BoPhanLopTamLop chưa được gọi fit.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.centroids_.shape[1]:
            raise ValueError(
                f"Số chiều không khớp: kỳ vọng {self.centroids_.shape[1]}, nhận {X_arr.shape}"
            )
        norm_x = np.sum(X_arr * X_arr, axis=1, keepdims=True)
        norm_c = np.sum(self.centroids_ * self.centroids_, axis=1, keepdims=True).T
        binh_phuong_kc = norm_x + norm_c - 2.0 * (X_arr @ self.centroids_.T)
        return np.maximum(binh_phuong_kc, 0.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn có tâm lớp gần nhất."""
        d2 = self.decision_distances(X)
        assert self.classes_ is not None
        return self.classes_[np.argmin(d2, axis=1)]

    def predict_topk(self, X: np.ndarray, k: int = 3) -> np.ndarray:
        """Trả về k nhãn có tâm lớp gần nhất theo thứ tự khoảng cách tăng dần."""
        d2 = self.decision_distances(X)
        assert self.classes_ is not None
        if not (1 <= k <= len(self.classes_)):
            raise ValueError(f"k phải nằm trong [1, {len(self.classes_)}], nhận k={k}")
        chi_so_top = np.argsort(d2, axis=1, kind="mergesort")[:, :k]
        return self.classes_[chi_so_top]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Ước lượng phân phối xác suất softmax từ khoảng cách Euclid chuẩn hóa theo mẫu."""
        d = np.sqrt(self.decision_distances(X))
        scale = np.maximum(d.std(axis=1, keepdims=True), 1e-8)
        logits = -(d - d.min(axis=1, keepdims=True)) / scale
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def tam_lop_gan_nhat(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Huấn luyện và dự đoán nhanh bằng phân lớp tâm lớp gần nhất."""
    return BoPhanLopTamLop().fit(Xtr, ytr).predict(Xte)


def tinh_f1_theo_lop(y_true: np.ndarray, y_pred: np.ndarray, so_lop: int = 36) -> np.ndarray:
    """Tính điểm F1 cho từng lớp từ 0 đến so_lop - 1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    f1 = np.zeros(so_lop, dtype=np.float64)
    for lop in range(so_lop):
        true_c = yt == lop
        pred_c = yp == lop
        tp = int(np.sum(true_c & pred_c))
        fp = int(np.sum((~true_c) & pred_c))
        fn = int(np.sum(true_c & (~pred_c)))
        mau = 2 * tp + fp + fn
        f1[lop] = (2.0 * tp / mau) if mau > 0 else 0.0
    return f1


def tinh_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, so_lop: int = 36) -> float:
    """Tính trung bình cộng không trọng số của F1 trên so_lop lớp."""
    return float(tinh_f1_theo_lop(y_true, y_pred, so_lop=so_lop).mean())


def tinh_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tính tỷ lệ phân lớp đúng."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    return float(np.mean(yt == yp))


def tinh_top_k_accuracy(
    y_true: np.ndarray,
    bang_diem: np.ndarray,
    k: int = 3,
    la_khoang_cach: bool = False,
) -> float:
    """Tính tỷ lệ nhãn đúng rơi vào k dự đoán đứng đầu theo bảng điểm hoặc khoảng cách."""
    yt = np.asarray(y_true, dtype=np.int64)
    diem = np.asarray(bang_diem, dtype=np.float64)
    if diem.ndim != 2 or diem.shape[0] != yt.shape[0]:
        raise ValueError("Kích thước bang_diem không khớp y_true.")
    if not (1 <= k <= diem.shape[1]):
        raise ValueError(f"k phải nằm trong [1, {diem.shape[1]}], nhận k={k}")
    diem_sx = -diem if la_khoang_cach else diem
    top_k = np.argsort(-diem_sx, axis=1, kind="mergesort")[:, :k]
    return float(np.any(top_k == yt[:, None], axis=1).mean())
