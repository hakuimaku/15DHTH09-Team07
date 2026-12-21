"""Các baseline không giảm chiều và hàm bọc thư viện scikit-learn/scipy để đối chiếu."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from data.tien_xu_ly import nap_va_tien_xu_ly
from experiments.cau_hinh import DS_HAT_GIONG, HAT_GIONG, SO_LOP_THAM_CHIEU, THU_MUC_KET_QUA
from models.tam_lop import (
    BoPhanLopTamLop,
    tinh_accuracy,
    tinh_macro_f1,
    tinh_top_k_accuracy,
)


def baseline_ngau_nhien(
    y_val: np.ndarray,
    so_lop: int = SO_LOP_THAM_CHIEU,
    ds_hat_giong: list[int] | tuple[int, ...] = DS_HAT_GIONG,
) -> dict[str, object]:
    """Đoán ngẫu nhiên đều trong so_lop lớp qua danh sách hạt giống cố định."""
    ds_f1: list[float] = []
    ds_acc: list[float] = []
    ds_top3: list[float] = []
    n_mau = len(y_val)

    for seed in ds_hat_giong:
        rng = np.random.default_rng(int(seed))
        diem_ngau_nhien = rng.random((n_mau, so_lop), dtype=np.float64)
        y_pred = np.argmax(diem_ngau_nhien, axis=1)
        ds_f1.append(tinh_macro_f1(y_val, y_pred, so_lop=so_lop))
        ds_acc.append(tinh_accuracy(y_val, y_pred))
        ds_top3.append(tinh_top_k_accuracy(y_val, diem_ngau_nhien, k=3))

    return {
        "ten_baseline": "Doan ngau nhien deu (36 lop)",
        "macro_f1_mean": float(np.mean(ds_f1)),
        "macro_f1_std": float(np.std(ds_f1, ddof=1)) if len(ds_f1) > 1 else 0.0,
        "accuracy_mean": float(np.mean(ds_acc)),
        "accuracy_std": float(np.std(ds_acc, ddof=1)) if len(ds_acc) > 1 else 0.0,
        "top3_mean": float(np.mean(ds_top3)),
        "top3_std": float(np.std(ds_top3, ddof=1)) if len(ds_top3) > 1 else 0.0,
        "ghi_chu": f"{len(ds_hat_giong)}_hat_giong",
    }


def baseline_lop_dong_nhat(
    y_train: np.ndarray,
    y_val: np.ndarray,
    so_lop: int = SO_LOP_THAM_CHIEU,
) -> dict[str, object]:
    """Luôn dự đoán lớp đông nhất trên tập huấn luyện (tất định)."""
    dem_lop = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=so_lop)
    lop_dong_nhat = int(np.argmax(dem_lop))
    y_pred = np.full(len(y_val), lop_dong_nhat, dtype=np.int64)
    tan_suat = (dem_lop / float(len(y_train))).astype(np.float64)
    bang_diem = np.broadcast_to(tan_suat[None, :], (len(y_val), so_lop))

    return {
        "ten_baseline": "Doan lop dong nhat (train)",
        "macro_f1_mean": tinh_macro_f1(y_val, y_pred, so_lop=so_lop),
        "macro_f1_std": 0.0,
        "accuracy_mean": tinh_accuracy(y_val, y_pred),
        "accuracy_std": 0.0,
        "top3_mean": tinh_top_k_accuracy(y_val, bang_diem, k=3),
        "top3_std": 0.0,
        "ghi_chu": "tat_dinh",
    }


def baseline_tam_lop_pixel_tho(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    so_lop: int = SO_LOP_THAM_CHIEU,
) -> dict[str, object]:
    """Tâm lớp gần nhất trực tiếp trên 12.288 chiều điểm ảnh thô (không PCA, tất định)."""
    mo_hinh = BoPhanLopTamLop().fit(X_tr, y_tr)
    y_pred = mo_hinh.predict(X_val)
    d2 = mo_hinh.decision_distances(X_val)

    return {
        "ten_baseline": "Tam lop pixel tho (12288 chieu, khong PCA)",
        "macro_f1_mean": tinh_macro_f1(y_val, y_pred, so_lop=so_lop),
        "macro_f1_std": 0.0,
        "accuracy_mean": tinh_accuracy(y_val, y_pred),
        "accuracy_std": 0.0,
        "top3_mean": tinh_top_k_accuracy(y_val, d2, k=3, la_khoang_cach=True),
        "top3_std": 0.0,
        "ghi_chu": "tat_dinh",
    }


def doi_chieu_tam_lop_sklearn(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    """Bọc NearestCentroid của scikit-learn để đối chiếu."""
    return NearestCentroid().fit(X_tr, y_tr).predict(X_te)


def doi_chieu_knn_sklearn(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_neighbors: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Bọc KNeighborsClassifier của scikit-learn, trả về nhãn dự đoán và xác suất."""
    mo_hinh = KNeighborsClassifier(n_neighbors=n_neighbors).fit(X_tr, y_tr)
    return mo_hinh.predict(X_te), mo_hinh.predict_proba(X_te)


def doi_chieu_logistic_sklearn(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    random_state: int = HAT_GIONG,
    max_iter: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Bọc LogisticRegression đa lớp của scikit-learn, trả về nhãn và xác suất."""
    mo_hinh = LogisticRegression(random_state=random_state, max_iter=max_iter).fit(X_tr, y_tr)
    return mo_hinh.predict(X_te), mo_hinh.predict_proba(X_te)


def doi_chieu_pca_sklearn(
    X_tr: np.ndarray,
    X_te: np.ndarray | None = None,
    n_components: int | None = None,
    svd_solver: str = "full",
) -> tuple[PCA, np.ndarray, np.ndarray | None]:
    """Bọc PCA của scikit-learn để kiểm chứng đối chiếu."""
    pca = PCA(n_components=n_components, svd_solver=svd_solver)
    Z_tr = pca.fit_transform(X_tr)
    Z_te = pca.transform(X_te) if X_te is not None else None
    return pca, Z_tr, Z_te


def doi_chieu_phan_cap_scipy(D: np.ndarray) -> np.ndarray:
    """Bọc linkage(method='average') của SciPy để đối chiếu."""
    return linkage(squareform(D, checks=False), method="average")


def chay_danh_gia_baseline_khong_giam_chieu() -> list[dict[str, object]]:
    """Đánh giá 3 baseline không giảm chiều trên validation và xuất CSV."""
    X_tr, X_val, _, y_tr, y_val, _, ten_lop, _ = nap_va_tien_xu_ly(chuan_hoa="center", lam_phang=True)
    so_lop = len(ten_lop)

    ket_qua = [
        baseline_ngau_nhien(y_val, so_lop=so_lop, ds_hat_giong=DS_HAT_GIONG),
        baseline_lop_dong_nhat(y_tr, y_val, so_lop=so_lop),
        baseline_tam_lop_pixel_tho(X_tr, y_tr, X_val, y_val, so_lop=so_lop),
    ]

    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    duong_dan_csv = THU_MUC_KET_QUA / "baseline_khong_giam_chieu.csv"
    cot = [
        "ten_baseline",
        "macro_f1_mean",
        "macro_f1_std",
        "accuracy_mean",
        "accuracy_std",
        "top3_mean",
        "top3_std",
        "ghi_chu",
    ]
    with duong_dan_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cot)
        writer.writeheader()
        for dong in ket_qua:
            writer.writerow(
                {
                    "ten_baseline": dong["ten_baseline"],
                    "macro_f1_mean": f"{dong['macro_f1_mean']:.6f}",
                    "macro_f1_std": f"{dong['macro_f1_std']:.6f}",
                    "accuracy_mean": f"{dong['accuracy_mean']:.6f}",
                    "accuracy_std": f"{dong['accuracy_std']:.6f}",
                    "top3_mean": f"{dong['top3_mean']:.6f}",
                    "top3_std": f"{dong['top3_std']:.6f}",
                    "ghi_chu": dong["ghi_chu"],
                }
            )

    print("=== BASELINE KHÔNG GIẢM CHIỀU TRÊN TẬP VALIDATION ===")
    print(f"{'Baseline':<44} {'Macro-F1':>16} {'Accuracy':>16} {'Top-3':>16} {'Ghi chú':>12}")
    print("-" * 108)
    for dong in ket_qua:
        print(
            f"{dong['ten_baseline']:<44} "
            f"{dong['macro_f1_mean']:.4f} ± {dong['macro_f1_std']:.4f}   "
            f"{dong['accuracy_mean']:.4f} ± {dong['accuracy_std']:.4f}   "
            f"{dong['top3_mean']:.4f} ± {dong['top3_std']:.4f}   "
            f"{dong['ghi_chu']:>12}"
        )
    print(f"\nĐã lưu: {duong_dan_csv}")
    return ket_qua


if __name__ == "__main__":
    chay_danh_gia_baseline_khong_giam_chieu()
