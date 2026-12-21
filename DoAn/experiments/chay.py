"""Điều phối chạy thực nghiệm chính B6 (và mở rộng B7/B8) cho đồ án DA-07."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from scipy.stats import binomtest, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from data.dac_trung import trich_bieu_do_mau_tap
from data.nap import _chuyen_sang_rgb, _thu_nho_anh
from data.tien_xu_ly import nap_du_lieu_cache, nap_va_tien_xu_ly
from experiments.cau_hinh import (
    CACH_THU_NHO,
    DS_HAT_GIONG,
    DS_HE_MAU,
    DS_K,
    DS_KICH_THUOC_KHAO_SAT,
    DS_SO_KHOANG,
    HAT_GIONG,
    HE_MAU_MAC_DINH,
    KDL_FLOAT,
    KICH_THUOC_ANH,
    SO_KHOANG_MAC_DINH,
    THU_MUC_DU_LIEU,
    THU_MUC_DU_LIEU_THO,
    THU_MUC_KET_QUA,
)
from models.doi_chieu import chay_danh_gia_baseline_khong_giam_chieu
from models.giam_chieu import PCATuViet
from models.mo_rong_phan_tang import (
    BoPhanLopTheoTang,
    tao_anh_xa_cay_nhan,
    tinh_goc_chinh_khong_gian_con,
    tinh_loi_phan_cap,
)
from models.phan_cap import gom_cum_phan_cap, ma_tran_khoang_cach_euclid
from models.tam_lop import (
    BoPhanLopTamLop,
    tinh_accuracy,
    tinh_f1_theo_lop,
    tinh_macro_f1,
    tinh_top_k_accuracy,
)

DUONG_DAN_CACHE_64 = THU_MUC_DU_LIEU / f"cache_{KICH_THUOC_ANH}.npz"


def _nap_bo_dem_64() -> dict[str, np.ndarray]:
    """Nạp bộ đệm ảnh 64×64 đã làm sạch; tự chạy nạp dữ liệu nếu chưa tồn tại cache."""
    if not DUONG_DAN_CACHE_64.exists():
        from data.nap import chay_nap_du_lieu

        chay_nap_du_lieu()
    return nap_du_lieu_cache(DUONG_DAN_CACHE_64)


def _danh_gia_bo_phan_lop(
    ten_mo_hinh: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    so_lop: int,
) -> tuple[dict[str, object], np.ndarray]:
    t0 = time.perf_counter()

    if ten_mo_hinh == "tam_lop_tu_viet":
        mo_hinh = BoPhanLopTamLop().fit(X_tr, y_tr)
        y_pred = mo_hinh.predict(X_val)
        d2 = mo_hinh.decision_distances(X_val)
        f1_lop = tinh_f1_theo_lop(y_val, y_pred, so_lop=so_lop)
        thoi_gian = time.perf_counter() - t0
        return (
            {
                "macro_f1_mean": float(f1_lop.mean()),
                "macro_f1_std": 0.0,
                "accuracy_mean": tinh_accuracy(y_val, y_pred),
                "accuracy_std": 0.0,
                "top3_mean": tinh_top_k_accuracy(y_val, d2, k=3, la_khoang_cach=True),
                "top3_std": 0.0,
                "thoi_gian_giay": thoi_gian,
                "ghi_chu": "tat_dinh",
            },
            f1_lop,
        )

    if ten_mo_hinh == "knn_sklearn":
        knn = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
        y_pred = knn.predict(X_val)
        proba = knn.predict_proba(X_val)
        f1_lop = tinh_f1_theo_lop(y_val, y_pred, so_lop=so_lop)
        thoi_gian = time.perf_counter() - t0
        return (
            {
                "macro_f1_mean": float(f1_lop.mean()),
                "macro_f1_std": 0.0,
                "accuracy_mean": tinh_accuracy(y_val, y_pred),
                "accuracy_std": 0.0,
                "top3_mean": tinh_top_k_accuracy(y_val, proba, k=3),
                "top3_std": 0.0,
                "thoi_gian_giay": thoi_gian,
                "ghi_chu": "tat_dinh_k5",
            },
            f1_lop,
        )

    if ten_mo_hinh == "logreg_sklearn":
        lr = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=HAT_GIONG).fit(X_tr, y_tr)
        y_pred = lr.predict(X_val)
        proba = lr.predict_proba(X_val)
        f1_lop = tinh_f1_theo_lop(y_val, y_pred, so_lop=so_lop)
        thoi_gian = time.perf_counter() - t0
        return (
            {
                "macro_f1_mean": float(f1_lop.mean()),
                "macro_f1_std": 0.0,
                "accuracy_mean": tinh_accuracy(y_val, y_pred),
                "accuracy_std": 0.0,
                "top3_mean": tinh_top_k_accuracy(y_val, proba, k=3),
                "top3_std": 0.0,
                "thoi_gian_giay": thoi_gian,
                "ghi_chu": "5_hat_giong_lbfgs_tat_dinh",
            },
            f1_lop,
        )

    raise ValueError(f"Chưa hỗ trợ mô hình: {ten_mo_hinh}")


def chay_khao_sat_bieu_do_mau(
    X_tr_4d: np.ndarray,
    y_tr: np.ndarray,
    X_val_4d: np.ndarray,
    y_val: np.ndarray,
    so_lop: int,
) -> Path:
    """Khảo sát cấu hình hệ màu (RGB/HSV) và số khoang B trên tập validation."""
    dong_ket_qua: list[dict[str, object]] = []
    for he in DS_HE_MAU:
        for B in DS_SO_KHOANG:
            t0 = time.perf_counter()
            H_tr = trich_bieu_do_mau_tap(X_tr_4d, B=B, he=he)
            H_val = trich_bieu_do_mau_tap(X_val_4d, B=B, he=he)
            tg_trich = time.perf_counter() - t0

            mh_tho = BoPhanLopTamLop().fit(H_tr, y_tr)
            y_pred_tho = mh_tho.predict(H_val)
            d2_tho = mh_tho.decision_distances(H_val)
            dong_ket_qua.append(
                {
                    "he_mau": he,
                    "so_khoang_B": B,
                    "so_chieu_goc": 3 * B,
                    "che_do": "khong_pca",
                    "k_pca": "N/A",
                    "phuong_sai_tich_luy": "1.000000",
                    "macro_f1": f"{tinh_macro_f1(y_val, y_pred_tho, so_lop=so_lop):.6f}",
                    "accuracy": f"{tinh_accuracy(y_val, y_pred_tho):.6f}",
                    "top3_accuracy": f"{tinh_top_k_accuracy(y_val, d2_tho, k=3, la_khoang_cach=True):.6f}",
                    "thoi_gian_giay": f"{(time.perf_counter() - t0):.4f}",
                }
            )

            k_pca = min(20, 3 * B - 3)
            t1 = time.perf_counter()
            pca_m = PCATuViet(so_chieu=k_pca).fit(H_tr)
            Z_tr = pca_m.transform(H_tr)
            Z_val = pca_m.transform(H_val)
            mh_pca = BoPhanLopTamLop().fit(Z_tr, y_tr)
            y_pred_pca = mh_pca.predict(Z_val)
            d2_pca = mh_pca.decision_distances(Z_val)
            pv_tich_luy = float(pca_m.cumulative_variance_ratio_[-1]) if pca_m.cumulative_variance_ratio_ is not None else 0.0
            dong_ket_qua.append(
                {
                    "he_mau": he,
                    "so_khoang_B": B,
                    "so_chieu_goc": 3 * B,
                    "che_do": "pca",
                    "k_pca": k_pca,
                    "phuong_sai_tich_luy": f"{pv_tich_luy:.6f}",
                    "macro_f1": f"{tinh_macro_f1(y_val, y_pred_pca, so_lop=so_lop):.6f}",
                    "accuracy": f"{tinh_accuracy(y_val, y_pred_pca):.6f}",
                    "top3_accuracy": f"{tinh_top_k_accuracy(y_val, d2_pca, k=3, la_khoang_cach=True):.6f}",
                    "thoi_gian_giay": f"{(tg_trich + time.perf_counter() - t1):.4f}",
                }
            )

    duong_dan = THU_MUC_KET_QUA / "khao_sat_bieu_do_mau.csv"
    cot = [
        "he_mau",
        "so_khoang_B",
        "so_chieu_goc",
        "che_do",
        "k_pca",
        "phuong_sai_tich_luy",
        "macro_f1",
        "accuracy",
        "top3_accuracy",
        "thoi_gian_giay",
    ]
    with duong_dan.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cot)
        writer.writeheader()
        writer.writerows(dong_ket_qua)
    return duong_dan


def chay_hai_nhanh_b6() -> dict[str, Path]:
    """Thực thi đầy đủ Bước B6 trên train/validation (không chạm tập test)."""
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)

    cache = _nap_bo_dem_64()
    X_tr_4d, X_val_4d = cache["X_train"], cache["X_val"]
    X_tr_px, X_val_px, _, y_tr, y_val, _, ten_lop, _ = nap_va_tien_xu_ly(chuan_hoa="none", lam_phang=True)
    so_lop = len(ten_lop)

    duong_dan_mau = chay_khao_sat_bieu_do_mau(X_tr_4d, y_tr, X_val_4d, y_val, so_lop)

    t0_px = time.perf_counter()
    pca_px = PCATuViet().fit(X_tr_px)
    tg_svd_px = time.perf_counter() - t0_px

    t0_mau = time.perf_counter()
    H_tr = trich_bieu_do_mau_tap(X_tr_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
    H_val = trich_bieu_do_mau_tap(X_val_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
    pca_mau = PCATuViet().fit(H_tr)
    tg_svd_mau = time.perf_counter() - t0_mau

    k_tran_mau = 3 * SO_KHOANG_MAC_DINH - 3
    ds_k_mau_hop_le = [k for k in DS_K if k <= k_tran_mau] + ([k_tran_mau] if k_tran_mau not in DS_K else [])
    cac_mo_hinh = ("tam_lop_tu_viet", "knn_sklearn", "logreg_sklearn")

    dong_hai_nhanh: list[dict[str, object]] = []
    dong_f1_lop: list[dict[str, object]] = []

    def _ghi_f1_lop(nhanh: str, mo_hinh: str, k_val: int, f1_vec: np.ndarray) -> None:
        for idx_lop, ten in enumerate(ten_lop):
            dong_f1_lop.append(
                {
                    "nhanh": nhanh,
                    "mo_hinh": mo_hinh,
                    "k": k_val,
                    "lop": ten,
                    "f1": f"{float(f1_vec[idx_lop]):.6f}",
                }
            )

    def _them_ket_qua(
        nhanh: str,
        mo_hinh: str,
        k_val: int,
        k_mau_val: int | str,
        pv_tl: float,
        kq: dict[str, object],
        ghi_chu_them: str = "",
    ) -> None:
        ghi_chu = str(kq["ghi_chu"]) if not ghi_chu_them else f"{kq['ghi_chu']}|{ghi_chu_them}"
        dong_hai_nhanh.append(
            {
                "nhanh": nhanh,
                "mo_hinh": mo_hinh,
                "k": k_val,
                "k_mau": k_mau_val,
                "phuong_sai_tich_luy": f"{pv_tl:.6f}",
                "macro_f1_mean": f"{kq['macro_f1_mean']:.6f}",
                "macro_f1_std": f"{kq['macro_f1_std']:.6f}",
                "accuracy_mean": f"{kq['accuracy_mean']:.6f}",
                "accuracy_std": f"{kq['accuracy_std']:.6f}",
                "top3_mean": f"{kq['top3_mean']:.6f}",
                "top3_std": f"{kq['top3_std']:.6f}",
                "thoi_gian_giay": f"{kq['thoi_gian_giay']:.4f}",
                "ghi_chu": ghi_chu,
            }
        )

    assert pca_px.cumulative_variance_ratio_ is not None
    assert pca_mau.cumulative_variance_ratio_ is not None
    assert pca_px.explained_variance_ is not None
    assert pca_mau.explained_variance_ is not None

    for k in DS_K:
        Z_tr_px = pca_px.transform(X_tr_px, k=k)
        Z_val_px = pca_px.transform(X_val_px, k=k)
        pv_px = float(pca_px.cumulative_variance_ratio_[k - 1])
        for mh in cac_mo_hinh:
            kq, f1_vec = _danh_gia_bo_phan_lop(mh, Z_tr_px, y_tr, Z_val_px, y_val, so_lop)
            _them_ket_qua("pixel", mh, k, "N/A", pv_px, kq)
            _ghi_f1_lop("pixel", mh, k, f1_vec)

    for k in ds_k_mau_hop_le:
        Z_tr_m = pca_mau.transform(H_tr, k=k)
        Z_val_m = pca_mau.transform(H_val, k=k)
        pv_m = float(pca_mau.cumulative_variance_ratio_[k - 1])
        ghi_chu_them = "tran_hang_3B-3" if k == k_tran_mau else ""
        for mh in cac_mo_hinh:
            kq, f1_vec = _danh_gia_bo_phan_lop(mh, Z_tr_m, y_tr, Z_val_m, y_val, so_lop)
            _them_ket_qua("bieu_do_mau", mh, k, k, pv_m, kq, ghi_chu_them=ghi_chu_them)
            _ghi_f1_lop("bieu_do_mau", mh, k, f1_vec)

    for k_vuot in [k for k in DS_K if k > k_tran_mau]:
        for mh in cac_mo_hinh:
            dong_hai_nhanh.append(
                {
                    "nhanh": "bieu_do_mau",
                    "mo_hinh": mh,
                    "k": k_vuot,
                    "k_mau": "N/A",
                    "phuong_sai_tich_luy": "N/A",
                    "macro_f1_mean": "N/A",
                    "macro_f1_std": "N/A",
                    "accuracy_mean": "N/A",
                    "accuracy_std": "N/A",
                    "top3_mean": "N/A",
                    "top3_std": "N/A",
                    "thoi_gian_giay": "N/A",
                    "ghi_chu": f"vuot_so_chieu_3B={3 * SO_KHOANG_MAC_DINH}_hang_{k_tran_mau}",
                }
            )

    for k in DS_K:
        k_m = min(k, k_tran_mau)
        Z_tr_px = pca_px.transform(X_tr_px, k=k)
        Z_val_px = pca_px.transform(X_val_px, k=k)
        Z_tr_m = pca_mau.transform(H_tr, k=k_m)
        Z_val_m = pca_mau.transform(H_val, k=k_m)

        # Chỉ dùng tổng phương sai giải thích trên train để cân bằng thang đo trước khi ghép hai không gian.
        scale_px = float(np.sqrt(np.maximum(np.sum(pca_px.explained_variance_[:k]), 1e-12)))
        scale_m = float(np.sqrt(np.maximum(np.sum(pca_mau.explained_variance_[:k_m]), 1e-12)))

        Z_tr_ghep_ch = np.hstack([Z_tr_px / scale_px, Z_tr_m / scale_m])
        Z_val_ghep_ch = np.hstack([Z_val_px / scale_px, Z_val_m / scale_m])
        Z_tr_ghep_tho = np.hstack([Z_tr_px, Z_tr_m])
        Z_val_ghep_tho = np.hstack([Z_val_px, Z_val_m])

        pv_px = float(pca_px.cumulative_variance_ratio_[k - 1])
        pv_m = float(pca_mau.cumulative_variance_ratio_[k_m - 1])
        pv_tb = 0.5 * (pv_px + pv_m)

        for mh in cac_mo_hinh:
            kq_ch, f1_ch = _danh_gia_bo_phan_lop(mh, Z_tr_ghep_ch, y_tr, Z_val_ghep_ch, y_val, so_lop)
            _them_ket_qua("ghep_chuan_hoa", mh, k, k_m, pv_tb, kq_ch)
            _ghi_f1_lop("ghep_chuan_hoa", mh, k, f1_ch)

            kq_tho, f1_tho = _danh_gia_bo_phan_lop(mh, Z_tr_ghep_tho, y_tr, Z_val_ghep_tho, y_val, so_lop)
            _them_ket_qua("ghep_tho", mh, k, k_m, pv_tb, kq_tho)
            _ghi_f1_lop("ghep_tho", mh, k, f1_tho)

    duong_dan_hn = THU_MUC_KET_QUA / "hai_nhanh.csv"
    cot_hn = [
        "nhanh",
        "mo_hinh",
        "k",
        "k_mau",
        "phuong_sai_tich_luy",
        "macro_f1_mean",
        "macro_f1_std",
        "accuracy_mean",
        "accuracy_std",
        "top3_mean",
        "top3_std",
        "thoi_gian_giay",
        "ghi_chu",
    ]
    with duong_dan_hn.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cot_hn)
        writer.writeheader()
        writer.writerows(dong_hai_nhanh)

    duong_dan_f1 = THU_MUC_KET_QUA / "f1_theo_lop.csv"
    with duong_dan_f1.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["nhanh", "mo_hinh", "k", "lop", "f1"])
        writer.writeheader()
        writer.writerows(dong_f1_lop)

    assert pca_px.mean_ is not None and pca_px.components_ is not None
    assert pca_mau.mean_ is not None and pca_mau.components_ is not None
    duong_dan_npz = THU_MUC_KET_QUA / "pca_thanh_phan.npz"
    np.savez(
        duong_dan_npz,
        anh_trung_binh=pca_px.mean_.reshape(KICH_THUOC_ANH, KICH_THUOC_ANH, 3),
        pc_pixel_16=pca_px.components_[:16].reshape(16, KICH_THUOC_ANH, KICH_THUOC_ANH, 3),
        pc_mau_16=pca_mau.components_[:16],
        mean_mau=pca_mau.mean_,
        evr_pixel=pca_px.explained_variance_ratio_,
        cum_var_pixel=pca_px.cumulative_variance_ratio_,
        evr_mau=pca_mau.explained_variance_ratio_,
        cum_var_mau=pca_mau.cumulative_variance_ratio_,
        ten_lop=np.array(ten_lop),
        tg_svd_pixel=np.float64(tg_svd_px),
        tg_svd_mau=np.float64(tg_svd_mau),
    )

    print("=== HOÀN TẤT BƯỚC B6 (--hai-nhanh) ===")
    print(f"SVD Pixel (2025x12288): {tg_svd_px:.3f}s | SVD Mau HSV B={SO_KHOANG_MAC_DINH} (2025x{3*SO_KHOANG_MAC_DINH}): {tg_svd_mau:.3f}s")
    print(f"Đã ghi: {duong_dan_mau}")
    print(f"Đã ghi: {duong_dan_hn} ({len(dong_hai_nhanh)} dòng)")
    print(f"Đã ghi: {duong_dan_f1} ({len(dong_f1_lop)} dòng)")
    print(f"Đã ghi: {duong_dan_npz}")

    return {
        "khao_sat_mau": duong_dan_mau,
        "hai_nhanh": duong_dan_hn,
        "f1_theo_lop": duong_dan_f1,
        "pca_thanh_phan": duong_dan_npz,
    }


def _doc_k_toi_uu_tu_val() -> dict[tuple[str, str], tuple[int, int, float]]:
    duong_dan = THU_MUC_KET_QUA / "hai_nhanh.csv"
    if not duong_dan.is_file():
        raise FileNotFoundError(f"Chưa có {duong_dan}. Hãy chạy --hai-nhanh trước.")
    tot_nhat: dict[tuple[str, str], tuple[int, int, float]] = {}
    with duong_dan.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["macro_f1_mean"] == "N/A":
                continue
            khoa = (row["nhanh"], row["mo_hinh"])
            f1 = float(row["macro_f1_mean"])
            k_val = int(row["k"])
            k_mau = int(row["k_mau"]) if row["k_mau"] != "N/A" else 0
            if khoa not in tot_nhat or f1 > tot_nhat[khoa][2]:
                tot_nhat[khoa] = (k_val, k_mau, f1)
    return tot_nhat


def _nap_hoac_tao_cache_kich_thuoc(kich_thuoc: int, cache_goc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if kich_thuoc == KICH_THUOC_ANH:
        return cache_goc
    duong_dan = THU_MUC_DU_LIEU / f"cache_{kich_thuoc}.npz"
    if duong_dan.is_file():
        with np.load(duong_dan) as npz:
            return {k: npz[k] for k in npz.files}

    def _tai_tap(ds_duong_dan: np.ndarray) -> np.ndarray:
        ket_qua: list[np.ndarray] = []
        for rel in ds_duong_dan:
            tep = THU_MUC_DU_LIEU_THO / str(rel)
            with Image.open(tep) as im:
                im.load()
                anh_rgb = _chuyen_sang_rgb(im)
                ket_qua.append(_thu_nho_anh(anh_rgb, kich_thuoc, CACH_THU_NHO, KDL_FLOAT))
        return np.stack(ket_qua, axis=0).astype(KDL_FLOAT, copy=False)

    X_tr = _tai_tap(cache_goc["paths_train"])
    X_val = _tai_tap(cache_goc["paths_val"])
    X_te = _tai_tap(cache_goc["paths_test"])
    np.savez(
        duong_dan,
        X_train=X_tr,
        X_val=X_val,
        X_test=X_te,
        y_train=cache_goc["y_train"],
        y_val=cache_goc["y_val"],
        y_test=cache_goc["y_test"],
        ten_lop=cache_goc["ten_lop"],
        kich_thuoc_anh=np.int32(kich_thuoc),
    )
    return {
        "X_train": X_tr,
        "X_val": X_val,
        "X_test": X_te,
        "y_train": cache_goc["y_train"],
        "y_val": cache_goc["y_val"],
        "y_test": cache_goc["y_test"],
        "ten_lop": cache_goc["ten_lop"],
    }


def _du_doan_va_diem(
    mo_hinh: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    t0 = time.perf_counter()
    if mo_hinh == "tam_lop_tu_viet":
        mh = BoPhanLopTamLop().fit(X_tr, y_tr)
        y_pred = mh.predict(X_eval)
        d2 = mh.decision_distances(X_eval)
        return y_pred, d2, True, time.perf_counter() - t0
    if mo_hinh == "knn_sklearn":
        knn = KNeighborsClassifier(n_neighbors=5).fit(X_tr, y_tr)
        return knn.predict(X_eval), knn.predict_proba(X_eval), False, time.perf_counter() - t0
    if mo_hinh == "logreg_sklearn":
        lr = LogisticRegression(max_iter=1000, random_state=HAT_GIONG).fit(X_tr, y_tr)
        return lr.predict(X_eval), lr.predict_proba(X_eval), False, time.perf_counter() - t0
    raise ValueError(f"Mô hình không hợp lệ: {mo_hinh}")


def _liet_ke_cap_la_gop_som(Z: np.ndarray, ten_lop: list[str], top_n: int = 10) -> list[tuple[str, str, float]]:
    so_lop = len(ten_lop)
    ket_qua: list[tuple[str, str, float]] = []
    for row in Z:
        i, j, d = int(row[0]), int(row[1]), float(row[2])
        if i < so_lop and j < so_lop:
            ket_qua.append((ten_lop[i], ten_lop[j], d))
            if len(ket_qua) >= top_n:
                break
    return ket_qua


def chay_phan_tich_b7() -> dict[str, Path]:
    """Thực thi Bước B7: cây 36 lớp, phân tích lớp & kiểm định, khảo sát kích thước và test 1 lần."""
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    tot_nhat = _doc_k_toi_uu_tu_val()

    cache_64 = _nap_bo_dem_64()
    X_tr_4d = cache_64["X_train"]
    X_val_4d = cache_64["X_val"]
    X_te_4d = cache_64["X_test"]
    y_tr = cache_64["y_train"].astype(np.int64, copy=False)
    y_val = cache_64["y_val"].astype(np.int64, copy=False)
    y_te = cache_64["y_test"].astype(np.int64, copy=False)
    ten_lop = [str(x) for x in cache_64["ten_lop"]]
    so_lop = len(ten_lop)

    X_tr_px = X_tr_4d.reshape(X_tr_4d.shape[0], -1).astype(KDL_FLOAT, copy=False)
    X_val_px = X_val_4d.reshape(X_val_4d.shape[0], -1).astype(KDL_FLOAT, copy=False)
    X_te_px = X_te_4d.reshape(X_te_4d.shape[0], -1).astype(KDL_FLOAT, copy=False)

    H_tr = trich_bieu_do_mau_tap(X_tr_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
    H_val = trich_bieu_do_mau_tap(X_val_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
    H_te = trich_bieu_do_mau_tap(X_te_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)

    pca_px = PCATuViet().fit(X_tr_px)
    pca_mau = PCATuViet().fit(H_tr)
    assert pca_px.explained_variance_ is not None and pca_mau.explained_variance_ is not None

    # (a) Cây phân cấp 36 tâm lớp ở mốc k tối ưu trên validation
    k_px_tam = tot_nhat[("pixel", "tam_lop_tu_viet")][0]
    k_mau_tam = tot_nhat[("bieu_do_mau", "tam_lop_tu_viet")][0]
    k_ghep_tam = tot_nhat[("ghep_chuan_hoa", "tam_lop_tu_viet")][0]

    tam_px = BoPhanLopTamLop().fit(pca_px.transform(X_tr_px, k=k_px_tam), y_tr).centroids_
    tam_mau = BoPhanLopTamLop().fit(pca_mau.transform(H_tr, k=k_mau_tam), y_tr).centroids_
    assert tam_px is not None and tam_mau is not None
    D_px = ma_tran_khoang_cach_euclid(tam_px)
    Z_px_cay = gom_cum_phan_cap(D_px)
    D_mau = ma_tran_khoang_cach_euclid(tam_mau)
    Z_mau_cay = gom_cum_phan_cap(D_mau)

    duong_dan_cay = THU_MUC_KET_QUA / "cay_phan_cap_36_lop.npz"
    np.savez(
        duong_dan_cay,
        D_pixel=D_px,
        Z_pixel=Z_px_cay,
        k_pixel_toi_uu=np.int32(k_px_tam),
        D_color=D_mau,
        Z_color=Z_mau_cay,
        k_color_toi_uu=np.int32(k_mau_tam),
        ten_lop=np.array(ten_lop),
    )

    # (b) So sánh F1 từng lớp từ f1_theo_lop.csv
    f1_map: dict[tuple[str, str, int, str], float] = {}
    with (THU_MUC_KET_QUA / "f1_theo_lop.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            f1_map[(row["nhanh"], row["mo_hinh"], int(row["k"]), row["lop"])] = float(row["f1"])

    dem_val = np.bincount(y_val, minlength=so_lop)
    dong_ss_lop: list[dict[str, object]] = []
    for idx_lop, ten in enumerate(ten_lop):
        f1_p = f1_map[("pixel", "tam_lop_tu_viet", k_px_tam, ten)]
        f1_c = f1_map[("bieu_do_mau", "tam_lop_tu_viet", k_mau_tam, ten)]
        f1_g = f1_map[("ghep_chuan_hoa", "tam_lop_tu_viet", k_ghep_tam, ten)]
        delta = f1_c - f1_p
        thang = "bieu_do_mau" if delta > 1e-9 else ("pixel" if delta < -1e-9 else "hoa")
        dong_ss_lop.append(
            {
                "lop": ten,
                "so_mau_val": int(dem_val[idx_lop]),
                "f1_pixel": f1_p,
                "f1_color": f1_c,
                "f1_ghep": f1_g,
                "delta_color_tru_pixel": delta,
                "nhanh_thang": thang,
            }
        )
    dong_ss_lop.sort(key=lambda r: float(r["delta_color_tru_pixel"]), reverse=True)
    duong_dan_ss_lop = THU_MUC_KET_QUA / "so_sanh_f1_theo_lop.csv"
    with duong_dan_ss_lop.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["lop", "so_mau_val", "f1_pixel", "f1_color", "f1_ghep", "delta_color_tru_pixel", "nhanh_thang"],
        )
        writer.writeheader()
        for r in dong_ss_lop:
            writer.writerow(
                {
                    "lop": r["lop"],
                    "so_mau_val": r["so_mau_val"],
                    "f1_pixel": f"{r['f1_pixel']:.6f}",
                    "f1_color": f"{r['f1_color']:.6f}",
                    "f1_ghep": f"{r['f1_ghep']:.6f}",
                    "delta_color_tru_pixel": f"{r['delta_color_tru_pixel']:.6f}",
                    "nhanh_thang": r["nhanh_thang"],
                }
            )

    # (c) Kiểm định Wilcoxon (trên 36 F1 lớp) và McNemar (trên 435 ảnh validation)
    def _tao_dac_trung_nhanh(nhanh: str, k_val: int, split: str) -> np.ndarray:
        if split == "train":
            xp, hm = X_tr_px, H_tr
        elif split == "val":
            xp, hm = X_val_px, H_val
        else:
            xp, hm = X_te_px, H_te

        if nhanh == "pixel_khong_pca":
            return xp
        if nhanh == "pixel":
            return pca_px.transform(xp, k=k_val)
        if nhanh == "bieu_do_mau":
            return pca_mau.transform(hm, k=k_val)
        k_m = min(k_val, 3 * SO_KHOANG_MAC_DINH - 3)
        zp = pca_px.transform(xp, k=k_val)
        zm = pca_mau.transform(hm, k=k_m)
        if nhanh == "ghep_tho":
            return np.hstack([zp, zm])
        if nhanh == "ghep_chuan_hoa":
            sp = float(np.sqrt(np.maximum(np.sum(pca_px.explained_variance_[:k_val]), 1e-12)))
            sm = float(np.sqrt(np.maximum(np.sum(pca_mau.explained_variance_[:k_m]), 1e-12)))
            return np.hstack([zp / sp, zm / sm])
        raise ValueError(f"Nhánh không hợp lệ: {nhanh}")

    def _du_doan_val(nhanh: str, mo_hinh: str, k_val: int) -> tuple[np.ndarray, np.ndarray]:
        Xtr_d = _tao_dac_trung_nhanh(nhanh, k_val, "train")
        Xva_d = _tao_dac_trung_nhanh(nhanh, k_val, "val")
        yp, _, _, _ = _du_doan_va_diem(mo_hinh, Xtr_d, y_tr, Xva_d)
        return yp, tinh_f1_theo_lop(y_val, yp, so_lop=so_lop)

    cac_cap_kiem_dinh = [
        ("tam_lop: pixel vs bieu_do_mau", ("pixel", "tam_lop_tu_viet", k_px_tam), ("bieu_do_mau", "tam_lop_tu_viet", k_mau_tam)),
        ("tam_lop: pixel vs ghep_chuan_hoa", ("pixel", "tam_lop_tu_viet", k_px_tam), ("ghep_chuan_hoa", "tam_lop_tu_viet", k_ghep_tam)),
        ("tam_lop: bieu_do_mau vs ghep_chuan_hoa", ("bieu_do_mau", "tam_lop_tu_viet", k_mau_tam), ("ghep_chuan_hoa", "tam_lop_tu_viet", k_ghep_tam)),
        ("tam_lop: ghep_tho vs ghep_chuan_hoa", ("ghep_tho", "tam_lop_tu_viet", tot_nhat[("ghep_tho", "tam_lop_tu_viet")][0]), ("ghep_chuan_hoa", "tam_lop_tu_viet", k_ghep_tam)),
        ("tam_lop: pixel_khong_pca vs pixel_pca", ("pixel_khong_pca", "tam_lop_tu_viet", 0), ("pixel", "tam_lop_tu_viet", k_px_tam)),
        (
            "logreg: pixel vs bieu_do_mau",
            ("pixel", "logreg_sklearn", tot_nhat[("pixel", "logreg_sklearn")][0]),
            ("bieu_do_mau", "logreg_sklearn", tot_nhat[("bieu_do_mau", "logreg_sklearn")][0]),
        ),
        (
            "logreg: bieu_do_mau vs ghep_chuan_hoa",
            ("bieu_do_mau", "logreg_sklearn", tot_nhat[("bieu_do_mau", "logreg_sklearn")][0]),
            ("ghep_chuan_hoa", "logreg_sklearn", tot_nhat[("ghep_chuan_hoa", "logreg_sklearn")][0]),
        ),
        (
            "knn: pixel vs bieu_do_mau",
            ("pixel", "knn_sklearn", tot_nhat[("pixel", "knn_sklearn")][0]),
            ("bieu_do_mau", "knn_sklearn", tot_nhat[("bieu_do_mau", "knn_sklearn")][0]),
        ),
    ]

    bo_dem_du_doan: dict[tuple[str, str, int], tuple[np.ndarray, np.ndarray]] = {}
    dong_kd: list[dict[str, object]] = []
    for ten_cap, cfg_a, cfg_b in cac_cap_kiem_dinh:
        if cfg_a not in bo_dem_du_doan:
            bo_dem_du_doan[cfg_a] = _du_doan_val(*cfg_a)
        if cfg_b not in bo_dem_du_doan:
            bo_dem_du_doan[cfg_b] = _du_doan_val(*cfg_b)
        yp_a, f1_a = bo_dem_du_doan[cfg_a]
        yp_b, f1_b = bo_dem_du_doan[cfg_b]

        hieu_f1 = f1_b - f1_a
        if np.allclose(hieu_f1, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_res = wilcoxon(f1_b, f1_a, zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

        dung_a = yp_a == y_val
        dung_b = yp_b == y_val
        chi_a_dung = int(np.sum(dung_a & (~dung_b)))
        chi_b_dung = int(np.sum((~dung_a) & dung_b))
        tong_bat_dong = chi_a_dung + chi_b_dung
        mc_p = float(binomtest(min(chi_a_dung, chi_b_dung), n=tong_bat_dong, p=0.5).pvalue) if tong_bat_dong > 0 else 1.0

        dong_kd.append(
            {
                "cap_so_sanh": ten_cap,
                "k_a": cfg_a[2],
                "k_b": cfg_b[2],
                "macro_f1_a": f"{float(f1_a.mean()):.6f}",
                "macro_f1_b": f"{float(f1_b.mean()):.6f}",
                "wilcoxon_stat": f"{w_stat:.4f}",
                "wilcoxon_p": f"{w_p:.6f}",
                "mcnemar_chi_a_dung": chi_a_dung,
                "mcnemar_chi_b_dung": chi_b_dung,
                "mcnemar_p": f"{mc_p:.6f}",
                "y_nghia_005_wilcoxon": "co" if w_p < 0.05 else "khong",
                "y_nghia_005_mcnemar": "co" if mc_p < 0.05 else "khong",
            }
        )

    duong_dan_kd = THU_MUC_KET_QUA / "kiem_dinh_thong_ke.csv"
    with duong_dan_kd.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cap_so_sanh",
                "k_a",
                "k_b",
                "macro_f1_a",
                "macro_f1_b",
                "wilcoxon_stat",
                "wilcoxon_p",
                "mcnemar_chi_a_dung",
                "mcnemar_chi_b_dung",
                "mcnemar_p",
                "y_nghia_005_wilcoxon",
                "y_nghia_005_mcnemar",
            ],
        )
        writer.writeheader()
        writer.writerows(dong_kd)

    # (d) Khảo sát kích thước 32x32, 64x64, 96x96 trên cùng chia tập
    dong_size: list[dict[str, object]] = []
    k_tran_mau = 3 * SO_KHOANG_MAC_DINH - 3
    ds_k_mau = [k for k in DS_K if k <= k_tran_mau] + ([k_tran_mau] if k_tran_mau not in DS_K else [])

    for kt in DS_KICH_THUOC_KHAO_SAT:
        c_kt = _nap_hoac_tao_cache_kich_thuoc(kt, cache_64)
        Xtr_4 = c_kt["X_train"]
        Xval_4 = c_kt["X_val"]
        Xtr_f = Xtr_4.reshape(Xtr_4.shape[0], -1).astype(KDL_FLOAT, copy=False)
        Xval_f = Xval_4.reshape(Xval_4.shape[0], -1).astype(KDL_FLOAT, copy=False)

        t0 = time.perf_counter()
        p_px = PCATuViet().fit(Xtr_f)
        tg_svd_p = time.perf_counter() - t0

        t1 = time.perf_counter()
        Htr_k = trich_bieu_do_mau_tap(Xtr_4, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
        Hval_k = trich_bieu_do_mau_tap(Xval_4, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
        p_m = PCATuViet().fit(Htr_k)
        tg_svd_m = time.perf_counter() - t1

        assert p_px.explained_variance_ is not None and p_m.explained_variance_ is not None

        for k in DS_K:
            Ztr_p = p_px.transform(Xtr_f, k=k)
            Zval_p = p_px.transform(Xval_f, k=k)
            yp, d2, _, tg_pred = _du_doan_va_diem("tam_lop_tu_viet", Ztr_p, y_tr, Zval_p)
            dong_size.append(
                {
                    "kich_thuoc": kt,
                    "so_chieu_pixel": Xtr_f.shape[1],
                    "nhanh": "pixel",
                    "k": k,
                    "macro_f1": f"{tinh_macro_f1(y_val, yp, so_lop=so_lop):.6f}",
                    "accuracy": f"{tinh_accuracy(y_val, yp):.6f}",
                    "top3_accuracy": f"{tinh_top_k_accuracy(y_val, d2, k=3, la_khoang_cach=True):.6f}",
                    "thoi_gian_svd_giay": f"{tg_svd_p:.4f}",
                    "thoi_gian_du_doan_giay": f"{tg_pred:.4f}",
                }
            )

        for k in ds_k_mau:
            Ztr_m = p_m.transform(Htr_k, k=k)
            Zval_m = p_m.transform(Hval_k, k=k)
            yp, d2, _, tg_pred = _du_doan_va_diem("tam_lop_tu_viet", Ztr_m, y_tr, Zval_m)
            dong_size.append(
                {
                    "kich_thuoc": kt,
                    "so_chieu_pixel": Xtr_f.shape[1],
                    "nhanh": "bieu_do_mau",
                    "k": k,
                    "macro_f1": f"{tinh_macro_f1(y_val, yp, so_lop=so_lop):.6f}",
                    "accuracy": f"{tinh_accuracy(y_val, yp):.6f}",
                    "top3_accuracy": f"{tinh_top_k_accuracy(y_val, d2, k=3, la_khoang_cach=True):.6f}",
                    "thoi_gian_svd_giay": f"{tg_svd_m:.4f}",
                    "thoi_gian_du_doan_giay": f"{tg_pred:.4f}",
                }
            )

        for k in DS_K:
            k_m = min(k, k_tran_mau)
            Ztr_p = p_px.transform(Xtr_f, k=k)
            Zval_p = p_px.transform(Xval_f, k=k)
            Ztr_m = p_m.transform(Htr_k, k=k_m)
            Zval_m = p_m.transform(Hval_k, k=k_m)
            sp = float(np.sqrt(np.maximum(np.sum(p_px.explained_variance_[:k]), 1e-12)))
            sm = float(np.sqrt(np.maximum(np.sum(p_m.explained_variance_[:k_m]), 1e-12)))
            yp, d2, _, tg_pred = _du_doan_va_diem(
                "tam_lop_tu_viet", np.hstack([Ztr_p / sp, Ztr_m / sm]), y_tr, np.hstack([Zval_p / sp, Zval_m / sm])
            )
            dong_size.append(
                {
                    "kich_thuoc": kt,
                    "so_chieu_pixel": Xtr_f.shape[1],
                    "nhanh": "ghep_chuan_hoa",
                    "k": k,
                    "macro_f1": f"{tinh_macro_f1(y_val, yp, so_lop=so_lop):.6f}",
                    "accuracy": f"{tinh_accuracy(y_val, yp):.6f}",
                    "top3_accuracy": f"{tinh_top_k_accuracy(y_val, d2, k=3, la_khoang_cach=True):.6f}",
                    "thoi_gian_svd_giay": f"{(tg_svd_p + tg_svd_m):.4f}",
                    "thoi_gian_du_doan_giay": f"{tg_pred:.4f}",
                }
            )

    duong_dan_size = THU_MUC_KET_QUA / "khao_sat_kich_thuoc.csv"
    with duong_dan_size.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "kich_thuoc",
                "so_chieu_pixel",
                "nhanh",
                "k",
                "macro_f1",
                "accuracy",
                "top3_accuracy",
                "thoi_gian_svd_giay",
                "thoi_gian_du_doan_giay",
            ],
        )
        writer.writeheader()
        writer.writerows(dong_size)

    # (e) Đánh giá cuối cùng 1 lần duy nhất trên tập test cho các cấu hình chốt từ validation
    danh_sach_test: list[tuple[str, str, int, int, float]] = [
        ("pixel_khong_pca", "tam_lop_tu_viet", 0, 0, 0.142226),
    ]
    for nhanh in ("pixel", "bieu_do_mau", "ghep_chuan_hoa", "ghep_tho"):
        for mh in ("tam_lop_tu_viet", "knn_sklearn", "logreg_sklearn"):
            if nhanh == "ghep_tho" and mh != "tam_lop_tu_viet":
                continue
            k_val, k_mau_v, val_f1 = tot_nhat[(nhanh, mh)]
            danh_sach_test.append((nhanh, mh, k_val, k_mau_v, val_f1))

    dong_test: list[dict[str, object]] = []
    cm_luu: dict[str, np.ndarray] = {"ten_lop": np.array(ten_lop), "chuan_hoa_theo": np.array("hang_that")}
    for nhanh, mh, k_val, k_mau_v, val_f1 in danh_sach_test:
        Xtr_d = _tao_dac_trung_nhanh(nhanh, k_val, "train")
        Xte_d = _tao_dac_trung_nhanh(nhanh, k_val, "test")
        yp_te, diem_te, la_kc, tg_te = _du_doan_va_diem(mh, Xtr_d, y_tr, Xte_d)
        dong_test.append(
            {
                "nhanh": nhanh,
                "mo_hinh": mh,
                "k_chon_tu_val": k_val if k_val > 0 else 12288,
                "k_mau": k_mau_v if k_mau_v > 0 else "N/A",
                "val_macro_f1": f"{val_f1:.6f}",
                "test_macro_f1": f"{tinh_macro_f1(y_te, yp_te, so_lop=so_lop):.6f}",
                "test_accuracy": f"{tinh_accuracy(y_te, yp_te):.6f}",
                "test_top3_accuracy": f"{tinh_top_k_accuracy(y_te, diem_te, k=3, la_khoang_cach=la_kc):.6f}",
                "thoi_gian_giay": f"{tg_te:.4f}",
            }
        )
        if mh == "tam_lop_tu_viet" and nhanh in ("pixel", "bieu_do_mau", "ghep_chuan_hoa"):
            cm_raw = confusion_matrix(y_te, yp_te, labels=np.arange(so_lop))
            cm_norm = cm_raw.astype(np.float64) / np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)
            cm_luu[f"cm_raw_{nhanh}"] = cm_raw
            cm_luu[f"cm_norm_{nhanh}"] = cm_norm

    vo_dich_val = max(
        [(n, m, k, km, vf) for (n, m), (k, km, vf) in tot_nhat.items()],
        key=lambda x: x[4],
    )
    Xtr_vd = _tao_dac_trung_nhanh(vo_dich_val[0], vo_dich_val[2], "train")
    Xte_vd = _tao_dac_trung_nhanh(vo_dich_val[0], vo_dich_val[2], "test")
    yp_vd, _, _, _ = _du_doan_va_diem(vo_dich_val[1], Xtr_vd, y_tr, Xte_vd)
    cm_vd_raw = confusion_matrix(y_te, yp_vd, labels=np.arange(so_lop))
    cm_vd_norm = cm_vd_raw.astype(np.float64) / np.maximum(cm_vd_raw.sum(axis=1, keepdims=True), 1)
    cm_luu["cm_raw_vo_dich_val"] = cm_vd_raw
    cm_luu["cm_norm_vo_dich_val"] = cm_vd_norm
    cm_luu["mo_ta_vo_dich_val"] = np.array(f"{vo_dich_val[0]}+{vo_dich_val[1]}(k={vo_dich_val[2]})")

    duong_dan_cm = THU_MUC_KET_QUA / "ma_tran_nham_lan_test.npz"
    np.savez(duong_dan_cm, **cm_luu)

    duong_dan_test = THU_MUC_KET_QUA / "ket_qua_test_cuoi_cung.csv"
    with duong_dan_test.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "nhanh",
                "mo_hinh",
                "k_chon_tu_val",
                "k_mau",
                "val_macro_f1",
                "test_macro_f1",
                "test_accuracy",
                "test_top3_accuracy",
                "thoi_gian_giay",
            ],
        )
        writer.writeheader()
        writer.writerows(dong_test)

    print("=== HOÀN TẤT BƯỚC B7 (--phan-tich-b7) ===")
    print("Top cặp lá gộp sớm (Pixel):", _liet_ke_cap_la_gop_som(Z_px_cay, ten_lop, top_n=8))
    print("Top cặp lá gộp sớm (Color):", _liet_ke_cap_la_gop_som(Z_mau_cay, ten_lop, top_n=8))
    print(f"Đã ghi: {duong_dan_cay}")
    print(f"Đã ghi: {duong_dan_ss_lop}")
    print(f"Đã ghi: {duong_dan_kd}")
    print(f"Đã ghi: {duong_dan_size}")
    print(f"Đã ghi: {duong_dan_test}")
    print(f"Đã ghi: {duong_dan_cm}")

    return {
        "cay_phan_cap": duong_dan_cay,
        "so_sanh_f1_lop": duong_dan_ss_lop,
        "kiem_dinh": duong_dan_kd,
        "khao_sat_kich_thuoc": duong_dan_size,
        "ket_qua_test": duong_dan_test,
        "ma_tran_nham_lan": duong_dan_cm,
    }


def chay_mo_rong_b8() -> dict[str, Path]:
    """Thực thi Bước B8 (Hướng chiều rộng): cây nhãn 2 bậc, LDA từng nhánh, góc chính và test."""
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    cache = _nap_bo_dem_64()
    X_tr_4d, X_val_4d, X_te_4d = cache["X_train"], cache["X_val"], cache["X_test"]
    y_tr = cache["y_train"].astype(np.int64, copy=False)
    y_val = cache["y_val"].astype(np.int64, copy=False)
    y_te = cache["y_test"].astype(np.int64, copy=False)
    ten_lop = [str(x) for x in cache["ten_lop"]]
    so_lop = len(ten_lop)

    ten_nhom_cha, lop_sang_cha, _ = tao_anh_xa_cay_nhan(ten_lop)
    y_cha_tr = lop_sang_cha[y_tr]

    X_tr_px = X_tr_4d.reshape(X_tr_4d.shape[0], -1).astype(KDL_FLOAT, copy=False)
    X_val_px = X_val_4d.reshape(X_val_4d.shape[0], -1).astype(KDL_FLOAT, copy=False)
    X_te_px = X_te_4d.reshape(X_te_4d.shape[0], -1).astype(KDL_FLOAT, copy=False)

    H_tr = trich_bieu_do_mau_tap(X_tr_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
    H_val = trich_bieu_do_mau_tap(X_val_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)
    H_te = trich_bieu_do_mau_tap(X_te_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)

    # Cân bằng tổng phương sai hai nhánh chỉ từ tập train trước khi ghép đầu vào cho cây 2 bậc.
    scale_px = float(np.sqrt(np.maximum(np.sum(np.var(X_tr_px.astype(np.float64), axis=0)), 1e-12)))
    scale_mau = float(np.sqrt(np.maximum(np.sum(np.var(H_tr.astype(np.float64), axis=0)), 1e-12)))
    G_tr = np.hstack([X_tr_px / np.float32(scale_px), H_tr / np.float32(scale_mau)]).astype(KDL_FLOAT, copy=False)
    G_val = np.hstack([X_val_px / np.float32(scale_px), H_val / np.float32(scale_mau)]).astype(KDL_FLOAT, copy=False)
    G_te = np.hstack([X_te_px / np.float32(scale_px), H_te / np.float32(scale_mau)]).astype(KDL_FLOAT, copy=False)

    k_tran_mau = 3 * SO_KHOANG_MAC_DINH - 3
    ds_k_mau = [k for k in DS_K if k <= k_tran_mau] + ([k_tran_mau] if k_tran_mau not in DS_K else [])

    khong_gian_b8: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]] = {
        "pixel": (X_tr_px, X_val_px, X_te_px, list(DS_K)),
        "bieu_do_mau": (H_tr, H_val, H_te, ds_k_mau),
        "ghep_chuan_hoa": (G_tr, G_val, G_te, list(DS_K)),
    }

    bo_pca_chung: dict[str, PCATuViet] = {}
    bo_pca_nhanh: dict[str, dict[int, PCATuViet]] = {}
    for ten_nhanh, (Xtr_d, _, _, _) in khong_gian_b8.items():
        bo_pca_chung[ten_nhanh] = PCATuViet().fit(Xtr_d)
        bo_pca_nhanh[ten_nhanh] = {}
        for r_id in range(len(ten_nhom_cha)):
            mask_r = y_cha_tr == r_id
            bo_pca_nhanh[ten_nhanh][r_id] = PCATuViet().fit(Xtr_d[mask_r])

    dong_goc_chinh: list[dict[str, object]] = []
    for ten_nhanh in ("pixel", "bieu_do_mau"):
        pca_c = bo_pca_chung[ten_nhanh]
        assert pca_c.components_ is not None
        for m in (10, 20):
            for r_id, ten_nhom in enumerate(ten_nhom_cha):
                pca_r = bo_pca_nhanh[ten_nhanh][r_id]
                assert pca_r.components_ is not None
                m_thuc = min(m, pca_c.components_.shape[0], pca_r.components_.shape[0])
                cos_g, goc_do = tinh_goc_chinh_khong_gian_con(
                    pca_c.components_[:m_thuc],
                    pca_r.components_[:m_thuc],
                )
                dong_goc_chinh.append(
                    {
                        "nhanh": ten_nhanh,
                        "so_chieu_m": m_thuc,
                        "doi_sanh": f"pca_chung_vs_{ten_nhom}",
                        "cos_min": f"{float(cos_g.min()):.6f}",
                        "cos_tb": f"{float(cos_g.mean()):.6f}",
                        "cos_max": f"{float(cos_g.max()):.6f}",
                        "goc_min_do": f"{float(goc_do.min()):.2f}",
                        "goc_tb_do": f"{float(goc_do.mean()):.2f}",
                        "goc_max_do": f"{float(goc_do.max()):.2f}",
                    }
                )
            id_rau = ten_nhom_cha.index("rau_an_la_va_hoa")
            id_qua = ten_nhom_cha.index("qua_thit_va_mong")
            V_rau = bo_pca_nhanh[ten_nhanh][id_rau].components_
            V_qua = bo_pca_nhanh[ten_nhanh][id_qua].components_
            assert V_rau is not None and V_qua is not None
            m_thuc = min(m, V_rau.shape[0], V_qua.shape[0])
            cos_g, goc_do = tinh_goc_chinh_khong_gian_con(V_rau[:m_thuc], V_qua[:m_thuc])
            dong_goc_chinh.append(
                {
                    "nhanh": ten_nhanh,
                    "so_chieu_m": m_thuc,
                    "doi_sanh": "rau_an_la_va_hoa_vs_qua_thit_va_mong",
                    "cos_min": f"{float(cos_g.min()):.6f}",
                    "cos_tb": f"{float(cos_g.mean()):.6f}",
                    "cos_max": f"{float(cos_g.max()):.6f}",
                    "goc_min_do": f"{float(goc_do.min()):.2f}",
                    "goc_tb_do": f"{float(goc_do.mean()):.2f}",
                    "goc_max_do": f"{float(goc_do.max()):.2f}",
                }
            )

    duong_dan_goc = THU_MUC_KET_QUA / "goc_chinh_pca_nhanh.csv"
    with duong_dan_goc.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "nhanh",
                "so_chieu_m",
                "doi_sanh",
                "cos_min",
                "cos_tb",
                "cos_max",
                "goc_min_do",
                "goc_tb_do",
                "goc_max_do",
            ],
        )
        writer.writeheader()
        writer.writerows(dong_goc_chinh)

    dong_b8: list[dict[str, object]] = []
    tot_nhat_f1_theo_nhanh: dict[str, tuple[str, str, int, float]] = {}
    tot_nhat_pc_theo_nhanh: dict[str, tuple[str, str, int, float]] = {}

    for ten_nhanh, (Xtr_d, Xval_d, _, ds_k_nhanh) in khong_gian_b8.items():
        pca_c = bo_pca_chung[ten_nhanh]
        pca_r_map = bo_pca_nhanh[ten_nhanh]

        for k in ds_k_nhanh:
            Ztr_f = pca_c.transform(Xtr_d, k=k)
            Zval_f = pca_c.transform(Xval_d, k=k)
            mh_phang = BoPhanLopTamLop().fit(Ztr_f, y_tr)
            yp_phang = mh_phang.predict(Zval_f)
            d2_phang = mh_phang.decision_distances(Zval_f)
            pc_phang = tinh_loi_phan_cap(y_val, yp_phang, lop_sang_cha)
            f1_phang = tinh_macro_f1(y_val, yp_phang, so_lop=so_lop)

            dong_b8.append(
                {
                    "nhanh": ten_nhanh,
                    "kien_truc": "phang",
                    "che_do": "flat",
                    "k": k,
                    "tang1_acc": f"{pc_phang['ty_le_dung_tang_1']:.6f}",
                    "oracle_tang2_macro_f1": "N/A",
                    "end2end_macro_f1": f"{f1_phang:.6f}",
                    "end2end_acc": f"{tinh_accuracy(y_val, yp_phang):.6f}",
                    "end2end_top3": f"{tinh_top_k_accuracy(y_val, d2_phang, k=3, la_khoang_cach=True):.6f}",
                    "loi_phan_cap": f"{pc_phang['loi_phan_cap']:.6f}",
                    "ty_le_nham_noi_nhom": f"{pc_phang['ty_le_nham_noi_nhom']:.6f}",
                    "ty_le_nham_xuyen_nhom": f"{pc_phang['ty_le_nham_xuyen_nhom']:.6f}",
                    "ty_le_loi_truyen_tang": f"{(1.0 - pc_phang['ty_le_dung_tang_1']):.6f}",
                    "so_mau_soft_cuu_duoc": "0",
                }
            )

            for kien_truc in ("pca_chung", "pca_rieng", "pca_lda_rieng"):
                mh_tang = BoPhanLopTheoTang(
                    ten_lop=ten_lop,
                    k_pca=k,
                    kien_truc=kien_truc,
                    che_do="hard",
                ).fit(
                    Xtr_d,
                    y_tr,
                    pca_chung_san=pca_c,
                    pca_nhanh_san=(None if kien_truc == "pca_chung" else pca_r_map),
                )
                for che_do in ("hard", "soft"):
                    mh_tang.che_do = che_do
                    tk = mh_tang.phan_tich_truyen_loi(Xval_d, y_val)
                    dong_b8.append(
                        {
                            "nhanh": ten_nhanh,
                            "kien_truc": kien_truc,
                            "che_do": che_do,
                            "k": k,
                            "tang1_acc": f"{tk['tang1_acc']:.6f}",
                            "oracle_tang2_macro_f1": f"{tk['oracle_tang2_macro_f1']:.6f}",
                            "end2end_macro_f1": f"{tk['end2end_macro_f1']:.6f}",
                            "end2end_acc": f"{tk['end2end_acc']:.6f}",
                            "end2end_top3": f"{tk['end2end_top3']:.6f}",
                            "loi_phan_cap": f"{tk['loi_phan_cap']:.6f}",
                            "ty_le_nham_noi_nhom": f"{tk['ty_le_nham_noi_nhom']:.6f}",
                            "ty_le_nham_xuyen_nhom": f"{tk['ty_le_nham_xuyen_nhom']:.6f}",
                            "ty_le_loi_truyen_tang": f"{tk['ty_le_loi_truyen_tang']:.6f}",
                            "so_mau_soft_cuu_duoc": f"{int(tk['so_mau_soft_cuu_duoc'])}",
                        }
                    )
                    f1_e2e = float(tk["end2end_macro_f1"])
                    loi_pc = float(tk["loi_phan_cap"])
                    if ten_nhanh not in tot_nhat_f1_theo_nhanh or f1_e2e > tot_nhat_f1_theo_nhanh[ten_nhanh][3]:
                        tot_nhat_f1_theo_nhanh[ten_nhanh] = (kien_truc, che_do, k, f1_e2e)
                    if ten_nhanh not in tot_nhat_pc_theo_nhanh or loi_pc < tot_nhat_pc_theo_nhanh[ten_nhanh][3]:
                        tot_nhat_pc_theo_nhanh[ten_nhanh] = (kien_truc, che_do, k, loi_pc)

    duong_dan_mr = THU_MUC_KET_QUA / "mo_rong_phan_tang.csv"
    with duong_dan_mr.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "nhanh",
                "kien_truc",
                "che_do",
                "k",
                "tang1_acc",
                "oracle_tang2_macro_f1",
                "end2end_macro_f1",
                "end2end_acc",
                "end2end_top3",
                "loi_phan_cap",
                "ty_le_nham_noi_nhom",
                "ty_le_nham_xuyen_nhom",
                "ty_le_loi_truyen_tang",
                "so_mau_soft_cuu_duoc",
            ],
        )
        writer.writeheader()
        writer.writerows(dong_b8)

    # Đánh giá 1 lần trên tập test cho cấu hình tốt nhất của phân lớp phẳng vs phân tầng từng nhánh
    dong_test_b8: list[dict[str, object]] = []
    dong_noi_test_chinh: list[dict[str, object]] = []

    for ten_nhanh, (Xtr_d, Xval_d, Xte_d, ds_k_nhanh) in khong_gian_b8.items():
        pca_c = bo_pca_chung[ten_nhanh]
        pca_r_map = bo_pca_nhanh[ten_nhanh]

        best_k_phang = max(
            ds_k_nhanh,
            key=lambda kv: tinh_macro_f1(
                y_val,
                BoPhanLopTamLop().fit(pca_c.transform(Xtr_d, k=kv), y_tr).predict(pca_c.transform(Xval_d, k=kv)),
                so_lop=so_lop,
            ),
        )
        mh_ph = BoPhanLopTamLop().fit(pca_c.transform(Xtr_d, k=best_k_phang), y_tr)
        Zte_ph = pca_c.transform(Xte_d, k=best_k_phang)
        yp_ph = mh_ph.predict(Zte_ph)
        d2_ph = mh_ph.decision_distances(Zte_ph)
        pc_ph = tinh_loi_phan_cap(y_te, yp_ph, lop_sang_cha)
        dong_test_b8.append(
            {
                "nhanh": ten_nhanh,
                "kien_truc": "phang",
                "che_do": "flat",
                "k": best_k_phang,
                "val_tieu_chi": "macro_f1",
                "test_tang1_acc": f"{pc_ph['ty_le_dung_tang_1']:.6f}",
                "test_oracle_tang2_f1": "N/A",
                "test_macro_f1": f"{tinh_macro_f1(y_te, yp_ph, so_lop=so_lop):.6f}",
                "test_accuracy": f"{tinh_accuracy(y_te, yp_ph):.6f}",
                "test_top3": f"{tinh_top_k_accuracy(y_te, d2_ph, k=3, la_khoang_cach=True):.6f}",
                "test_loi_phan_cap": f"{pc_ph['loi_phan_cap']:.6f}",
                "test_nham_noi_nhom": f"{pc_ph['ty_le_nham_noi_nhom']:.6f}",
                "test_nham_xuyen_nhom": f"{pc_ph['ty_le_nham_xuyen_nhom']:.6f}",
            }
        )

        da_danh_gia: set[tuple[str, str, int]] = set()
        for tieu_chi, (kt_b, cd_b, k_b, val_score) in (
            ("macro_f1", tot_nhat_f1_theo_nhanh[ten_nhanh]),
            ("loi_phan_cap", tot_nhat_pc_theo_nhanh[ten_nhanh]),
        ):
            khoa = (kt_b, cd_b, k_b)
            if khoa in da_danh_gia:
                continue
            da_danh_gia.add(khoa)
            t0 = time.perf_counter()
            mh_b = BoPhanLopTheoTang(
                ten_lop=ten_lop,
                k_pca=k_b,
                kien_truc=kt_b,
                che_do=cd_b,
            ).fit(
                Xtr_d,
                y_tr,
                pca_chung_san=pca_c,
                pca_nhanh_san=(None if kt_b == "pca_chung" else pca_r_map),
            )
            tk_te = mh_b.phan_tich_truyen_loi(Xte_d, y_te)
            tg_te = time.perf_counter() - t0
            dong_test_b8.append(
                {
                    "nhanh": ten_nhanh,
                    "kien_truc": kt_b,
                    "che_do": cd_b,
                    "k": k_b,
                    "val_tieu_chi": tieu_chi,
                    "test_tang1_acc": f"{tk_te['tang1_acc']:.6f}",
                    "test_oracle_tang2_f1": f"{tk_te['oracle_tang2_macro_f1']:.6f}",
                    "test_macro_f1": f"{tk_te['end2end_macro_f1']:.6f}",
                    "test_accuracy": f"{tk_te['end2end_acc']:.6f}",
                    "test_top3": f"{tk_te['end2end_top3']:.6f}",
                    "test_loi_phan_cap": f"{tk_te['loi_phan_cap']:.6f}",
                    "test_nham_noi_nhom": f"{tk_te['ty_le_nham_noi_nhom']:.6f}",
                    "test_nham_xuyen_nhom": f"{tk_te['ty_le_nham_xuyen_nhom']:.6f}",
                }
            )
            if tieu_chi == "macro_f1":
                dong_noi_test_chinh.append(
                    {
                        "nhanh": f"b8_{ten_nhanh}",
                        "mo_hinh": f"phan_tang_{kt_b}_{cd_b}",
                        "k_chon_tu_val": k_b,
                        "k_mau": min(k_b, k_tran_mau) if ten_nhanh != "pixel" else "N/A",
                        "val_macro_f1": f"{val_score:.6f}",
                        "test_macro_f1": f"{tk_te['end2end_macro_f1']:.6f}",
                        "test_accuracy": f"{tk_te['end2end_acc']:.6f}",
                        "test_top3_accuracy": f"{tk_te['end2end_top3']:.6f}",
                        "thoi_gian_giay": f"{tg_te:.4f}",
                    }
                )

    duong_dan_test_b8 = THU_MUC_KET_QUA / "ket_qua_test_mo_rong_b8.csv"
    with duong_dan_test_b8.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "nhanh",
                "kien_truc",
                "che_do",
                "k",
                "val_tieu_chi",
                "test_tang1_acc",
                "test_oracle_tang2_f1",
                "test_macro_f1",
                "test_accuracy",
                "test_top3",
                "test_loi_phan_cap",
                "test_nham_noi_nhom",
                "test_nham_xuyen_nhom",
            ],
        )
        writer.writeheader()
        writer.writerows(dong_test_b8)

    duong_dan_test_chinh = THU_MUC_KET_QUA / "ket_qua_test_cuoi_cung.csv"
    if duong_dan_test_chinh.is_file():
        with duong_dan_test_chinh.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            truong_chinh = list(reader.fieldnames or [])
            dong_cu = [r for r in reader if not str(r.get("nhanh", "")).startswith("b8_")]
        with duong_dan_test_chinh.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=truong_chinh)
            writer.writeheader()
            writer.writerows(dong_cu + dong_noi_test_chinh)

    print("=== HOÀN TẤT BƯỚC B8 (--mo-rong-b8) ===")
    print(f"Đã ghi: {duong_dan_goc} ({len(dong_goc_chinh)} dòng)")
    print(f"Đã ghi: {duong_dan_mr} ({len(dong_b8)} dòng)")
    print(f"Đã ghi: {duong_dan_test_b8} ({len(dong_test_b8)} dòng)")
    print("Cấu hình tốt nhất trên val theo end2end macro-F1:", tot_nhat_f1_theo_nhanh)
    print("Cấu hình tốt nhất trên val theo lỗi phân cấp:", tot_nhat_pc_theo_nhanh)

    return {
        "goc_chinh": duong_dan_goc,
        "mo_rong": duong_dan_mr,
        "ket_qua_test_b8": duong_dan_test_b8,
    }


def _tao_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chạy thí nghiệm đồ án DA-07.")
    parser.add_argument("--hai-nhanh", action="store_true", help="Chạy thí nghiệm Bước B6 trên train/validation.")
    parser.add_argument("--phan-tich-b7", action="store_true", help="Chạy phân tích B7, khảo sát kích thước và đánh giá test.")
    parser.add_argument("--mo-rong-b8", action="store_true", help="Chạy hướng mở rộng B8 (cây nhãn 2 bậc + LDA).")
    parser.add_argument("--tat-ca", action="store_true", help="Chạy toàn bộ pipeline thí nghiệm đã cài đặt.")
    return parser


def main() -> None:
    args = _tao_parser().parse_args()
    if not (args.hai_nhanh or args.phan_tich_b7 or args.mo_rong_b8 or args.tat_ca):
        print("Hãy truyền cờ --hai-nhanh, --phan-tich-b7, --mo-rong-b8 hoặc --tat-ca.")
        return
    if args.tat_ca:
        chay_danh_gia_baseline_khong_giam_chieu()
        chay_hai_nhanh_b6()
        chay_phan_tich_b7()
        chay_mo_rong_b8()
        return
    if args.hai_nhanh:
        chay_hai_nhanh_b6()
    if args.phan_tich_b7:
        chay_phan_tich_b7()
    if args.mo_rong_b8:
        chay_mo_rong_b8()


if __name__ == "__main__":
    main()
