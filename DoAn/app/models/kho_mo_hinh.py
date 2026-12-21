"""Lưu nén và nạp nhanh các mô hình đã khớp trên tập Train sạch cho Màn hình 2 & 3."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from data.dac_trung import bieu_do_mau, trich_bieu_do_mau_tap
from data.tien_xu_ly import nap_du_lieu_cache
from experiments.cau_hinh import (
    HAT_GIONG,
    HE_MAU_MAC_DINH,
    KDL_FLOAT,
    KICH_THUOC_ANH,
    SO_KHOANG_MAC_DINH,
    THU_MUC_MO_HINH_APP,
)
from models.giam_chieu import PCATuViet
from models.mo_rong_phan_tang import (
    BoPhanLopTheoTang,
    CAY_NHAN_2_BAC,
    LDATuViet,
    tao_anh_xa_cay_nhan,
)
from models.tam_lop import BoPhanLopTamLop

TEP_MO_HINH_MAC_DINH: Path = THU_MUC_MO_HINH_APP / "mo_hinh_da_huan_luyen.npz"
K_PIXEL_MO_HINH = 200
K_MAU_MO_HINH = 93
K_B8_THEO_NHANH = {
    "pixel": 100,
    "bieu_do_mau": 93,
    "ghep_chuan_hoa": 100,
}
# Đồng bộ đúng số chiều k tối ưu trên tập Validation (results/ket_qua_test_cuoi_cung.csv).
K_TOI_UU_PHANG: dict[tuple[str, str], tuple[int, int]] = {
    ("pixel", "tam_lop_tu_viet"): (200, 0),
    ("pixel", "knn_sklearn"): (20, 0),
    ("pixel", "logreg_sklearn"): (20, 0),
    ("bieu_do_mau", "tam_lop_tu_viet"): (0, 93),
    ("bieu_do_mau", "knn_sklearn"): (0, 20),
    ("bieu_do_mau", "logreg_sklearn"): (0, 93),
    ("ghep_chuan_hoa", "tam_lop_tu_viet"): (200, 93),
    ("ghep_chuan_hoa", "knn_sklearn"): (50, 50),
    ("ghep_chuan_hoa", "logreg_sklearn"): (200, 93),
}


def _tao_dac_trung_phang(
    z_px: np.ndarray,
    z_mau: np.ndarray,
    pca_px: PCATuViet,
    pca_mau: PCATuViet,
    nhanh: str,
    mo_hinh: str,
) -> np.ndarray:
    """Cắt đúng số chiều k tối ưu của từng cặp (nhánh, mô hình phẳng) khớp thực nghiệm."""
    k_px, k_mau = K_TOI_UU_PHANG[(nhanh, mo_hinh)]
    if nhanh == "pixel":
        return z_px[:, :k_px]
    if nhanh == "bieu_do_mau":
        return z_mau[:, :k_mau]
    if nhanh == "ghep_chuan_hoa":
        assert pca_px.explained_variance_ is not None and pca_mau.explained_variance_ is not None
        sp = float(np.sqrt(np.maximum(np.sum(pca_px.explained_variance_[:k_px]), 1e-12)))
        sm = float(np.sqrt(np.maximum(np.sum(pca_mau.explained_variance_[:k_mau]), 1e-12)))
        return np.hstack([z_px[:, :k_px] / sp, z_mau[:, :k_mau] / sm])
    raise ValueError(f"Nhánh phẳng không hợp lệ: {nhanh}")

TEN_NHOM_CHA_VI: dict[str, str] = {
    "qua_thit_va_mong": "Quả thịt & quả mọng",
    "qua_nhiet_doi_va_cam_chanh": "Quả nhiệt đới & cam chanh",
    "rau_an_la_va_hoa": "Rau ăn lá & hoa cải",
    "cu_re_va_hanh_toi": "Củ, rễ & hành tỏi",
    "ho_ot_va_gia_vi_cay": "Họ ớt & gia vị cay",
    "qua_nau_an_va_hat_dau": "Quả nấu ăn & hạt đậu",
}


def _luu_pca_vao_dict(prefix: str, pca: PCATuViet, kho: dict[str, Any]) -> None:
    assert pca.mean_ is not None and pca.components_ is not None
    assert pca.explained_variance_ is not None and pca.explained_variance_ratio_ is not None
    assert pca.cumulative_variance_ratio_ is not None
    kho[f"{prefix}__mean"] = pca.mean_.astype(np.float32)
    kho[f"{prefix}__components"] = pca.components_.astype(np.float32)
    kho[f"{prefix}__ev"] = pca.explained_variance_.astype(np.float32)
    kho[f"{prefix}__evr"] = pca.explained_variance_ratio_.astype(np.float32)
    kho[f"{prefix}__cumvar"] = pca.cumulative_variance_ratio_.astype(np.float32)
    kho[f"{prefix}__n_samples"] = np.int32(pca.n_samples_)
    kho[f"{prefix}__n_features"] = np.int32(pca.n_features_)


def _nap_pca_tu_npz(prefix: str, npz: Any) -> PCATuViet:
    comps = np.asarray(npz[f"{prefix}__components"], dtype=np.float32)
    pca = PCATuViet(so_chieu=int(comps.shape[0]))
    pca.mean_ = np.asarray(npz[f"{prefix}__mean"], dtype=np.float32)
    pca.components_ = comps
    pca.explained_variance_ = np.asarray(npz[f"{prefix}__ev"], dtype=np.float32)
    pca.explained_variance_ratio_ = np.asarray(npz[f"{prefix}__evr"], dtype=np.float32)
    pca.cumulative_variance_ratio_ = np.asarray(npz[f"{prefix}__cumvar"], dtype=np.float32)
    pca.n_samples_ = int(npz[f"{prefix}__n_samples"])
    pca.n_features_ = int(npz[f"{prefix}__n_features"])
    return pca


def _luu_lda_vao_dict(prefix: str, lda: LDATuViet, kho: dict[str, Any]) -> None:
    assert lda.classes_ is not None and lda.mean_ is not None and lda.scalings_ is not None
    kho[f"{prefix}__classes"] = lda.classes_.astype(np.int64)
    kho[f"{prefix}__mean"] = lda.mean_.astype(np.float64)
    kho[f"{prefix}__scalings"] = lda.scalings_.astype(np.float64)
    kho[f"{prefix}__n_features"] = np.int32(lda.n_features_)


def _nap_lda_tu_npz(prefix: str, npz: Any) -> LDATuViet:
    lda = LDATuViet()
    lda.classes_ = np.asarray(npz[f"{prefix}__classes"], dtype=np.int64)
    lda.mean_ = np.asarray(npz[f"{prefix}__mean"], dtype=np.float64)
    lda.scalings_ = np.asarray(npz[f"{prefix}__scalings"], dtype=np.float64)
    lda.n_features_ = int(npz[f"{prefix}__n_features"])
    return lda


def _luu_bo_tam_lop(prefix: str, bo: BoPhanLopTamLop, kho: dict[str, Any]) -> None:
    assert bo.classes_ is not None and bo.centroids_ is not None
    kho[f"{prefix}__classes"] = bo.classes_.astype(np.int64)
    kho[f"{prefix}__centroids"] = bo.centroids_.astype(np.float64)


def _nap_bo_tam_lop(prefix: str, npz: Any) -> BoPhanLopTamLop:
    bo = BoPhanLopTamLop()
    bo.classes_ = np.asarray(npz[f"{prefix}__classes"], dtype=np.int64)
    bo.centroids_ = np.asarray(npz[f"{prefix}__centroids"], dtype=np.float64)
    return bo


def _luu_bo_tang(nhanh: str, bo_tang: BoPhanLopTheoTang, kho: dict[str, Any]) -> None:
    assert bo_tang.pca_chung_ is not None and bo_tang.lda_tang1_ is not None and bo_tang.bo_tang1_ is not None
    prefix = f"b8_{nhanh}"
    kho[f"{prefix}__k_dung_chung"] = np.int32(bo_tang.k_dung_chung_)
    _luu_pca_vao_dict(f"{prefix}__pca_chung", bo_tang.pca_chung_, kho)
    _luu_lda_vao_dict(f"{prefix}__lda_tang1", bo_tang.lda_tang1_, kho)
    _luu_bo_tam_lop(f"{prefix}__bo_tang1", bo_tang.bo_tang1_, kho)
    for nhom_id in range(bo_tang.so_nhom_cha):
        kho[f"{prefix}__k_nhanh_{nhom_id}"] = np.int32(bo_tang.k_dung_nhanh_[nhom_id])
        _luu_pca_vao_dict(f"{prefix}__pca_nhanh_{nhom_id}", bo_tang.pca_nhanh_[nhom_id], kho)
        _luu_lda_vao_dict(f"{prefix}__lda_nhanh_{nhom_id}", bo_tang.lda_nhanh_[nhom_id], kho)
        _luu_bo_tam_lop(f"{prefix}__bo_nhanh_{nhom_id}", bo_tang.bo_nhanh_[nhom_id], kho)


def _nap_bo_tang(nhanh: str, ten_lop: list[str], npz: Any) -> BoPhanLopTheoTang:
    prefix = f"b8_{nhanh}"
    bo_tang = BoPhanLopTheoTang(
        ten_lop=ten_lop,
        k_pca=K_B8_THEO_NHANH[nhanh],
        kien_truc="pca_lda_rieng",
        che_do="hard",
    )
    bo_tang.k_dung_chung_ = int(npz[f"{prefix}__k_dung_chung"])
    bo_tang.pca_chung_ = _nap_pca_tu_npz(f"{prefix}__pca_chung", npz)
    bo_tang.lda_tang1_ = _nap_lda_tu_npz(f"{prefix}__lda_tang1", npz)
    bo_tang.bo_tang1_ = _nap_bo_tam_lop(f"{prefix}__bo_tang1", npz)
    for nhom_id in range(bo_tang.so_nhom_cha):
        bo_tang.k_dung_nhanh_[nhom_id] = int(npz[f"{prefix}__k_nhanh_{nhom_id}"])
        bo_tang.pca_nhanh_[nhom_id] = _nap_pca_tu_npz(f"{prefix}__pca_nhanh_{nhom_id}", npz)
        bo_tang.lda_nhanh_[nhom_id] = _nap_lda_tu_npz(f"{prefix}__lda_nhanh_{nhom_id}", npz)
        bo_tang.bo_nhanh_[nhom_id] = _nap_bo_tam_lop(f"{prefix}__bo_nhanh_{nhom_id}", npz)
    return bo_tang


def xay_va_luu_mo_hinh(duong_dan: Path = TEP_MO_HINH_MAC_DINH) -> Path:
    """Huấn luyện trọn bộ 3 nhánh × 4 mô hình trên Train sạch và lưu ra tệp .npz nén."""
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    cache = nap_du_lieu_cache()
    X_tr_4d = cache["X_train"].astype(KDL_FLOAT, copy=False)
    y_tr = cache["y_train"].astype(np.int64, copy=False)
    ten_lop = [str(x) for x in cache["ten_lop"]]

    X_tr_px = X_tr_4d.reshape(X_tr_4d.shape[0], -1)
    H_tr = trich_bieu_do_mau_tap(X_tr_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH)

    pca_px = PCATuViet(so_chieu=K_PIXEL_MO_HINH).fit(X_tr_px)
    pca_mau = PCATuViet(so_chieu=K_MAU_MO_HINH).fit(H_tr)

    assert pca_px.explained_variance_ is not None and pca_mau.explained_variance_ is not None
    scale_pca_px = float(np.sqrt(np.maximum(np.sum(pca_px.explained_variance_), 1e-12)))
    scale_pca_mau = float(np.sqrt(np.maximum(np.sum(pca_mau.explained_variance_), 1e-12)))

    Z_tr_px = pca_px.transform(X_tr_px)
    Z_tr_mau = pca_mau.transform(H_tr)
    Z_tr_ghep = np.hstack([Z_tr_px / np.float32(scale_pca_px), Z_tr_mau / np.float32(scale_pca_mau)]).astype(np.float32)

    # Cân bằng phương sai tổng trước PCA cho kiến trúc B8 trên nhánh ghép (khớp 100% Bước B8).
    scale_b8_px = float(np.sqrt(np.maximum(np.sum(np.var(X_tr_px.astype(np.float64), axis=0)), 1e-12)))
    scale_b8_mau = float(np.sqrt(np.maximum(np.sum(np.var(H_tr.astype(np.float64), axis=0)), 1e-12)))
    G_tr_b8 = np.hstack([X_tr_px / np.float32(scale_b8_px), H_tr / np.float32(scale_b8_mau)]).astype(KDL_FLOAT)

    kho_luu: dict[str, Any] = {
        "ten_lop": np.array(ten_lop),
        "y_train": y_tr,
        "scale_pca_px": np.float64(scale_pca_px),
        "scale_pca_mau": np.float64(scale_pca_mau),
        "scale_b8_px": np.float64(scale_b8_px),
        "scale_b8_mau": np.float64(scale_b8_mau),
        "Z_tr_pixel": Z_tr_px.astype(np.float32),
        "Z_tr_bieu_do_mau": Z_tr_mau.astype(np.float32),
        "Z_tr_ghep_chuan_hoa": Z_tr_ghep.astype(np.float32),
    }

    _luu_pca_vao_dict("pca_pixel", pca_px, kho_luu)
    _luu_pca_vao_dict("pca_mau", pca_mau, kho_luu)

    du_lieu_nhanh = {
        "pixel": (Z_tr_px, X_tr_px, pca_px),
        "bieu_do_mau": (Z_tr_mau, H_tr, pca_mau),
        "ghep_chuan_hoa": (Z_tr_ghep, G_tr_b8, None),
    }

    for nhanh, (Z_tr_nh, X_raw_b8, pca_chung_san) in du_lieu_nhanh.items():
        bo_tam_lop = BoPhanLopTamLop().fit(Z_tr_nh, y_tr)
        _luu_bo_tam_lop(f"tam_lop_{nhanh}", bo_tam_lop, kho_luu)

        Z_tr_lr = _tao_dac_trung_phang(Z_tr_px, Z_tr_mau, pca_px, pca_mau, nhanh, "logreg_sklearn")
        lr = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=HAT_GIONG).fit(Z_tr_lr, y_tr)
        kho_luu[f"lr_{nhanh}__classes"] = lr.classes_.astype(np.int64)
        kho_luu[f"lr_{nhanh}__coef"] = lr.coef_.astype(np.float64)
        kho_luu[f"lr_{nhanh}__intercept"] = lr.intercept_.astype(np.float64)

        bo_tang = BoPhanLopTheoTang(
            ten_lop=ten_lop,
            k_pca=K_B8_THEO_NHANH[nhanh],
            kien_truc="pca_lda_rieng",
            che_do="hard",
        ).fit(X_raw_b8, y_tr, pca_chung_san=pca_chung_san)
        _luu_bo_tang(nhanh, bo_tang, kho_luu)

    np.savez_compressed(duong_dan, **kho_luu)
    return duong_dan


@dataclass
class KhoMoHinhApp:
    ten_lop: list[str]
    lop_sang_id: dict[str, int]
    ten_nhom_cha: list[str]
    lop_sang_nhom_cha: np.ndarray
    pca_pixel: PCATuViet
    pca_mau: PCATuViet
    scale_pca_px: float
    scale_pca_mau: float
    scale_b8_px: float
    scale_b8_mau: float
    tam_lop: dict[str, BoPhanLopTamLop]
    knn: dict[str, KNeighborsClassifier]
    logreg: dict[str, LogisticRegression]
    phan_tang_b8: dict[str, BoPhanLopTheoTang]
    duong_dan_tep: Path


def _nap_kho_tu_tep(duong_dan: Path) -> KhoMoHinhApp:
    with np.load(duong_dan, allow_pickle=False) as npz:
        ten_lop = [str(x) for x in npz["ten_lop"]]
        lop_sang_id = {ten: idx for idx, ten in enumerate(ten_lop)}
        y_tr = npz["y_train"].astype(np.int64)
        ten_nhom_cha, lop_sang_nhom_cha, _ = tao_anh_xa_cay_nhan(ten_lop, CAY_NHAN_2_BAC)

        pca_pixel = _nap_pca_tu_npz("pca_pixel", npz)
        pca_mau = _nap_pca_tu_npz("pca_mau", npz)
        scale_pca_px = float(npz["scale_pca_px"])
        scale_pca_mau = float(npz["scale_pca_mau"])
        scale_b8_px = float(npz["scale_b8_px"])
        scale_b8_mau = float(npz["scale_b8_mau"])

        tam_lop: dict[str, BoPhanLopTamLop] = {}
        knn: dict[str, KNeighborsClassifier] = {}
        logreg: dict[str, LogisticRegression] = {}
        phan_tang_b8: dict[str, BoPhanLopTheoTang] = {}

        Z_tr_px_all = np.asarray(npz["Z_tr_pixel"], dtype=np.float32)
        Z_tr_mau_all = np.asarray(npz["Z_tr_bieu_do_mau"], dtype=np.float32)

        for nhanh in ("pixel", "bieu_do_mau", "ghep_chuan_hoa"):
            tam_lop[nhanh] = _nap_bo_tam_lop(f"tam_lop_{nhanh}", npz)
            Z_tr_knn = _tao_dac_trung_phang(Z_tr_px_all, Z_tr_mau_all, pca_pixel, pca_mau, nhanh, "knn_sklearn")
            knn[nhanh] = KNeighborsClassifier(n_neighbors=5).fit(Z_tr_knn, y_tr)

            lr = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=HAT_GIONG)
            lr.classes_ = np.asarray(npz[f"lr_{nhanh}__classes"], dtype=np.int64)
            lr.coef_ = np.asarray(npz[f"lr_{nhanh}__coef"], dtype=np.float64)
            lr.intercept_ = np.asarray(npz[f"lr_{nhanh}__intercept"], dtype=np.float64)
            lr.n_features_in_ = int(lr.coef_.shape[1])
            logreg[nhanh] = lr

            phan_tang_b8[nhanh] = _nap_bo_tang(nhanh, ten_lop, npz)

    return KhoMoHinhApp(
        ten_lop=ten_lop,
        lop_sang_id=lop_sang_id,
        ten_nhom_cha=ten_nhom_cha,
        lop_sang_nhom_cha=lop_sang_nhom_cha,
        pca_pixel=pca_pixel,
        pca_mau=pca_mau,
        scale_pca_px=scale_pca_px,
        scale_pca_mau=scale_pca_mau,
        scale_b8_px=scale_b8_px,
        scale_b8_mau=scale_b8_mau,
        tam_lop=tam_lop,
        knn=knn,
        logreg=logreg,
        phan_tang_b8=phan_tang_b8,
        duong_dan_tep=duong_dan,
    )


@lru_cache(maxsize=1)
def lay_kho_mo_hinh() -> KhoMoHinhApp:
    """Nạp bộ mô hình từ app/models/*.npz (tự khởi tạo nếu chưa tồn tại)."""
    if not TEP_MO_HINH_MAC_DINH.is_file():
        xay_va_luu_mo_hinh(TEP_MO_HINH_MAC_DINH)
    return _nap_kho_tu_tep(TEP_MO_HINH_MAC_DINH)


def trich_dac_trung_mot_anh(
    anh_64: np.ndarray,
    kho: KhoMoHinhApp,
) -> dict[str, np.ndarray]:
    """Chuẩn bị đủ véc-tơ PCA phẳng (cho B7) và véc-tơ thô cân bằng (cho B8) của 1 ảnh 64x64x3."""
    x_px = np.asarray(anh_64, dtype=np.float32).reshape(1, KICH_THUOC_ANH * KICH_THUOC_ANH * 3)
    x_mau = bieu_do_mau(anh_64, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH).reshape(1, -1)

    z_px = kho.pca_pixel.transform(x_px)
    z_mau = kho.pca_mau.transform(x_mau)
    z_ghep = np.hstack([z_px / np.float32(kho.scale_pca_px), z_mau / np.float32(kho.scale_pca_mau)]).astype(np.float32)

    g_b8 = np.hstack([x_px / np.float32(kho.scale_b8_px), x_mau / np.float32(kho.scale_b8_mau)]).astype(np.float32)
    return {
        "z_pixel": z_px,
        "z_bieu_do_mau": z_mau,
        "z_ghep_chuan_hoa": z_ghep,
        "raw_pixel": x_px,
        "raw_bieu_do_mau": x_mau,
        "raw_ghep_chuan_hoa": g_b8,
    }


def du_doan_mot_mo_hinh(
    dac_trung: dict[str, np.ndarray],
    kho: KhoMoHinhApp,
    nhanh: str,
    mo_hinh: str,
    che_do_b8: str = "hard",
    top_k: int = 5,
) -> dict[str, Any]:
    """Chạy dự đoán và trả về Top-K lớp, xác suất, khoảng cách Euclid tâm lớp và thời gian (ms)."""
    z = dac_trung[f"z_{nhanh}"]
    x_raw_b8 = dac_trung[f"raw_{nhanh}"]
    bo_tl = kho.tam_lop[nhanh]
    khoang_cach_36 = np.sqrt(bo_tl.decision_distances(z))[0]

    t0 = time.perf_counter()
    tang1_info: dict[str, Any] | None = None

    if mo_hinh == "tam_lop_tu_viet":
        proba_36 = bo_tl.predict_proba(z)[0]
        thu_tu = np.argsort(khoang_cach_36, kind="mergesort")
        top1_id = int(thu_tu[0])
    elif mo_hinh == "phan_tang_b8":
        bo_b8 = kho.phan_tang_b8[nhanh]
        assert bo_b8.bo_tang1_ is not None
        z_t1 = bo_b8._dac_trung_tang1(x_raw_b8)
        p_t1 = bo_b8.bo_tang1_.predict_proba(z_t1)[0]
        nhom_du_doan_id = int(np.argmax(p_t1))
        ma_nhom_t1 = bo_b8.ten_nhom_cha[nhom_du_doan_id]
        ds_nhom_t1 = [
            {
                "ma_nhom": bo_b8.ten_nhom_cha[i],
                "ten_hien_thi": TEN_NHOM_CHA_VI[bo_b8.ten_nhom_cha[i]],
                "xac_suat": round(float(p_t1[i]), 4),
            }
            for i in np.argsort(-p_t1)
        ]
        tang1_info = {
            "ma_nhom": ma_nhom_t1,
            "ten_hien_thi": TEN_NHOM_CHA_VI[ma_nhom_t1],
            "xac_suat": round(float(p_t1[nhom_du_doan_id]), 4),
            "che_do": che_do_b8,
            "ds_nhom": ds_nhom_t1,
        }

        proba_soft = bo_b8.predict_proba_36(x_raw_b8)[0]
        if che_do_b8 == "hard":
            y_pred_hard, bang_diem_hard = bo_b8._predict_hard_va_diem(x_raw_b8)
            top1_id = int(y_pred_hard[0])
            thu_tu = np.argsort(-bang_diem_hard[0], kind="mergesort")
            # Chuẩn hóa điểm trong nhánh Tầng 1 được chọn để hiển thị xác suất Tầng 2 rõ ràng.
            bo_r = bo_b8.bo_nhanh_[nhom_du_doan_id]
            assert bo_r.classes_ is not None
            p_nhanh = bo_r.predict_proba(bo_b8._dac_trung_nhanh(x_raw_b8, nhom_du_doan_id))[0]
            proba_36 = np.zeros(len(kho.ten_lop), dtype=np.float64)
            proba_36[bo_r.classes_] = p_nhanh
        else:
            proba_36 = proba_soft
            thu_tu = np.argsort(-proba_36, kind="mergesort")
            top1_id = int(thu_tu[0])
    elif mo_hinh == "knn_sklearn":
        z_knn = _tao_dac_trung_phang(
            dac_trung["z_pixel"], dac_trung["z_bieu_do_mau"], kho.pca_pixel, kho.pca_mau, nhanh, "knn_sklearn"
        )
        proba_36 = kho.knn[nhanh].predict_proba(z_knn)[0]
        thu_tu = np.argsort(-proba_36, kind="mergesort")
        top1_id = int(thu_tu[0])
    elif mo_hinh == "logreg_sklearn":
        z_lr = _tao_dac_trung_phang(
            dac_trung["z_pixel"], dac_trung["z_bieu_do_mau"], kho.pca_pixel, kho.pca_mau, nhanh, "logreg_sklearn"
        )
        proba_36 = kho.logreg[nhanh].predict_proba(z_lr)[0]
        thu_tu = np.argsort(-proba_36, kind="mergesort")
        top1_id = int(thu_tu[0])
    else:
        raise ValueError(f"Không hỗ trợ mô hình '{mo_hinh}'.")

    thoi_gian_ms = (time.perf_counter() - t0) * 1000.0

    ds_top: list[dict[str, Any]] = []
    for idx_hang in thu_tu[:top_k]:
        cid = int(idx_hang)
        ma_nhom = kho.ten_nhom_cha[int(kho.lop_sang_nhom_cha[cid])]
        ds_top.append(
            {
                "lop_id": cid,
                "lop": kho.ten_lop[cid],
                "ma_nhom": ma_nhom,
                "ten_nhom_cha": TEN_NHOM_CHA_VI[ma_nhom],
                "xac_suat": round(float(proba_36[cid]), 4),
                "khoang_cach_euclid": round(float(khoang_cach_36[cid]), 4),
            }
        )

    return {
        "mo_hinh": mo_hinh,
        "nhanh": nhanh,
        "top1_lop": kho.ten_lop[top1_id],
        "top1_xac_suat": round(float(proba_36[top1_id]), 4),
        "top5": ds_top,
        "tang1_du_doan": tang1_info,
        "thoi_gian_ms": round(thoi_gian_ms, 3),
    }
