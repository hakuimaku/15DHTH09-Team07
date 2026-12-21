"""Router API cho Màn hình 4: Phân tích giảm chiều PCA."""

from __future__ import annotations

import base64
import csv
from functools import lru_cache
import io
from typing import Any

from fastapi import APIRouter, HTTPException, Query
import numpy as np
from PIL import Image

from app.api.du_lieu import lay_kho_du_lieu
from app.models.kho_mo_hinh import (
    TEN_NHOM_CHA_VI,
    TEP_MO_HINH_MAC_DINH,
    lay_kho_mo_hinh,
)
from data.dac_trung import bieu_do_mau
from experiments.cau_hinh import (
    HE_MAU_MAC_DINH,
    KICH_THUOC_ANH,
    SO_KHOANG_MAC_DINH,
    THU_MUC_KET_QUA,
)
from models.tam_lop import BoPhanLopTamLop

router = APIRouter(prefix="/api/giam-chieu", tags=["Phân tích giảm chiều PCA"])

MAU_VA_KY_HIEU_NHOM: dict[str, tuple[str, str]] = {
    "qua_thit_va_mong": ("#1D4ED8", "circle"),
    "qua_nhiet_doi_va_cam_chanh": ("#B45309", "triangle"),
    "rau_an_la_va_hoa": ("#0F766E", "square"),
    "cu_re_va_hanh_toi": ("#6D28D9", "diamond"),
    "ho_ot_va_gia_vi_cay": ("#B91C1C", "cross"),
    "qua_nau_an_va_hat_dau": ("#334155", "star"),
}


def _mang_sang_png_b64(anh_float: np.ndarray) -> str:
    arr = np.clip(np.asarray(anh_float, dtype=np.float32) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    bo_dem = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(bo_dem, format="PNG")
    return "data:image/png;base64," + base64.b64encode(bo_dem.getvalue()).decode("ascii")


def _dinh_dang_doi_sanh_vi(ma: str) -> str:
    if ma.startswith("pca_chung_vs_"):
        nhom = ma.removeprefix("pca_chung_vs_")
        return f"PCA chung vs {TEN_NHOM_CHA_VI.get(nhom, nhom)}"
    if ma == "rau_an_la_va_hoa_vs_qua_thit_va_mong":
        return "Rau ăn lá & hoa vs Quả thịt & mọng"
    return ma


@lru_cache(maxsize=1)
def lay_du_lieu_giam_chieu() -> dict[str, Any]:
    """Đọc và cache toàn bộ dữ liệu tĩnh phục vụ tương tác Màn hình 4 (< 50ms)."""
    kho_mh = lay_kho_mo_hinh()

    with np.load(THU_MUC_KET_QUA / "pca_thanh_phan.npz", allow_pickle=False) as pca_npz:
        evr_px_full = np.asarray(pca_npz["evr_pixel"], dtype=np.float64)
        cum_px_full = np.asarray(pca_npz["cum_var_pixel"], dtype=np.float64)
        evr_mau_full = np.asarray(pca_npz["evr_mau"], dtype=np.float64)
        cum_mau_full = np.asarray(pca_npz["cum_var_mau"], dtype=np.float64)
        pc_px_16 = np.asarray(pca_npz["pc_pixel_16"], dtype=np.float32)
        pc_mau_16 = np.asarray(pca_npz["pc_mau_16"], dtype=np.float64)
        tg_svd_px = float(pca_npz["tg_svd_pixel"])
        tg_svd_mau = float(pca_npz["tg_svd_mau"])

    tran_mau = 3 * SO_KHOANG_MAC_DINH - 3
    k_max_px = min(200, len(cum_px_full))

    phuong_sai = {
        "chieu_goc_pixel": KICH_THUOC_ANH * KICH_THUOC_ANH * 3,
        "chieu_goc_mau": 3 * SO_KHOANG_MAC_DINH,
        "tran_mau": tran_mau,
        "k_max_pixel": k_max_px,
        "tg_svd_pixel": round(tg_svd_px, 3),
        "tg_svd_mau": round(tg_svd_mau, 3),
        "evr_pixel": np.round(evr_px_full[:k_max_px], 6).tolist(),
        "cum_var_pixel": np.round(cum_px_full[:k_max_px], 6).tolist(),
        "evr_mau": np.round(evr_mau_full[:tran_mau], 6).tolist(),
        "cum_var_mau": np.round(cum_mau_full[:tran_mau], 6).tolist(),
        "moc_pixel": {
            "k90": int(np.searchsorted(cum_px_full, 0.90) + 1),
            "k95": int(np.searchsorted(cum_px_full, 0.95) + 1),
            "k99": int(np.searchsorted(cum_px_full, 0.99) + 1),
        },
        "moc_mau": {
            "k90": int(np.searchsorted(cum_mau_full[:tran_mau], 0.90) + 1),
            "k95": int(np.searchsorted(cum_mau_full[:tran_mau], 0.95) + 1),
            "k99": int(np.searchsorted(cum_mau_full[:tran_mau], 0.99) + 1),
        },
    }

    with np.load(TEP_MO_HINH_MAC_DINH, allow_pickle=False) as mh_npz:
        z_px_3 = np.asarray(mh_npz["Z_tr_pixel"][:, :3], dtype=np.float64)
        z_mau_3 = np.asarray(mh_npz["Z_tr_bieu_do_mau"][:, :3], dtype=np.float64)
        y_train = np.asarray(mh_npz["y_train"], dtype=np.int64)

    ds_nhom = []
    for idx_n, ma in enumerate(kho_mh.ten_nhom_cha):
        mau_hex, ky_hieu = MAU_VA_KY_HIEU_NHOM[ma]
        ds_nhom.append(
            {
                "nhom_id": idx_n,
                "ma_nhom": ma,
                "ten_hien_thi": TEN_NHOM_CHA_VI[ma],
                "mau": mau_hex,
                "ky_hieu": ky_hieu,
            }
        )

    tam_lop_px = []
    tam_lop_mau = []
    for cid, ten in enumerate(kho_mh.ten_lop):
        mask = y_train == cid
        nhom_id = int(kho_mh.lop_sang_nhom_cha[cid])
        m_px = z_px_3[mask].mean(axis=0)
        m_mau = z_mau_3[mask].mean(axis=0)
        tam_lop_px.append(
            {
                "lop_id": cid,
                "lop": ten,
                "nhom_id": nhom_id,
                "pc1": round(float(m_px[0]), 4),
                "pc2": round(float(m_px[1]), 4),
                "pc3": round(float(m_px[2]), 4),
            }
        )
        tam_lop_mau.append(
            {
                "lop_id": cid,
                "lop": ten,
                "nhom_id": nhom_id,
                "pc1": round(float(m_mau[0]), 4),
                "pc2": round(float(m_mau[1]), 4),
                "pc3": round(float(m_mau[2]), 4),
            }
        )

    scatter = {
        "so_diem": int(len(y_train)),
        "ten_lop": kho_mh.ten_lop,
        "lop_sang_nhom": kho_mh.lop_sang_nhom_cha.astype(int).tolist(),
        "ds_nhom": ds_nhom,
        "y_train": y_train.astype(int).tolist(),
        "pixel": np.round(z_px_3, 3).tolist(),
        "bieu_do_mau": np.round(z_mau_3, 4).tolist(),
        "tam_lop_pixel": tam_lop_px,
        "tam_lop_mau": tam_lop_mau,
    }

    duong_cong_f1: dict[str, dict[str, list[dict[str, float]]]] = {}
    with (THU_MUC_KET_QUA / "hai_nhanh.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["macro_f1_mean"] == "N/A":
                continue
            mh = r["mo_hinh"]
            nh = r["nhanh"]
            duong_cong_f1.setdefault(mh, {}).setdefault(nh, []).append(
                {
                    "k": int(r["k"]),
                    "macro_f1": round(float(r["macro_f1_mean"]), 4),
                    "accuracy": round(float(r["accuracy_mean"]), 4),
                    "top3": round(float(r["top3_mean"]), 4),
                    "cum_var": round(float(r["phuong_sai_tich_luy"]), 4),
                }
            )
    for mh_map in duong_cong_f1.values():
        for lst in mh_map.values():
            lst.sort(key=lambda x: x["k"])

    duong_cong_f1["phan_tang_b8"] = {}
    with (THU_MUC_KET_QUA / "mo_rong_phan_tang.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["kien_truc"] == "pca_lda_rieng" and r["che_do"] == "hard":
                duong_cong_f1["phan_tang_b8"].setdefault(r["nhanh"], []).append(
                    {
                        "k": int(r["k"]),
                        "macro_f1": round(float(r["end2end_macro_f1"]), 4),
                        "accuracy": round(float(r["end2end_acc"]), 4),
                        "top3": round(float(r["end2end_top3"]), 4),
                        "loi_phan_cap": round(float(r["loi_phan_cap"]), 4),
                    }
                )
    for lst in duong_cong_f1["phan_tang_b8"].values():
        lst.sort(key=lambda x: x["k"])

    eigenfruits = []
    for idx in range(16):
        pc = pc_px_16[idx]
        c_min = float(pc.min())
        c_max = float(pc.max())
        anh_norm = (pc - c_min) / max(c_max - c_min, 1e-8)
        eigenfruits.append(
            {
                "pc": idx + 1,
                "evr_phan_tram": round(float(evr_px_full[idx]) * 100.0, 2),
                "cum_phan_tram": round(float(cum_px_full[idx]) * 100.0, 2),
                "anh_b64": _mang_sang_png_b64(anh_norm),
            }
        )

    trong_so_mau = []
    b_kenh = SO_KHOANG_MAC_DINH
    for idx in range(16):
        w = pc_mau_16[idx]
        e_h = float(np.sum(w[:b_kenh] ** 2))
        e_s = float(np.sum(w[b_kenh : 2 * b_kenh] ** 2))
        e_v = float(np.sum(w[2 * b_kenh :] ** 2))
        tong_e = max(e_h + e_s + e_v, 1e-12)
        trong_so_mau.append(
            {
                "pc": idx + 1,
                "evr_phan_tram": round(float(evr_mau_full[idx]) * 100.0, 2),
                "cum_phan_tram": round(float(cum_mau_full[idx]) * 100.0, 2),
                "ty_trong_h": round(e_h * 100.0 / tong_e, 1),
                "ty_trong_s": round(e_s * 100.0 / tong_e, 1),
                "ty_trong_v": round(e_v * 100.0 / tong_e, 1),
                "trong_so_96": np.round(w, 4).tolist(),
            }
        )

    goc_chinh = []
    with (THU_MUC_KET_QUA / "goc_chinh_pca_nhanh.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            goc_chinh.append(
                {
                    "nhanh": r["nhanh"],
                    "so_chieu_m": int(r["so_chieu_m"]),
                    "doi_sanh": r["doi_sanh"],
                    "ten_doi_sanh": _dinh_dang_doi_sanh_vi(r["doi_sanh"]),
                    "goc_min_do": float(r["goc_min_do"]),
                    "goc_tb_do": float(r["goc_tb_do"]),
                    "goc_max_do": float(r["goc_max_do"]),
                }
            )

    return {
        "phuong_sai": phuong_sai,
        "scatter": scatter,
        "duong_cong_f1": duong_cong_f1,
        "thanh_phan_16": {
            "pixel": eigenfruits,
            "bieu_do_mau": trong_so_mau,
            "so_khoang_B": b_kenh,
        },
        "goc_chinh": goc_chinh,
    }


@router.get("/tong-quan")
def lay_tong_quan_giam_chieu() -> dict[str, Any]:
    """Trả về toàn bộ dữ liệu tương tác giảm chiều PCA cho Màn hình 4."""
    return lay_du_lieu_giam_chieu()


@router.get("/tai-tao")
def tai_tao_mau_theo_k(
    nhanh: str = Query(default="pixel", description="Nhánh phân tích: pixel hoặc bieu_do_mau."),
    k: int = Query(default=20, ge=1, le=200, description="Số chiều PCA k giữ lại."),
    tap: str = Query(default="test", description="Tập lấy ảnh: test, val hoặc train."),
    lop: str | None = Query(default="apple", description="Tên lớp hoặc bỏ trống."),
    chi_so: int = Query(default=0, ge=0, description="Thứ tự ảnh trong bộ lọc lớp."),
) -> dict[str, Any]:
    """Chiếu ảnh mẫu xuống k chiều PCA, tái tạo ngược và dự đoán Top-3 tại đúng k chiều đó."""
    if nhanh not in ("pixel", "bieu_do_mau"):
        raise HTTPException(status_code=400, detail="Tham số 'nhanh' chỉ nhận 'pixel' hoặc 'bieu_do_mau'.")
    tap_chuan = tap.strip().lower()
    if tap_chuan not in ("test", "val", "train"):
        raise HTTPException(status_code=400, detail="Tham số 'tap' phải thuộc: test, val, train.")

    kho_dl = lay_kho_du_lieu()
    kho_mh = lay_kho_mo_hinh()

    lop_sach = None if lop is None or lop.strip() in ("", "tat_ca") else lop.strip()
    if lop_sach is not None and lop_sach not in kho_dl.lop_sang_id:
        raise HTTPException(status_code=404, detail=f"Không tồn tại lớp '{lop_sach}'.")

    tap_obj = kho_dl.tap_du_lieu[tap_chuan]
    y_tap = tap_obj["y"]
    if lop_sach is None:
        chi_so_loc = np.arange(len(y_tap), dtype=np.int64)
    else:
        chi_so_loc = np.flatnonzero(y_tap == kho_dl.lop_sang_id[lop_sach])

    if len(chi_so_loc) == 0:
        raise HTTPException(status_code=404, detail="Không có ảnh phù hợp.")

    vi_tri = int(chi_so_loc[chi_so % len(chi_so_loc)])
    anh_64 = tap_obj["X"][vi_tri]
    nhan_id = int(y_tap[vi_tri])
    nhan_that = kho_dl.ten_lop[nhan_id]
    rong, cao = int(tap_obj["sizes"][vi_tri, 0]), int(tap_obj["sizes"][vi_tri, 1])

    if nhanh == "pixel":
        pca = kho_mh.pca_pixel
        bo_tam_goc = kho_mh.tam_lop["pixel"]
        k_dung = min(k, pca.components_.shape[0])  # type: ignore[union-attr]
        x_vec = anh_64.reshape(1, -1).astype(np.float32)
    else:
        pca = kho_mh.pca_mau
        bo_tam_goc = kho_mh.tam_lop["bieu_do_mau"]
        k_dung = min(k, pca.components_.shape[0])  # type: ignore[union-attr]
        x_vec = bieu_do_mau(anh_64, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH).reshape(1, -1).astype(np.float32)

    z_k = pca.transform(x_vec, k=k_dung)
    x_hat = pca.inverse_transform(z_k, k=k_dung)

    assert pca.mean_ is not None and pca.cumulative_variance_ratio_ is not None
    mau_so = float(np.sum((x_vec - pca.mean_) ** 2, dtype=np.float64))
    tu_so = float(np.sum((x_vec - x_hat) ** 2, dtype=np.float64))
    sai_so_tuong_doi = tu_so / max(mau_so, 1e-12)
    rmse = float(np.sqrt(np.mean((x_vec - x_hat) ** 2, dtype=np.float64)))
    pv_tich_luy = float(pca.cumulative_variance_ratio_[k_dung - 1])

    # Cắt trực tiếp tâm lớp theo k_dung thành phần chính đầu tiên (do hệ cơ sở PCA trực giao).
    assert bo_tam_goc.classes_ is not None and bo_tam_goc.centroids_ is not None
    bo_tam_k = BoPhanLopTamLop()
    bo_tam_k.classes_ = bo_tam_goc.classes_
    bo_tam_k.centroids_ = bo_tam_goc.centroids_[:, :k_dung]
    proba_k = bo_tam_k.predict_proba(z_k)[0]
    kc_k = np.sqrt(bo_tam_k.decision_distances(z_k))[0]
    thu_tu = np.argsort(kc_k, kind="mergesort")

    top3 = [
        {
            "lop": kho_mh.ten_lop[int(idx)],
            "xac_suat": round(float(proba_k[idx]), 4),
            "khoang_cach": round(float(kc_k[idx]), 4),
        }
        for idx in thu_tu[:3]
    ]

    ket_qua: dict[str, Any] = {
        "nhanh": nhanh,
        "k_yeu_cau": k,
        "k_thuc_te": k_dung,
        "tap": tap_chuan,
        "chi_so_trong_lop": chi_so % len(chi_so_loc),
        "tong_anh_trong_lop": int(len(chi_so_loc)),
        "nhan_that": nhan_that,
        "kich_thuoc_goc": f"{rong}×{cao}",
        "phuong_sai_tich_luy": round(pv_tich_luy, 6),
        "sai_so_tuong_doi": round(sai_so_tuong_doi, 6),
        "rmse": round(rmse, 6),
        "anh_goc_64_b64": _mang_sang_png_b64(anh_64),
        "top3_tai_k": top3,
        "dung_top1_tai_k": top3[0]["lop"] == nhan_that,
    }

    if nhanh == "pixel":
        anh_hat = np.clip(x_hat.reshape(KICH_THUOC_ANH, KICH_THUOC_ANH, 3), 0.0, 1.0)
        phan_du = np.clip(np.abs(x_vec - x_hat).reshape(KICH_THUOC_ANH, KICH_THUOC_ANH, 3) * 3.0, 0.0, 1.0)
        ket_qua["anh_tai_tao_b64"] = _mang_sang_png_b64(anh_hat)
        ket_qua["anh_phan_du_b64"] = _mang_sang_png_b64(phan_du)
    else:
        ket_qua["hist_goc"] = np.round(x_vec[0].astype(np.float64), 5).tolist()
        ket_qua["hist_tai_tao"] = np.round(np.clip(x_hat[0], 0.0, 1.0).astype(np.float64), 5).tolist()

    return ket_qua
