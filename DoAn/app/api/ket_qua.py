"""Router API cho Màn hình 5 (So sánh kết quả CSV) & Màn hình 6 (Song song & Cây phả hệ)."""

from __future__ import annotations

import base64
import csv
from functools import lru_cache
import io
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image

from app.api.du_lieu import lay_kho_du_lieu
from app.api.giam_chieu import MAU_VA_KY_HIEU_NHOM
from app.models.kho_mo_hinh import (
    TEN_NHOM_CHA_VI,
    lay_kho_mo_hinh,
    trich_dac_trung_mot_anh,
)
from data.dac_trung import bieu_do_mau, trich_bieu_do_mau_tap
from experiments.cau_hinh import (
    HE_MAU_MAC_DINH,
    KICH_THUOC_ANH,
    SO_KHOANG_MAC_DINH,
    THU_MUC_KET_QUA,
)
from models.giam_chieu import PCATuViet
from models.mo_rong_phan_tang import CAY_NHAN_2_BAC
from models.tam_lop import BoPhanLopTamLop

router = APIRouter(prefix="/api/ket-qua", tags=["So sánh kết quả & Cây phân cấp"])

BANG_SANG_TEP_CSV: dict[str, str] = {
    "nhanh": "hai_nhanh.csv",
    "test": "ket_qua_test_cuoi_cung.csv",
    "kich_thuoc": "khao_sat_kich_thuoc.csv",
    "kiem_dinh": "kiem_dinh_thong_ke.csv",
    "bieu_do_mau": "khao_sat_bieu_do_mau.csv",
    "b8": "mo_rong_phan_tang.csv",
}


def _so_thuc(val: str | None) -> float | None:
    if val is None or val.strip() in ("", "N/A", "nan", "NaN"):
        return None
    return float(val)


def _so_nguyen(val: str | None) -> int | None:
    if val is None or val.strip() in ("", "N/A"):
        return None
    return int(float(val))


def _doc_csv(ten_tep: str) -> list[dict[str, str]]:
    duong_dan = THU_MUC_KET_QUA / ten_tep
    if not duong_dan.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tệp kết quả '{ten_tep}'.")
    with duong_dan.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _mang_sang_png_b64(anh_float: np.ndarray) -> str:
    arr = np.clip(np.asarray(anh_float, dtype=np.float32) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    bo_dem = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(bo_dem, format="PNG")
    return "data:image/png;base64," + base64.b64encode(bo_dem.getvalue()).decode("ascii")


@lru_cache(maxsize=1)
def lay_du_lieu_tong_hop_ket_qua() -> dict[str, Any]:
    """Đọc toàn bộ CSV thực nghiệm và ma trận nhầm lẫn Test phục vụ Màn hình 5."""
    baseline = [
        {
            "ten_baseline": r["ten_baseline"],
            "macro_f1_mean": _so_thuc(r["macro_f1_mean"]),
            "macro_f1_std": _so_thuc(r["macro_f1_std"]),
            "accuracy_mean": _so_thuc(r["accuracy_mean"]),
            "accuracy_std": _so_thuc(r["accuracy_std"]),
            "top3_mean": _so_thuc(r["top3_mean"]),
            "top3_std": _so_thuc(r["top3_std"]),
            "ghi_chu": r["ghi_chu"],
        }
        for r in _doc_csv("baseline_khong_giam_chieu.csv")
    ]

    hai_nhanh = [
        {
            "nhanh": r["nhanh"],
            "mo_hinh": r["mo_hinh"],
            "k": _so_nguyen(r["k"]),
            "k_mau": _so_nguyen(r["k_mau"]),
            "phuong_sai_tich_luy": _so_thuc(r["phuong_sai_tich_luy"]),
            "macro_f1_mean": _so_thuc(r["macro_f1_mean"]),
            "macro_f1_std": _so_thuc(r["macro_f1_std"]),
            "accuracy_mean": _so_thuc(r["accuracy_mean"]),
            "accuracy_std": _so_thuc(r["accuracy_std"]),
            "top3_mean": _so_thuc(r["top3_mean"]),
            "top3_std": _so_thuc(r["top3_std"]),
            "thoi_gian_giay": _so_thuc(r["thoi_gian_giay"]),
            "ghi_chu": r["ghi_chu"],
        }
        for r in _doc_csv("hai_nhanh.csv")
    ]

    kiem_dinh = [
        {
            "cap_so_sanh": r["cap_so_sanh"],
            "k_a": _so_nguyen(r["k_a"]),
            "k_b": _so_nguyen(r["k_b"]),
            "macro_f1_a": _so_thuc(r["macro_f1_a"]),
            "macro_f1_b": _so_thuc(r["macro_f1_b"]),
            "wilcoxon_stat": _so_thuc(r["wilcoxon_stat"]),
            "wilcoxon_p": _so_thuc(r["wilcoxon_p"]),
            "mcnemar_chi_a_dung": _so_nguyen(r["mcnemar_chi_a_dung"]),
            "mcnemar_chi_b_dung": _so_nguyen(r["mcnemar_chi_b_dung"]),
            "mcnemar_p": _so_thuc(r["mcnemar_p"]),
            "y_nghia_005_wilcoxon": r["y_nghia_005_wilcoxon"] == "co",
            "y_nghia_005_mcnemar": r["y_nghia_005_mcnemar"] == "co",
        }
        for r in _doc_csv("kiem_dinh_thong_ke.csv")
    ]

    kich_thuoc = [
        {
            "kich_thuoc": _so_nguyen(r["kich_thuoc"]),
            "so_chieu_pixel": _so_nguyen(r["so_chieu_pixel"]),
            "nhanh": r["nhanh"],
            "k": _so_nguyen(r["k"]),
            "macro_f1": _so_thuc(r["macro_f1"]),
            "accuracy": _so_thuc(r["accuracy"]),
            "top3_accuracy": _so_thuc(r["top3_accuracy"]),
            "thoi_gian_svd_giay": _so_thuc(r["thoi_gian_svd_giay"]),
            "thoi_gian_du_doan_giay": _so_thuc(r["thoi_gian_du_doan_giay"]),
        }
        for r in _doc_csv("khao_sat_kich_thuoc.csv")
    ]

    bieu_do_mau = [
        {
            "he_mau": r["he_mau"],
            "so_khoang_B": _so_nguyen(r["so_khoang_B"]),
            "so_chieu_goc": _so_nguyen(r["so_chieu_goc"]),
            "che_do": r["che_do"],
            "k_pca": _so_nguyen(r["k_pca"]),
            "phuong_sai_tich_luy": _so_thuc(r["phuong_sai_tich_luy"]),
            "macro_f1": _so_thuc(r["macro_f1"]),
            "accuracy": _so_thuc(r["accuracy"]),
            "top3_accuracy": _so_thuc(r["top3_accuracy"]),
            "thoi_gian_giay": _so_thuc(r["thoi_gian_giay"]),
        }
        for r in _doc_csv("khao_sat_bieu_do_mau.csv")
    ]

    test_cuoi = [
        {
            "nhanh": r["nhanh"],
            "mo_hinh": r["mo_hinh"],
            "k_chon_tu_val": _so_nguyen(r["k_chon_tu_val"]),
            "k_mau": _so_nguyen(r["k_mau"]),
            "val_macro_f1": _so_thuc(r["val_macro_f1"]),
            "test_macro_f1": _so_thuc(r["test_macro_f1"]),
            "test_accuracy": _so_thuc(r["test_accuracy"]),
            "test_top3_accuracy": _so_thuc(r["test_top3_accuracy"]),
            "thoi_gian_giay": _so_thuc(r["thoi_gian_giay"]),
        }
        for r in _doc_csv("ket_qua_test_cuoi_cung.csv")
    ]

    test_b8 = [
        {
            "nhanh": r["nhanh"],
            "kien_truc": r["kien_truc"],
            "che_do": r["che_do"],
            "k": _so_nguyen(r["k"]),
            "val_tieu_chi": r["val_tieu_chi"],
            "test_tang1_acc": _so_thuc(r["test_tang1_acc"]),
            "test_oracle_tang2_f1": _so_thuc(r["test_oracle_tang2_f1"]),
            "test_macro_f1": _so_thuc(r["test_macro_f1"]),
            "test_accuracy": _so_thuc(r["test_accuracy"]),
            "test_top3": _so_thuc(r["test_top3"]),
            "test_loi_phan_cap": _so_thuc(r["test_loi_phan_cap"]),
            "test_nham_noi_nhom": _so_thuc(r["test_nham_noi_nhom"]),
            "test_nham_xuyen_nhom": _so_thuc(r["test_nham_xuyen_nhom"]),
        }
        for r in _doc_csv("ket_qua_test_mo_rong_b8.csv")
    ]

    mo_rong_phan_tang = [
        {
            "nhanh": r["nhanh"],
            "kien_truc": r["kien_truc"],
            "che_do": r["che_do"],
            "k": _so_nguyen(r["k"]),
            "tang1_acc": _so_thuc(r["tang1_acc"]),
            "oracle_tang2_macro_f1": _so_thuc(r["oracle_tang2_macro_f1"]),
            "end2end_macro_f1": _so_thuc(r["end2end_macro_f1"]),
            "end2end_acc": _so_thuc(r["end2end_acc"]),
            "end2end_top3": _so_thuc(r["end2end_top3"]),
            "loi_phan_cap": _so_thuc(r["loi_phan_cap"]),
            "so_mau_soft_cuu_duoc": _so_nguyen(r["so_mau_soft_cuu_duoc"]),
        }
        for r in _doc_csv("mo_rong_phan_tang.csv")
    ]

    kho_mh = lay_kho_mo_hinh()
    f1_theo_lop = []
    for r in _doc_csv("so_sanh_f1_theo_lop.csv"):
        lop = r["lop"]
        cid = kho_mh.lop_sang_id.get(lop, -1)
        ma_nhom = kho_mh.ten_nhom_cha[int(kho_mh.lop_sang_nhom_cha[cid])] if cid >= 0 else ""
        f1_theo_lop.append(
            {
                "lop": lop,
                "ma_nhom": ma_nhom,
                "ten_nhom_cha": TEN_NHOM_CHA_VI.get(ma_nhom, ma_nhom),
                "so_mau_val": _so_nguyen(r["so_mau_val"]),
                "f1_pixel": _so_thuc(r["f1_pixel"]),
                "f1_color": _so_thuc(r["f1_color"]),
                "f1_ghep": _so_thuc(r["f1_ghep"]),
                "delta_color_tru_pixel": _so_thuc(r["delta_color_tru_pixel"]),
                "nhanh_thang": r["nhanh_thang"],
            }
        )

    best_test = max(test_cuoi, key=lambda x: x["test_macro_f1"] or -1.0)
    nhan_xet_chinh = [
        (
            f"Cấu hình tốt nhất trên tập Test là {best_test['nhanh']} + {best_test['mo_hinh']} "
            f"(Val macro-F1 = {best_test['val_macro_f1']:.4f}, Test macro-F1 = {best_test['test_macro_f1']:.4f}, "
            f"Top-3 = {best_test['test_top3_accuracy']:.4f})."
        ),
        (
            "Ghép chuẩn hóa phương sai (N3) vượt trội rõ rệt so với ghép thô không chuẩn hóa "
            "(Val macro-F1 Tâm lớp: 0.1782 vs 0.1422; McNemar p = 0.0395; Logistic Regression vượt HSV p = 0.000082)."
        ),
        (
            "Mô hình phân tầng 2 bậc (PCA+LDA riêng) nâng Tâm lớp tự viết trên cả 3 nhánh: "
            "Pixel 0.1061 → 0.1601, Màu HSV 0.1594 → 0.2087, Ghép chuẩn hóa 0.1693 → 0.2483 trên tập Test."
        ),
        (
            "Hệ màu HSV (B=32, 96 chiều) đạt macro-F1 cao hơn RGB (0.1525 vs 0.0928); "
            "kích thước 64×64 cân bằng tốt nhất giữa độ chính xác và thời gian SVD."
        ),
    ]

    return {
        "baseline": baseline,
        "hai_nhanh": hai_nhanh,
        "kiem_dinh": kiem_dinh,
        "kich_thuoc": kich_thuoc,
        "bieu_do_mau": bieu_do_mau,
        "test_cuoi": test_cuoi,
        "test_b8": test_b8,
        "mo_rong_phan_tang": mo_rong_phan_tang,
        "f1_theo_lop": f1_theo_lop,
        "nhan_xet_chinh": nhan_xet_chinh,
    }


@router.get("/tong-quan")
def lay_tong_quan_ket_qua() -> dict[str, Any]:
    """Trả về toàn bộ bảng thực nghiệm CSV phục vụ Màn hình 5."""
    return lay_du_lieu_tong_hop_ket_qua()


@router.get("/tai-csv")
def tai_tep_csv_goc(
    bang: str = Query(default="nhanh", description="Tên bảng: nhanh, test, kich_thuoc, kiem_dinh, bieu_do_mau, b8."),
) -> FileResponse:
    """Cho phép tải xuống tệp CSV kết quả gốc từ results/ theo allowlist an toàn."""
    ten_tep = BANG_SANG_TEP_CSV.get(bang.strip().lower())
    if ten_tep is None:
        raise HTTPException(
            status_code=400,
            detail=f"Tham số 'bang' không hợp lệ. Chọn một trong: {sorted(BANG_SANG_TEP_CSV.keys())}",
        )
    duong_dan = (THU_MUC_KET_QUA / ten_tep).resolve()
    if not duong_dan.is_relative_to(THU_MUC_KET_QUA.resolve()) or not duong_dan.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tệp '{ten_tep}'.")
    return FileResponse(duong_dan, media_type="text/csv", filename=ten_tep)


@lru_cache(maxsize=6)
def _lay_pca_va_tam_lop_mau(he_mau: str, so_khoang_B: int) -> tuple[PCATuViet, BoPhanLopTamLop]:
    """Lấy hoặc khớp nhanh bộ PCA và Tâm lớp cho cặp (he_mau, so_khoang_B) trên Train sạch."""
    kho_mh = lay_kho_mo_hinh()
    if he_mau == HE_MAU_MAC_DINH and so_khoang_B == SO_KHOANG_MAC_DINH:
        return kho_mh.pca_mau, kho_mh.tam_lop["bieu_do_mau"]

    kho_dl = lay_kho_du_lieu()
    X_tr = kho_dl.tap_du_lieu["train"]["X"]
    y_tr = kho_dl.tap_du_lieu["train"]["y"]
    H_tr = trich_bieu_do_mau_tap(X_tr, B=so_khoang_B, he=he_mau)
    tran = 3 * so_khoang_B - 3
    pca_m = PCATuViet(so_chieu=tran).fit(H_tr)
    Z_tr = pca_m.transform(H_tr)
    bo_tl = BoPhanLopTamLop().fit(Z_tr, y_tr)
    return pca_m, bo_tl


@lru_cache(maxsize=1)
def lay_du_lieu_phan_cap_va_b8() -> dict[str, Any]:
    """Đọc cây phả hệ 36 lớp, ánh xạ 6 nhóm cha và đối chiếu Phẳng vs Phân tầng 2 bậc."""
    kho_dl = lay_kho_du_lieu()
    kho_mh = lay_kho_mo_hinh()

    tep_cay = THU_MUC_KET_QUA / "cay_phan_cap_36_lop.npz"
    if not tep_cay.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy results/cay_phan_cap_36_lop.npz.")

    with np.load(tep_cay, allow_pickle=True) as npz:
        ten_lop_cay = [str(x) for x in npz["ten_lop"]]
        z_pixel = np.asarray(npz["Z_pixel"], dtype=np.float64)
        z_color = np.asarray(npz["Z_color"], dtype=np.float64)
        k_px_opt = int(npz["k_pixel_toi_uu"])
        k_mau_opt = int(npz["k_color_toi_uu"])

    tong_quan_kq = lay_du_lieu_tong_hop_ket_qua()
    f1_map = {r["lop"]: r for r in tong_quan_kq["f1_theo_lop"]}

    # Đánh giá trên tập Test (436 ảnh) theo từng nhóm cha để người dùng đối chiếu Flat vs B8 Hard vs B8 Soft.
    test_obj = kho_dl.tap_du_lieu["test"]
    X_te = test_obj["X"]
    y_te = test_obj["y"].astype(np.int64)
    y_cha_true = kho_mh.lop_sang_nhom_cha[y_te]

    X_te_px = X_te.reshape(X_te.shape[0], -1).astype(np.float32)
    H_te = trich_dac_trung_tap_test_mau(X_te)
    z_te_px = kho_mh.pca_pixel.transform(X_te_px)
    z_te_mau = kho_mh.pca_mau.transform(H_te)
    z_te_ghep = np.hstack(
        [
            z_te_px / np.float32(kho_mh.scale_pca_px),
            z_te_mau / np.float32(kho_mh.scale_pca_mau),
        ]
    ).astype(np.float32)
    g_te_b8 = np.hstack(
        [
            X_te_px / np.float32(kho_mh.scale_b8_px),
            H_te / np.float32(kho_mh.scale_b8_mau),
        ]
    ).astype(np.float32)

    y_pred_flat = kho_mh.tam_lop["ghep_chuan_hoa"].predict(z_te_ghep)
    bo_b8 = kho_mh.phan_tang_b8["ghep_chuan_hoa"]
    r_hat_t1 = bo_b8.predict_tang1(g_te_b8)
    y_pred_hard, _ = bo_b8._predict_hard_va_diem(g_te_b8)
    y_pred_soft = np.argmax(bo_b8.predict_proba_36(g_te_b8), axis=1).astype(np.int64)

    ds_nhom: list[dict[str, Any]] = []
    tom_tat_theo_nhom: list[dict[str, Any]] = []
    for nhom_id, ma_nhom in enumerate(kho_mh.ten_nhom_cha):
        mau_hex, ky_hieu = MAU_VA_KY_HIEU_NHOM[ma_nhom]
        ds_con = CAY_NHAN_2_BAC[ma_nhom]
        mask = y_cha_true == nhom_id
        n_mau = int(np.sum(mask))

        # Cặp nhầm nội nhóm thường gặp nhất khi dùng B8 Hard.
        cap_nham: dict[tuple[str, str], int] = {}
        for idx_s in np.flatnonzero(mask):
            yt = int(y_te[idx_s])
            yp = int(y_pred_hard[idx_s])
            if yt != yp and int(kho_mh.lop_sang_nhom_cha[yp]) == nhom_id:
                key = (kho_mh.ten_lop[yt], kho_mh.ten_lop[yp])
                cap_nham[key] = cap_nham.get(key, 0) + 1
        top_nham = [
            {"that": k[0], "du_doan": k[1], "so_lan": v}
            for k, v in sorted(cap_nham.items(), key=lambda x: (-x[1], x[0]))[:4]
        ]

        ds_nhom.append(
            {
                "nhom_id": nhom_id,
                "ma_nhom": ma_nhom,
                "ten_hien_thi": TEN_NHOM_CHA_VI[ma_nhom],
                "mau": mau_hex,
                "ky_hieu": ky_hieu,
                "so_lop": len(ds_con),
                "ds_lop": ds_con,
            }
        )
        tom_tat_theo_nhom.append(
            {
                "nhom_id": nhom_id,
                "ma_nhom": ma_nhom,
                "ten_hien_thi": TEN_NHOM_CHA_VI[ma_nhom],
                "mau": mau_hex,
                "ky_hieu": ky_hieu,
                "so_lop": len(ds_con),
                "so_mau_test": n_mau,
                "flat_acc": round(float(np.mean(y_pred_flat[mask] == y_te[mask])), 4) if n_mau else 0.0,
                "b8_tang1_acc": round(float(np.mean(r_hat_t1[mask] == y_cha_true[mask])), 4) if n_mau else 0.0,
                "b8_hard_acc": round(float(np.mean(y_pred_hard[mask] == y_te[mask])), 4) if n_mau else 0.0,
                "b8_soft_acc": round(float(np.mean(y_pred_soft[mask] == y_te[mask])), 4) if n_mau else 0.0,
                "cap_nham_noi_nhom": top_nham,
            }
        )

    lop_info: dict[str, dict[str, Any]] = {}
    for cid, ten in enumerate(kho_mh.ten_lop):
        nhom_id = int(kho_mh.lop_sang_nhom_cha[cid])
        ma_nhom = kho_mh.ten_nhom_cha[nhom_id]
        mau_hex, ky_hieu = MAU_VA_KY_HIEU_NHOM[ma_nhom]
        f1_row = f1_map.get(ten, {})
        lop_info[ten] = {
            "lop_id": cid,
            "lop": ten,
            "nhom_id": nhom_id,
            "ma_nhom": ma_nhom,
            "ten_nhom_cha": TEN_NHOM_CHA_VI[ma_nhom],
            "mau": mau_hex,
            "ky_hieu": ky_hieu,
            "f1_pixel": f1_row.get("f1_pixel"),
            "f1_color": f1_row.get("f1_color"),
            "f1_ghep": f1_row.get("f1_ghep"),
            "nhanh_thang": f1_row.get("nhanh_thang"),
        }

    return {
        "ds_nhom": ds_nhom,
        "lop_info": lop_info,
        "cay": {
            "ten_lop": ten_lop_cay,
            "pixel": {"k_toi_uu": k_px_opt, "linkage": np.round(z_pixel, 5).tolist()},
            "bieu_do_mau": {"k_toi_uu": k_mau_opt, "linkage": np.round(z_color, 5).tolist()},
        },
        "tom_tat_theo_nhom": tom_tat_theo_nhom,
        "bang_b8_test": tong_quan_kq["test_b8"],
        "bang_b8_val": tong_quan_kq["mo_rong_phan_tang"],
    }


def trich_dac_trung_tap_test_mau(X_4d: np.ndarray) -> np.ndarray:
    """Trích ma trận biểu đồ màu HSV B=32 cho toàn bộ mảng ảnh (N, H, W, 3)."""
    return trich_bieu_do_mau_tap(X_4d, B=SO_KHOANG_MAC_DINH, he=HE_MAU_MAC_DINH).astype(np.float32)


@router.get("/phan-cap")
def lay_cay_phan_cap() -> dict[str, Any]:
    """Trả về cây gom cụm 36 lớp, ánh xạ 6 nhóm cha và đối chiếu Phẳng vs Phân tầng 2 bậc."""
    return lay_du_lieu_phan_cap_va_b8()


@router.get("/song-song-anh")
def phan_tich_song_song_mot_anh(
    tap: str = Query(default="test", description="Tập ảnh: test hoặc val."),
    lop: str | None = Query(default="pomegranate", description="Tên lớp hoặc 'tat_ca'."),
    chi_so: int = Query(default=0, ge=0),
    k_pixel: int = Query(default=100, ge=1, le=200),
    k_color: int = Query(default=93, ge=1, le=93),
    he_mau: str = Query(default="hsv", description="Hệ màu nhánh 2: hsv hoặc rgb."),
    so_khoang_B: int = Query(default=32, description="Số khoang B mỗi kênh: 8, 16 hoặc 32."),
    che_do_b8: str = Query(default="hard", description="Chế độ phân tầng 2 bậc ưu tiên: hard hoặc soft."),
) -> dict[str, Any]:
    """Chạy song song 2 nhánh đặc trưng và nhánh phân tầng 2 bậc trên cùng 1 tấm ảnh."""
    tap_chuan = tap.strip().lower()
    he_mau_chuan = he_mau.strip().lower()
    if tap_chuan not in ("test", "val"):
        raise HTTPException(status_code=400, detail="Tham số 'tap' chỉ chấp nhận 'test' hoặc 'val'.")
    if he_mau_chuan not in ("hsv", "rgb"):
        raise HTTPException(status_code=400, detail="Tham số 'he_mau' phải là 'hsv' hoặc 'rgb'.")
    if so_khoang_B not in (8, 16, 32):
        raise HTTPException(status_code=400, detail="Tham số 'so_khoang_B' phải thuộc {8, 16, 32}.")
    if che_do_b8 not in ("hard", "soft"):
        raise HTTPException(status_code=400, detail="Tham số 'che_do_b8' phải là 'hard' hoặc 'soft'.")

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
    nhom_that_id = int(kho_mh.lop_sang_nhom_cha[nhan_id])
    ma_nhom_that = kho_mh.ten_nhom_cha[nhom_that_id]
    rong, cao = int(tap_obj["sizes"][vi_tri, 0]), int(tap_obj["sizes"][vi_tri, 1])

    # Nhánh 1: Điểm ảnh thô + tái tạo tại k_pixel
    pca_px = kho_mh.pca_pixel
    assert pca_px.components_ is not None and pca_px.mean_ is not None and pca_px.cumulative_variance_ratio_ is not None
    k_px_dung = min(k_pixel, pca_px.components_.shape[0])
    x_px = anh_64.reshape(1, -1).astype(np.float32)
    z_px = pca_px.transform(x_px, k=k_px_dung)
    x_px_hat = pca_px.inverse_transform(z_px, k=k_px_dung)

    bo_tl_px = BoPhanLopTamLop()
    bo_tl_px.classes_ = kho_mh.tam_lop["pixel"].classes_
    bo_tl_px.centroids_ = kho_mh.tam_lop["pixel"].centroids_[:, :k_px_dung]  # type: ignore[index]
    p_px = bo_tl_px.predict_proba(z_px)[0]
    ord_px = np.argsort(-p_px, kind="mergesort")
    top3_px = [
        {"lop": kho_mh.ten_lop[int(i)], "xac_suat": round(float(p_px[i]), 4)}
        for i in ord_px[:3]
    ]

    anh_hat = np.clip(x_px_hat.reshape(KICH_THUOC_ANH, KICH_THUOC_ANH, 3), 0.0, 1.0)
    phan_du = np.clip(np.abs(x_px - x_px_hat).reshape(KICH_THUOC_ANH, KICH_THUOC_ANH, 3) * 3.0, 0.0, 1.0)
    rmse_px = float(np.sqrt(np.mean((x_px - x_px_hat) ** 2, dtype=np.float64)))

    # Nhánh 2: Biểu đồ màu (HSV/RGB, B in {8, 16, 32}) + tái tạo tại k_color
    pca_mau, bo_tl_mau_goc = _lay_pca_va_tam_lop_mau(he_mau_chuan, so_khoang_B)
    assert pca_mau.components_ is not None and pca_mau.mean_ is not None and pca_mau.cumulative_variance_ratio_ is not None
    tran_k_mau = 3 * so_khoang_B - 3
    k_mau_dung = min(k_color, tran_k_mau, pca_mau.components_.shape[0])
    x_mau = bieu_do_mau(anh_64, B=so_khoang_B, he=he_mau_chuan).reshape(1, -1).astype(np.float32)
    z_mau = pca_mau.transform(x_mau, k=k_mau_dung)
    x_mau_hat = pca_mau.inverse_transform(z_mau, k=k_mau_dung)

    bo_tl_mau = BoPhanLopTamLop()
    bo_tl_mau.classes_ = bo_tl_mau_goc.classes_
    bo_tl_mau.centroids_ = bo_tl_mau_goc.centroids_[:, :k_mau_dung]  # type: ignore[index]
    p_mau = bo_tl_mau.predict_proba(z_mau)[0]
    ord_mau = np.argsort(-p_mau, kind="mergesort")
    top3_mau = [
        {"lop": kho_mh.ten_lop[int(i)], "xac_suat": round(float(p_mau[i]), 4)}
        for i in ord_mau[:3]
    ]
    rmse_mau = float(np.sqrt(np.mean((x_mau - x_mau_hat) ** 2, dtype=np.float64)))

    # Nhánh 3: Đối chiếu Phẳng vs Phân tầng B8 (Hard & Soft) trên ghép chuẩn hóa
    dac_trung = trich_dac_trung_mot_anh(anh_64, kho_mh)
    z_ghep = dac_trung["z_ghep_chuan_hoa"]
    g_b8 = dac_trung["raw_ghep_chuan_hoa"]

    p_flat_tl = kho_mh.tam_lop["ghep_chuan_hoa"].predict_proba(z_ghep)[0]
    flat_tl_id = int(np.argmax(p_flat_tl))
    p_flat_lr = kho_mh.logreg["ghep_chuan_hoa"].predict_proba(z_ghep)[0]
    flat_lr_id = int(np.argmax(p_flat_lr))

    bo_b8 = kho_mh.phan_tang_b8["ghep_chuan_hoa"]
    assert bo_b8.bo_tang1_ is not None
    p_t1 = bo_b8.bo_tang1_.predict_proba(bo_b8._dac_trung_tang1(g_b8))[0]
    nhom_t1_id = int(np.argmax(p_t1))
    ma_nhom_t1 = bo_b8.ten_nhom_cha[nhom_t1_id]
    ds_nhom_t1 = [
        {
            "nhom_id": int(i),
            "ma_nhom": bo_b8.ten_nhom_cha[int(i)],
            "ten_hien_thi": TEN_NHOM_CHA_VI[bo_b8.ten_nhom_cha[int(i)]],
            "xac_suat": round(float(p_t1[int(i)]), 4),
        }
        for i in np.argsort(-p_t1)
    ]

    # B8 Hard: chỉ xét nhánh được chọn ở Tầng 1
    bo_r = bo_b8.bo_nhanh_[nhom_t1_id]
    assert bo_r.classes_ is not None
    p_r = bo_r.predict_proba(bo_b8._dac_trung_nhanh(g_b8, nhom_t1_id))[0]
    p_hard_36 = np.zeros(len(kho_mh.ten_lop), dtype=np.float64)
    p_hard_36[bo_r.classes_] = p_r
    ord_hard = np.argsort(-p_hard_36, kind="mergesort")
    top3_hard = [
        {"lop": kho_mh.ten_lop[int(i)], "xac_suat": round(float(p_hard_36[int(i)]), 4)}
        for i in ord_hard[:3]
    ]

    # B8 Soft: nhân xác suất dọc đường P(r|x) * P(c|r, x)
    p_soft_36 = bo_b8.predict_proba_36(g_b8)[0]
    ord_soft = np.argsort(-p_soft_36, kind="mergesort")
    top3_soft = [
        {
            "lop": kho_mh.ten_lop[int(i)],
            "xac_suat": round(float(p_soft_36[int(i)]), 4),
            "ten_nhom_cha": TEN_NHOM_CHA_VI[kho_mh.ten_nhom_cha[int(kho_mh.lop_sang_nhom_cha[int(i)])]],
        }
        for i in ord_soft[:3]
    ]

    return {
        "tap": tap_chuan,
        "chi_so_trong_bo_loc": chi_so % len(chi_so_loc),
        "tong_anh_trong_bo_loc": int(len(chi_so_loc)),
        "nhan_that": nhan_that,
        "ma_nhom_that": ma_nhom_that,
        "ten_nhom_that": TEN_NHOM_CHA_VI[ma_nhom_that],
        "kich_thuoc_goc": f"{rong}×{cao}",
        "anh_goc_64_b64": _mang_sang_png_b64(anh_64),
        "anh_tb_lop_b64": kho_dl.anh_tb_lop_b64[nhan_that],
        "nhanh_pixel": {
            "k": k_px_dung,
            "phuong_sai_tich_luy": round(float(pca_px.cumulative_variance_ratio_[k_px_dung - 1]), 4),
            "rmse": round(rmse_px, 4),
            "anh_tai_tao_b64": _mang_sang_png_b64(anh_hat),
            "anh_phan_du_b64": _mang_sang_png_b64(phan_du),
            "top3": top3_px,
            "dung_top1": top3_px[0]["lop"] == nhan_that,
        },
        "nhanh_mau": {
            "k": k_mau_dung,
            "tran_k_mau": tran_k_mau,
            "he_mau": he_mau_chuan,
            "so_khoang_B": so_khoang_B,
            "phuong_sai_tich_luy": round(float(pca_mau.cumulative_variance_ratio_[k_mau_dung - 1]), 4),
            "rmse": round(rmse_mau, 5),
            "hist_goc": np.round(x_mau[0].astype(np.float64), 5).tolist(),
            "hist_tai_tao": np.round(np.clip(x_mau_hat[0], 0.0, 1.0).astype(np.float64), 5).tolist(),
            "top3": top3_mau,
            "dung_top1": top3_mau[0]["lop"] == nhan_that,
        },
        "quyet_dinh_b8": {
            "che_do_chon": che_do_b8,
            "flat_tam_lop": {
                "top1_lop": kho_mh.ten_lop[flat_tl_id],
                "xac_suat": round(float(p_flat_tl[flat_tl_id]), 4),
                "dung_top1": kho_mh.ten_lop[flat_tl_id] == nhan_that,
            },
            "flat_logreg": {
                "top1_lop": kho_mh.ten_lop[flat_lr_id],
                "xac_suat": round(float(p_flat_lr[flat_lr_id]), 4),
                "dung_top1": kho_mh.ten_lop[flat_lr_id] == nhan_that,
            },
            "tang1": {
                "ma_nhom": ma_nhom_t1,
                "ten_hien_thi": TEN_NHOM_CHA_VI[ma_nhom_t1],
                "xac_suat": round(float(p_t1[nhom_t1_id]), 4),
                "dung_nhom": ma_nhom_t1 == ma_nhom_that,
                "ds_nhom": ds_nhom_t1,
            },
            "b8_hard": {
                "top1_lop": top3_hard[0]["lop"],
                "xac_suat": top3_hard[0]["xac_suat"],
                "top3": top3_hard,
                "dung_top1": top3_hard[0]["lop"] == nhan_that,
            },
            "b8_soft": {
                "top1_lop": top3_soft[0]["lop"],
                "xac_suat": top3_soft[0]["xac_suat"],
                "top3": top3_soft,
                "dung_top1": top3_soft[0]["lop"] == nhan_that,
            },
        },
    }
