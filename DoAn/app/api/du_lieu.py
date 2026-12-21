"""Router API cho Màn hình 1: Tổng quan & Khám phá dữ liệu (nạp trực tiếp từ data/ và results/)."""

from __future__ import annotations

import base64
from collections import defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
import io
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
import numpy as np
from PIL import Image

from data.dac_trung import rgb_sang_hsv
from data.tien_xu_ly import nap_du_lieu_cache
from experiments.cau_hinh import (
    CACH_THU_NHO,
    KICH_THUOC_ANH,
    NGUONG_DHASH_GAN_TRUNG,
    NGUONG_MAE_GAN_TRUNG,
    THU_MUC_DU_LIEU_THO,
    THU_MUC_GOC,
    THU_MUC_KET_QUA,
    TY_LE_TEST,
    TY_LE_TRAIN,
    TY_LE_VAL,
)
from models.mo_rong_phan_tang import (
    BIEN_LUAN_CA_GIAP_RANH,
    CAY_NHAN_2_BAC,
    tao_anh_xa_cay_nhan,
)

router = APIRouter(prefix="/api/du-lieu", tags=["Khám phá dữ liệu"])

THONG_TIN_NHOM_CHA: dict[str, dict[str, str]] = {
    "qua_thit_va_mong": {
        "ten_hien_thi": "Quả thịt & quả mọng",
        "mo_ta": "Quả ăn tươi khối tròn/chùm, nhiều cặp vỏ-ruột tương phản sắc độ.",
    },
    "qua_nhiet_doi_va_cam_chanh": {
        "ten_hien_thi": "Quả nhiệt đới & cam chanh",
        "mo_ta": "Phổ sắc tố vàng–cam rực rỡ chủ đạo, hình dạng đặc trưng.",
    },
    "rau_an_la_va_hoa": {
        "ten_hien_thi": "Rau ăn lá & hoa cải",
        "mo_ta": "Tập trung sắc lục trung tính, cấu trúc lá/bông xếp lớp.",
    },
    "cu_re_va_hanh_toi": {
        "ten_hien_thi": "Củ, rễ & hành tỏi",
        "mo_ta": "Củ rễ và thân hành dưới đất, phổ nâu/trắng/cam/đỏ tím.",
    },
    "ho_ot_va_gia_vi_cay": {
        "ten_hien_thi": "Họ ớt & gia vị cay",
        "mo_ta": "Nhóm ớt ngọt, ớt cay và bột ớt đỏ có độ trùng màu cao.",
    },
    "qua_nau_an_va_hat_dau": {
        "ten_hien_thi": "Quả nấu ăn & hạt đậu",
        "mo_ta": "Quả dùng chế biến nấu ăn, bắp ngô và nhóm đậu hạt.",
    },
}


def _mang_sang_data_url_png(anh_float: np.ndarray) -> str:
    arr = np.clip(np.asarray(anh_float, dtype=np.float32) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    bo_dem = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(bo_dem, format="PNG")
    ma_hoa = base64.b64encode(bo_dem.getvalue()).decode("ascii")
    return f"data:image/png;base64,{ma_hoa}"


def _hsv_sang_hex(h_deg: float, s: float, v: float) -> str:
    h_norm = (h_deg % 360.0) / 60.0
    c = v * s
    x = c * (1.0 - abs((h_norm % 2.0) - 1.0))
    m = v - c
    if h_norm < 1.0:
        r1, g1, b1 = c, x, 0.0
    elif h_norm < 2.0:
        r1, g1, b1 = x, c, 0.0
    elif h_norm < 3.0:
        r1, g1, b1 = 0.0, c, x
    elif h_norm < 4.0:
        r1, g1, b1 = 0.0, x, c
    elif h_norm < 5.0:
        r1, g1, b1 = x, 0.0, c
    else:
        r1, g1, b1 = c, 0.0, x
    r = int(round(np.clip((r1 + m) * 255.0, 0.0, 255.0)))
    g = int(round(np.clip((g1 + m) * 255.0, 0.0, 255.0)))
    b = int(round(np.clip((b1 + m) * 255.0, 0.0, 255.0)))
    return f"#{r:02X}{g:02X}{b:02X}"


def _tinh_hsv_trung_binh(X_anh: np.ndarray) -> tuple[float, float, float, str]:
    hsv = rgb_sang_hsv(X_anh)
    goc = 2.0 * np.pi * hsv[..., 0].astype(np.float64)
    h_rad = float(np.arctan2(np.mean(np.sin(goc)), np.mean(np.cos(goc))) % (2.0 * np.pi))
    h_deg = h_rad * 180.0 / np.pi
    s_tb = float(np.mean(hsv[..., 1], dtype=np.float64))
    v_tb = float(np.mean(hsv[..., 2], dtype=np.float64))
    return h_deg, s_tb, v_tb, _hsv_sang_hex(h_deg, s_tb, v_tb)


@dataclass
class KhoDuLieuM1:
    kpi: dict[str, Any]
    ds_nhom_cha: list[dict[str, Any]]
    ds_lop: list[dict[str, Any]]
    tom_tat_min_max: dict[str, Any]
    ten_lop: list[str]
    lop_sang_id: dict[str, int]
    tap_du_lieu: dict[str, dict[str, np.ndarray]]
    anh_tb_lop_b64: dict[str, str]
    anh_tb_toan_tap_b64: str
    dac_trung_theo_lop: dict[str, dict[str, Any]]
    allowlist_duong_dan: set[str]


@lru_cache(maxsize=1)
def lay_kho_du_lieu() -> KhoDuLieuM1:
    """Nạp cache 64x64 và bảng kiểm kê từ results/, giữ nhẹ trên RAM phục vụ Màn hình 1."""
    cache = nap_du_lieu_cache()
    ten_lop = [str(x) for x in cache["ten_lop"]]
    lop_sang_id = {ten: idx for idx, ten in enumerate(ten_lop)}

    ten_nhom_cha, lop_sang_nhom_id, _ = tao_anh_xa_cay_nhan(ten_lop, CAY_NHAN_2_BAC)

    with (THU_MUC_KET_QUA / "kiem_ke_lop.csv").open("r", encoding="utf-8") as f:
        hang_kiem_ke = list(csv.DictReader(f))
    kiem_ke_theo_lop = {r["lop"]: r for r in hang_kiem_ke}

    hash_xung_dot: set[str] = set()
    cum_gan_trung: set[str] = set()
    su_kien_trung: dict[str, int] = defaultdict(int)
    with (THU_MUC_KET_QUA / "kiem_ke_trung_lap.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            loai = r["loai_su_kien"]
            su_kien_trung[loai] += 1
            if loai == "xung_dot_nhan":
                hash_xung_dot.add(r["hash_hoac_cum"])
            elif loai == "cum_gan_trung":
                cum_gan_trung.add(r["hash_hoac_cum"])

    X_tr = cache["X_train"]
    y_tr = cache["y_train"].astype(np.int64)
    X_val = cache["X_val"]
    y_val = cache["y_val"].astype(np.int64)
    X_te = cache["X_test"]
    y_te = cache["y_test"].astype(np.int64)

    sizes_all = np.concatenate([cache["sizes_train"], cache["sizes_val"], cache["sizes_test"]], axis=0)
    y_all = np.concatenate([y_tr, y_val, y_te], axis=0)

    anh_tb_toan_tap_b64 = _mang_sang_data_url_png(X_tr.mean(axis=0))
    anh_tb_lop_b64: dict[str, str] = {}
    dac_trung_theo_lop: dict[str, dict[str, Any]] = {}
    ds_lop: list[dict[str, Any]] = []

    dem_lop_theo_nhom: dict[str, int] = defaultdict(int)
    dem_anh_sach_theo_nhom: dict[str, int] = defaultdict(int)

    for lop_id, lop in enumerate(ten_lop):
        kk = kiem_ke_theo_lop[lop]
        ma_nhom = ten_nhom_cha[int(lop_sang_nhom_id[lop_id])]
        thong_tin_nhom = THONG_TIN_NHOM_CHA[ma_nhom]

        mask_tr = y_tr == lop_id
        anh_lop_tr = X_tr[mask_tr]
        anh_tb_b64 = _mang_sang_data_url_png(anh_lop_tr.mean(axis=0))
        anh_tb_lop_b64[lop] = anh_tb_b64

        h_deg, s_tb, v_tb, mau_hex = _tinh_hsv_trung_binh(anh_lop_tr)
        kt_lop = sizes_all[y_all == lop_id]
        w_med = int(round(float(np.median(kt_lop[:, 0]))))
        h_med = int(round(float(np.median(kt_lop[:, 1]))))
        w_min, w_max = int(kt_lop[:, 0].min()), int(kt_lop[:, 0].max())
        h_min, h_max = int(kt_lop[:, 1].min()), int(kt_lop[:, 1].max())

        ghi_chu_hinh_thai = BIEN_LUAN_CA_GIAP_RANH.get(lop, thong_tin_nhom["mo_ta"])

        tr_sach = int(kk["train_sach"])
        va_sach = int(kk["val_sach"])
        te_sach = int(kk["test_sach"])
        hop_le = int(kk["hop_le_duy_nhat"])
        tong_goc = int(kk["kaggle_tong_goc"])
        bi_loai = tong_goc - hop_le

        dem_lop_theo_nhom[ma_nhom] += 1
        dem_anh_sach_theo_nhom[ma_nhom] += hop_le

        ban_ghi = {
            "lop": lop,
            "lop_id": lop_id,
            "nhom_cha": ma_nhom,
            "ten_nhom_cha": thong_tin_nhom["ten_hien_thi"],
            "kaggle_train_goc": int(kk["kaggle_train_goc"]),
            "kaggle_val_goc": int(kk["kaggle_val_goc"]),
            "kaggle_test_goc": int(kk["kaggle_test_goc"]),
            "kaggle_tong_goc": tong_goc,
            "anh_hong": int(kk["anh_hong"]),
            "trung_chinh_xac_loai": int(kk["trung_chinh_xac_loai"]),
            "xung_dot_nhan_loai": int(kk["xung_dot_nhan_loai"]),
            "tong_bi_loai": bi_loai,
            "hop_le_duy_nhat": hop_le,
            "train_sach": tr_sach,
            "val_sach": va_sach,
            "test_sach": te_sach,
            "h_trung_binh_do": round(h_deg, 1),
            "s_trung_binh": round(s_tb, 3),
            "v_trung_binh": round(v_tb, 3),
            "mau_hex_trung_binh": mau_hex,
            "kich_thuoc_goc_trung_vi": f"{w_med}×{h_med}",
            "mien_rong": [w_min, w_max],
            "mien_cao": [h_min, h_max],
            "ghi_chu": ghi_chu_hinh_thai,
        }
        ds_lop.append(ban_ghi)
        dac_trung_theo_lop[lop] = {
            "lop": lop,
            "nhom_cha": ma_nhom,
            "ten_nhom_cha": thong_tin_nhom["ten_hien_thi"],
            "h_trung_binh_do": ban_ghi["h_trung_binh_do"],
            "s_trung_binh": ban_ghi["s_trung_binh"],
            "v_trung_binh": ban_ghi["v_trung_binh"],
            "mau_hex_trung_binh": mau_hex,
            "kich_thuoc_goc_trung_vi": ban_ghi["kich_thuoc_goc_trung_vi"],
            "mien_rong": [w_min, w_max],
            "mien_cao": [h_min, h_max],
            "train_sach": tr_sach,
            "val_sach": va_sach,
            "test_sach": te_sach,
            "hop_le_duy_nhat": hop_le,
            "ghi_chu": ghi_chu_hinh_thai,
        }

    tong_goc_all = sum(x["kaggle_tong_goc"] for x in ds_lop)
    tong_train_goc = sum(x["kaggle_train_goc"] for x in ds_lop)
    tong_val_goc = sum(x["kaggle_val_goc"] for x in ds_lop)
    tong_test_goc = sum(x["kaggle_test_goc"] for x in ds_lop)
    tong_trung_loai = sum(x["trung_chinh_xac_loai"] for x in ds_lop)
    tong_xung_dot_loai = sum(x["xung_dot_nhan_loai"] for x in ds_lop)
    tong_anh_hong = sum(x["anh_hong"] for x in ds_lop)
    tong_bi_loai = tong_trung_loai + tong_xung_dot_loai + tong_anh_hong
    tong_sach = sum(x["hop_le_duy_nhat"] for x in ds_lop)
    tong_train_sach = sum(x["train_sach"] for x in ds_lop)
    tong_val_sach = sum(x["val_sach"] for x in ds_lop)
    tong_test_sach = sum(x["test_sach"] for x in ds_lop)

    lop_it_nhat = min(ds_lop, key=lambda x: (x["hop_le_duy_nhat"], x["lop"]))
    lop_nhieu_nhat = max(ds_lop, key=lambda x: (x["hop_le_duy_nhat"], x["lop"]))

    kpi = {
        "tong_anh_goc": tong_goc_all,
        "kaggle_train_goc": tong_train_goc,
        "kaggle_val_goc": tong_val_goc,
        "kaggle_test_goc": tong_test_goc,
        "tong_bi_loai": tong_bi_loai,
        "ty_le_bi_loai_phan_tram": round(tong_bi_loai * 100.0 / tong_goc_all, 2),
        "trung_chinh_xac_loai": tong_trung_loai,
        "xung_dot_nhan_loai": tong_xung_dot_loai,
        "so_hash_xung_dot": len(hash_xung_dot),
        "so_cum_gan_trung": len(cum_gan_trung),
        "anh_hong": tong_anh_hong,
        "tong_anh_sach": tong_sach,
        "so_lop": len(ds_lop),
        "train_sach": tong_train_sach,
        "val_sach": tong_val_sach,
        "test_sach": tong_test_sach,
        "ty_le_chia_chuan": [round(TY_LE_TRAIN * 100), round(TY_LE_VAL * 100), round(TY_LE_TEST * 100)],
        "ty_le_chia_thuc_te": [
            round(tong_train_sach * 100.0 / tong_sach, 2),
            round(tong_val_sach * 100.0 / tong_sach, 2),
            round(tong_test_sach * 100.0 / tong_sach, 2),
        ],
        "ro_ri_giua_cac_tap": 0,
        "kich_thuoc_chuan": f"{KICH_THUOC_ANH}×{KICH_THUOC_ANH}",
        "so_chieu_pixel": KICH_THUOC_ANH * KICH_THUOC_ANH * 3,
        "cach_thu_nho": CACH_THU_NHO,
        "nguong_gan_trung": f"dHash <= {NGUONG_DHASH_GAN_TRUNG} & MAE <= {NGUONG_MAE_GAN_TRUNG:.2f}",
    }

    ds_nhom_cha = [
        {
            "ma_nhom": ma_nhom,
            "ten_hien_thi": THONG_TIN_NHOM_CHA[ma_nhom]["ten_hien_thi"],
            "mo_ta": THONG_TIN_NHOM_CHA[ma_nhom]["mo_ta"],
            "so_lop": dem_lop_theo_nhom[ma_nhom],
            "tong_anh_sach": dem_anh_sach_theo_nhom[ma_nhom],
        }
        for ma_nhom in ten_nhom_cha
    ]

    tom_tat_min_max = {
        "it_nhat": {
            "lop": lop_it_nhat["lop"],
            "hop_le_duy_nhat": lop_it_nhat["hop_le_duy_nhat"],
            "train_sach": lop_it_nhat["train_sach"],
        },
        "nhieu_nhat": {
            "lop": lop_nhieu_nhat["lop"],
            "hop_le_duy_nhat": lop_nhieu_nhat["hop_le_duy_nhat"],
            "train_sach": lop_nhieu_nhat["train_sach"],
        },
        "trung_vi_anh_sach": round(float(np.median([x["hop_le_duy_nhat"] for x in ds_lop])), 1),
    }

    tap_du_lieu = {
        "train": {
            "X": X_tr,
            "y": y_tr,
            "paths": cache["paths_train"],
            "sizes": cache["sizes_train"],
        },
        "val": {
            "X": X_val,
            "y": y_val,
            "paths": cache["paths_val"],
            "sizes": cache["sizes_val"],
        },
        "test": {
            "X": X_te,
            "y": y_te,
            "paths": cache["paths_test"],
            "sizes": cache["sizes_test"],
        },
    }

    allowlist_duong_dan: set[str] = set()
    for tap_ten in ("train", "val", "test"):
        for p in tap_du_lieu[tap_ten]["paths"]:
            allowlist_duong_dan.add(str(p))

    return KhoDuLieuM1(
        kpi=kpi,
        ds_nhom_cha=ds_nhom_cha,
        ds_lop=ds_lop,
        tom_tat_min_max=tom_tat_min_max,
        ten_lop=ten_lop,
        lop_sang_id=lop_sang_id,
        tap_du_lieu=tap_du_lieu,
        anh_tb_lop_b64=anh_tb_lop_b64,
        anh_tb_toan_tap_b64=anh_tb_toan_tap_b64,
        dac_trung_theo_lop=dac_trung_theo_lop,
        allowlist_duong_dan=allowlist_duong_dan,
    )


def _giai_quyet_duong_dan_anh_an_toan(duong_dan: str, allowlist: set[str]) -> Path:
    """Chặn path traversal và chỉ cho phép phục vụ ảnh thuộc danh sách tập dữ liệu sạch."""
    if not duong_dan or duong_dan not in allowlist:
        raise HTTPException(status_code=403, detail="Đường dẫn ảnh không nằm trong danh sách hợp lệ.")

    p_tuong_doi = Path(duong_dan)
    if p_tuong_doi.is_absolute() or ".." in p_tuong_doi.parts:
        raise HTTPException(status_code=403, detail="Đường dẫn ảnh không hợp lệ.")

    goc_tho = THU_MUC_DU_LIEU_THO.resolve()
    ung_vien = (goc_tho / p_tuong_doi).resolve()
    if not ung_vien.is_relative_to(goc_tho):
        ung_vien_tu_du_an = (THU_MUC_GOC.resolve() / p_tuong_doi).resolve()
        if ung_vien_tu_du_an.is_relative_to(goc_tho):
            ung_vien = ung_vien_tu_du_an
        else:
            raise HTTPException(status_code=403, detail="Từ chối truy cập ngoài thư mục dữ liệu.")

    if not ung_vien.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp ảnh gốc trên đĩa.")
    return ung_vien


@router.get("/tong-quan")
def lay_tong_quan_du_lieu() -> dict[str, Any]:
    """Trả về KPI tổng hợp, danh sách 6 nhóm nông sản và bảng kiểm kê 36 lớp."""
    kho = lay_kho_du_lieu()
    return {
        "kpi": kho.kpi,
        "ds_nhom_cha": kho.ds_nhom_cha,
        "ds_lop": kho.ds_lop,
        "tom_tat_min_max": kho.tom_tat_min_max,
        "co_anh_goc": (THU_MUC_DU_LIEU_THO / "train").is_dir(),
    }


@router.get("/mau-anh")
def lay_mau_anh(
    lop: str | None = Query(default=None, description="Tên lớp trong 36 lớp (bỏ trống hoặc 'tat_ca' để lấy đa lớp)."),
    tap: str = Query(default="train", description="Tập dữ liệu: train, val, test hoặc tat_ca."),
    so_luong: int = Query(default=12, ge=1, le=24, description="Số ảnh mẫu trả về (1..24)."),
    ngau_nhien: bool = Query(default=False, description="Lấy mẫu ngẫu nhiên thay vì theo thứ tự đầu tiên."),
) -> dict[str, Any]:
    """Trả về lưới ảnh mẫu 64x64 kèm đường dẫn ảnh gốc và ảnh trung bình của lớp."""
    kho = lay_kho_du_lieu()
    tap_chuan = tap.strip().lower()
    if tap_chuan not in ("train", "val", "test", "tat_ca"):
        raise HTTPException(status_code=400, detail="Tham số 'tap' phải thuộc: train, val, test, tat_ca.")

    lop_sach = None if lop is None or lop.strip() in ("", "tat_ca") else lop.strip()
    if lop_sach is not None and lop_sach not in kho.lop_sang_id:
        raise HTTPException(status_code=404, detail=f"Không tồn tại lớp '{lop_sach}' trong 36 lớp.")

    ds_tap = ("train", "val", "test") if tap_chuan == "tat_ca" else (tap_chuan,)
    bo_suu_tap: list[tuple[str, int]] = []
    for ten_tap in ds_tap:
        y_tap = kho.tap_du_lieu[ten_tap]["y"]
        if lop_sach is None:
            chi_so_tap = np.arange(len(y_tap), dtype=np.int64)
        else:
            chi_so_tap = np.flatnonzero(y_tap == kho.lop_sang_id[lop_sach])
        for idx in chi_so_tap:
            bo_suu_tap.append((ten_tap, int(idx)))

    tong_so = len(bo_suu_tap)
    if tong_so == 0:
        raise HTTPException(status_code=404, detail="Không có mẫu ảnh phù hợp với bộ lọc.")

    n_lay = min(so_luong, tong_so)
    if ngau_nhien:
        rng = np.random.default_rng()
        vi_tri = rng.choice(tong_so, size=n_lay, replace=False)
    elif lop_sach is None:
        # Khi xem toàn bộ 36 lớp lần đầu, rải đều qua các lớp khác nhau thay vì lặp 1 lớp.
        vi_tri = np.linspace(0, tong_so - 1, num=n_lay, dtype=np.int64)
    else:
        vi_tri = np.arange(n_lay, dtype=np.int64)

    mau_anh: list[dict[str, Any]] = []
    for pos in vi_tri:
        ten_tap, idx = bo_suu_tap[int(pos)]
        tap_obj = kho.tap_du_lieu[ten_tap]
        lop_ten = kho.ten_lop[int(tap_obj["y"][idx])]
        duong_dan = str(tap_obj["paths"][idx])
        rong, cao = int(tap_obj["sizes"][idx, 0]), int(tap_obj["sizes"][idx, 1])
        mau_anh.append(
            {
                "lop": lop_ten,
                "tap": ten_tap,
                "duong_dan": duong_dan,
                "kich_thuoc_goc": f"{rong}×{cao}",
                "rong_goc": rong,
                "cao_goc": cao,
                "kich_thuoc_chuan": f"{KICH_THUOC_ANH}×{KICH_THUOC_ANH}",
                "anh_64_b64": _mang_sang_data_url_png(tap_obj["X"][idx]),
                "anh_goc_url": f"/api/du-lieu/anh-goc?duong_dan={quote(duong_dan, safe='')}",
            }
        )

    if lop_sach is None:
        anh_tb = kho.anh_tb_toan_tap_b64
        dac_trung = {
            "lop": "Toàn bộ 36 lớp",
            "ten_nhom_cha": "6 nhóm nông sản",
            "h_trung_binh_do": None,
            "s_trung_binh": None,
            "v_trung_binh": None,
            "mau_hex_trung_binh": "#64748B",
            "kich_thuoc_goc_trung_vi": "Đa dạng kích thước",
            "hop_le_duy_nhat": kho.kpi["tong_anh_sach"],
            "train_sach": kho.kpi["train_sach"],
            "val_sach": kho.kpi["val_sach"],
            "test_sach": kho.kpi["test_sach"],
            "ghi_chu": "Chọn 1 lớp cụ thể để quan sát tâm ảnh trung bình và phổ HSV đặc trưng của lớp đó.",
        }
    else:
        anh_tb = kho.anh_tb_lop_b64[lop_sach]
        dac_trung = kho.dac_trung_theo_lop[lop_sach]

    return {
        "lop": lop_sach or "tat_ca",
        "tap": tap_chuan,
        "tong_so_trong_tap": tong_so,
        "anh_trung_binh_b64": anh_tb,
        "dac_trung_lop": dac_trung,
        "mau_anh": mau_anh,
    }


@router.get("/anh-goc")
def lay_anh_goc(duong_dan: str = Query(..., description="Đường dẫn tương đối của ảnh sạch.")) -> FileResponse:
    """Phục vụ tệp ảnh gốc an toàn theo danh sách ảnh sạch đã kiểm duyệt."""
    kho = lay_kho_du_lieu()
    tep = _giai_quyet_duong_dan_anh_an_toan(duong_dan, kho.allowlist_duong_dan)
    return FileResponse(tep)
