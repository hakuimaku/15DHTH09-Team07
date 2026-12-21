"""Router API cho Màn hình 2: Thử nghiệm & Dự đoán trực tiếp trên ảnh mẫu hoặc ảnh tải lên."""

from __future__ import annotations

import base64
import io
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
import numpy as np
from PIL import Image

from app.api.du_lieu import lay_kho_du_lieu
from app.models.kho_mo_hinh import (
    TEN_NHOM_CHA_VI,
    du_doan_mot_mo_hinh,
    lay_kho_mo_hinh,
    trich_dac_trung_mot_anh,
)
from data.nap import _chuyen_sang_rgb, _thu_nho_anh
from experiments.cau_hinh import KDL_FLOAT, KICH_THUOC_ANH

router = APIRouter(prefix="/api/du-doan", tags=["Thử nghiệm & Dự đoán"])

CAC_NHANH_HOP_LE = [
    {"ma": "pixel", "ten": "Nhánh 1: Điểm ảnh thô (PCA k=200)"},
    {"ma": "bieu_do_mau", "ten": "Nhánh 2: Biểu đồ màu HSV B=32 (PCA k=93)"},
    {"ma": "ghep_chuan_hoa", "ten": "Nhánh 3: Ghép chuẩn hóa phương sai (k=200+93)"},
]

CAC_MO_HINH_HOP_LE = [
    {"ma": "tam_lop_tu_viet", "ten": "Tâm lớp gần nhất tự viết (BoPhanLopTamLop)"},
    {"ma": "phan_tang_b8", "ten": "Phân tầng 2 bậc (PCA+LDA từng nhánh)"},
    {"ma": "knn_sklearn", "ten": "k-NN đối chiếu (k=5, sklearn)"},
    {"ma": "logreg_sklearn", "ten": "Logistic Regression đối chiếu (sklearn)"},
]


def _mang_sang_png_b64(anh_float: np.ndarray) -> str:
    arr = np.clip(np.asarray(anh_float, dtype=np.float32) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    bo_dem = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(bo_dem, format="PNG")
    return "data:image/png;base64," + base64.b64encode(bo_dem.getvalue()).decode("ascii")


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _giai_ma_anh_tu_bytes(raw_bytes: bytes) -> tuple[np.ndarray, str]:
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp ảnh tải lên bị rỗng.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Ảnh tải lên vượt quá giới hạn 10 MB.")
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            anh_rgb = _chuyen_sang_rgb(im)
            w, h = anh_rgb.size
            anh_64 = _thu_nho_anh(anh_rgb, KICH_THUOC_ANH, "direct_resize", KDL_FLOAT)
            return anh_64, f"{w}×{h}"
    except HTTPException:
        raise
    except Exception as loi:
        raise HTTPException(
            status_code=400,
            detail="Tệp tải lên không phải ảnh hợp lệ (JPG/PNG/WebP) hoặc tệp bị hỏng.",
        ) from loi


def _giai_ma_anh_base64(chuoi_b64: str) -> tuple[np.ndarray, str]:
    phan_du_lieu = chuoi_b64.split(",", 1)[1] if "," in chuoi_b64 else chuoi_b64
    try:
        raw_bytes = base64.b64decode(phan_du_lieu, validate=False)
    except Exception as loi:
        raise HTTPException(status_code=400, detail="Chuỗi anh_base64 không hợp lệ.") from loi
    return _giai_ma_anh_tu_bytes(raw_bytes)


@router.get("/danh-sach-mau")
def lay_danh_sach_mau_du_doan(
    tap: str = Query(default="test", description="Tập chọn mẫu: test hoặc val."),
    lop: str | None = Query(default=None, description="Lọc theo tên lớp (hoặc bỏ trống)."),
    so_luong: int = Query(default=24, ge=1, le=100),
    ngau_nhien: bool = Query(default=False),
) -> dict[str, Any]:
    """Trả về danh sách ảnh mẫu Test/Val kèm cấu hình nhánh và mô hình."""
    tap_chuan = tap.strip().lower()
    if tap_chuan not in ("test", "val"):
        raise HTTPException(status_code=400, detail="Tham số 'tap' chỉ chấp nhận 'test' hoặc 'val'.")

    kho_dl = lay_kho_du_lieu()
    lop_sach = None if lop is None or lop.strip() in ("", "tat_ca") else lop.strip()
    if lop_sach is not None and lop_sach not in kho_dl.lop_sang_id:
        raise HTTPException(status_code=404, detail=f"Không tồn tại lớp '{lop_sach}'.")

    tap_obj = kho_dl.tap_du_lieu[tap_chuan]
    y_tap = tap_obj["y"]
    if lop_sach is None:
        chi_so_loc = np.arange(len(y_tap), dtype=np.int64)
    else:
        chi_so_loc = np.flatnonzero(y_tap == kho_dl.lop_sang_id[lop_sach])

    n_lay = min(so_luong, len(chi_so_loc))
    if ngau_nhien and len(chi_so_loc) > n_lay:
        rng = np.random.default_rng()
        vi_tri = np.sort(rng.choice(chi_so_loc, size=n_lay, replace=False))
    elif lop_sach is None and len(chi_so_loc) > n_lay:
        vi_tri = chi_so_loc[np.linspace(0, len(chi_so_loc) - 1, num=n_lay, dtype=np.int64)]
    else:
        vi_tri = chi_so_loc[:n_lay]

    ds_mau: list[dict[str, Any]] = []
    for idx in vi_tri:
        i = int(idx)
        ten_l = kho_dl.ten_lop[int(y_tap[i])]
        rong, cao = int(tap_obj["sizes"][i, 0]), int(tap_obj["sizes"][i, 1])
        ds_mau.append(
            {
                "chi_so": i,
                "tap": tap_chuan,
                "lop": ten_l,
                "duong_dan": str(tap_obj["paths"][i]),
                "kich_thuoc_goc": f"{rong}×{cao}",
                "anh_64_b64": _mang_sang_png_b64(tap_obj["X"][i]),
            }
        )

    return {
        "tap": tap_chuan,
        "tong_trong_bo_loc": int(len(chi_so_loc)),
        "ds_mau": ds_mau,
        "ds_lop": kho_dl.ten_lop,
        "ds_nhanh": CAC_NHANH_HOP_LE,
        "ds_mo_hinh": CAC_MO_HINH_HOP_LE,
    }


@router.post("/chay")
async def chay_du_doan(request: Request) -> dict[str, Any]:
    """Dự đoán đồng thời theo cấu hình chọn và bảng đối chiếu 4 mô hình trên cùng ảnh."""
    kho_dl = lay_kho_du_lieu()
    kho_mh = lay_kho_mo_hinh()

    content_type = request.headers.get("content-type", "").lower()
    nhan_that: str | None = None
    ten_nhom_nhan_that: str | None = None
    kich_thuoc_goc = "64×64"
    nguon_hien_thi = ""

    if "multipart/form-data" in content_type:
        form = await request.form()
        nhanh = str(form.get("nhanh", "ghep_chuan_hoa"))
        mo_hinh = str(form.get("mo_hinh", "tam_lop_tu_viet"))
        che_do_b8 = str(form.get("che_do_b8", "hard"))
        tep_tai_len = form.get("file")
        if tep_tai_len is None or not hasattr(tep_tai_len, "read"):
            raise HTTPException(status_code=400, detail="Thiếu trường tệp ảnh 'file' trong multipart/form-data.")
        raw_bytes = await tep_tai_len.read(MAX_UPLOAD_BYTES + 1)
        anh_64, kich_thuoc_goc = _giai_ma_anh_tu_bytes(raw_bytes)
        nguon_hien_thi = f"Ảnh tải lên: {getattr(tep_tai_len, 'filename', 'upload')}"
    else:
        try:
            body = await request.json()
        except Exception as loi:
            raise HTTPException(status_code=400, detail="Body JSON không hợp lệ.") from loi
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Payload JSON phải là đối tượng.")

        nhanh = str(body.get("nhanh", "ghep_chuan_hoa"))
        mo_hinh = str(body.get("mo_hinh", "tam_lop_tu_viet"))
        che_do_b8 = str(body.get("che_do_b8", "hard"))
        nguon = str(body.get("nguon", "tap_du_lieu"))

        if body.get("anh_base64") or nguon == "base64":
            b64 = body.get("anh_base64")
            if not b64 or not isinstance(b64, str):
                raise HTTPException(status_code=400, detail="Thiếu chuỗi 'anh_base64'.")
            anh_64, kich_thuoc_goc = _giai_ma_anh_base64(b64)
            nguon_hien_thi = "Ảnh gửi dạng base64"
        else:
            tap = str(body.get("tap", "test")).strip().lower()
            if tap not in ("test", "val"):
                raise HTTPException(status_code=400, detail="Tham số 'tap' phải là 'test' hoặc 'val'.")
            tap_obj = kho_dl.tap_du_lieu[tap]
            chi_so_raw = body.get("chi_so")
            if chi_so_raw is None or bool(body.get("ngau_nhien")):
                rng = np.random.default_rng()
                chi_so = int(rng.integers(0, len(tap_obj["y"])))
            else:
                try:
                    chi_so = int(chi_so_raw)
                except (ValueError, TypeError) as loi:
                    raise HTTPException(status_code=400, detail="Tham số 'chi_so' phải là số nguyên hợp lệ.") from loi
            if not (0 <= chi_so < len(tap_obj["y"])):
                raise HTTPException(status_code=404, detail=f"Chỉ số ảnh {chi_so} vượt phạm vi tập '{tap}'.")
            anh_64 = tap_obj["X"][chi_so]
            nhan_id = int(tap_obj["y"][chi_so])
            nhan_that = kho_dl.ten_lop[nhan_id]
            ma_nhom_that = kho_mh.ten_nhom_cha[int(kho_mh.lop_sang_nhom_cha[nhan_id])]
            ten_nhom_nhan_that = TEN_NHOM_CHA_VI[ma_nhom_that]
            rong, cao = int(tap_obj["sizes"][chi_so, 0]), int(tap_obj["sizes"][chi_so, 1])
            kich_thuoc_goc = f"{rong}×{cao}"
            nguon_hien_thi = f"{tap} #{chi_so} ({tap_obj['paths'][chi_so]})"

    ds_ma_nhanh = {x["ma"] for x in CAC_NHANH_HOP_LE}
    ds_ma_mh = {x["ma"] for x in CAC_MO_HINH_HOP_LE}
    if nhanh not in ds_ma_nhanh:
        raise HTTPException(status_code=400, detail=f"Nhánh '{nhanh}' không hợp lệ.")
    if mo_hinh not in ds_ma_mh:
        raise HTTPException(status_code=400, detail=f"Mô hình '{mo_hinh}' không hợp lệ.")
    if che_do_b8 not in ("hard", "soft"):
        raise HTTPException(status_code=400, detail="che_do_b8 phải là 'hard' hoặc 'soft'.")

    dac_trung = trich_dac_trung_mot_anh(anh_64, kho_mh)
    ket_qua_chinh = du_doan_mot_mo_hinh(
        dac_trung=dac_trung,
        kho=kho_mh,
        nhanh=nhanh,
        mo_hinh=mo_hinh,
        che_do_b8=che_do_b8,
        top_k=5,
    )

    doi_chieu_4: list[dict[str, Any]] = []
    for item_mh in CAC_MO_HINH_HOP_LE:
        kq_mh = du_doan_mot_mo_hinh(
            dac_trung=dac_trung,
            kho=kho_mh,
            nhanh=nhanh,
            mo_hinh=item_mh["ma"],
            che_do_b8=che_do_b8,
            top_k=3,
        )
        doi_chieu_4.append(
            {
                "mo_hinh": item_mh["ma"],
                "ten_mo_hinh": item_mh["ten"],
                "top1_lop": kq_mh["top1_lop"],
                "top1_xac_suat": kq_mh["top1_xac_suat"],
                "top3_lop": [x["lop"] for x in kq_mh["top5"][:3]],
                "dung_top1": (kq_mh["top1_lop"] == nhan_that) if nhan_that is not None else None,
                "thoi_gian_ms": kq_mh["thoi_gian_ms"],
                "tang1_du_doan": kq_mh["tang1_du_doan"]["ten_hien_thi"] if kq_mh["tang1_du_doan"] else None,
            }
        )

    top1_lop = ket_qua_chinh["top1_lop"]
    top5_lops = [x["lop"] for x in ket_qua_chinh["top5"]]

    return {
        "nguon_hien_thi": nguon_hien_thi,
        "kich_thuoc_goc": kich_thuoc_goc,
        "anh_dau_vao_64_b64": _mang_sang_png_b64(anh_64),
        "nhan_that": nhan_that,
        "ten_nhom_nhan_that": ten_nhom_nhan_that,
        "anh_trung_binh_nhan_that_b64": kho_dl.anh_tb_lop_b64.get(nhan_that) if nhan_that else None,
        "nhanh": nhanh,
        "mo_hinh": mo_hinh,
        "che_do_b8": che_do_b8,
        "top1_lop": top1_lop,
        "top1_xac_suat": ket_qua_chinh["top1_xac_suat"],
        "dung_top1": (top1_lop == nhan_that) if nhan_that is not None else None,
        "dung_top5": (nhan_that in top5_lops) if nhan_that is not None else None,
        "top5": ket_qua_chinh["top5"],
        "tang1_du_doan": ket_qua_chinh["tang1_du_doan"],
        "thoi_gian_ms": ket_qua_chinh["thoi_gian_ms"],
        "anh_trung_binh_du_doan_b64": kho_dl.anh_tb_lop_b64[top1_lop],
        "doi_chieu_4_mo_hinh": doi_chieu_4,
    }
