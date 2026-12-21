"""Router API cho Màn hình 3: Huấn luyện mẫu con chạy nền (polling + stop_event) & Đánh giá Validation."""

from __future__ import annotations

from datetime import datetime
import threading
import time
from typing import Any
import uuid

from fastapi import APIRouter, HTTPException
import numpy as np
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier

from app.api.du_lieu import lay_kho_du_lieu
from app.models.kho_mo_hinh import TEN_NHOM_CHA_VI, lay_kho_mo_hinh
from data.dac_trung import trich_bieu_do_mau_tap
from experiments.cau_hinh import HAT_GIONG, KDL_FLOAT
from models.giam_chieu import PCATuViet
from models.mo_rong_phan_tang import BoPhanLopTheoTang
from models.tam_lop import (
    BoPhanLopTamLop,
    tinh_accuracy,
    tinh_f1_theo_lop,
    tinh_macro_f1,
    tinh_top_k_accuracy,
)

router = APIRouter(prefix="/api/huan-luyen", tags=["Huấn luyện & Đánh giá"])

_KHOA_JOB = threading.Lock()
_DANH_SACH_JOB: dict[str, dict[str, Any]] = {}
_MAX_LUU_JOB = 20


class CauHinhHuanLuyenReq(BaseModel):
    so_mau_train: int = Field(default=990, ge=180, le=2025)
    nhanh: str = Field(default="ghep_chuan_hoa")
    he_mau: str = Field(default="hsv")
    so_khoang_B: int = Field(default=32)
    k_pca: int = Field(default=20, ge=2, le=200)
    mo_hinh: str = Field(default="tam_lop_tu_viet")
    che_do_b8: str = Field(default="hard")


def _gio_hien_tai() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _cap_nhat_job(job_id: str, **cap_nhat: Any) -> None:
    with _KHOA_JOB:
        job = _DANH_SACH_JOB.get(job_id)
        if job is not None:
            job.update(cap_nhat)


def _ghi_log(job_id: str, phan_tram: int, thong_diep: str) -> None:
    with _KHOA_JOB:
        job = _DANH_SACH_JOB.get(job_id)
        if job is not None:
            job["phan_tram"] = phan_tram
            job["nhat_ky"].append(f"[{_gio_hien_tai()}] {thong_diep}")


def _chon_chi_so_phan_tang(y_train: np.ndarray, so_mau: int, seed: int) -> np.ndarray:
    n_tong = len(y_train)
    if so_mau >= n_tong:
        return np.arange(n_tong, dtype=np.int64)

    rng = np.random.default_rng(seed)
    cac_lop = np.unique(y_train)
    so_lop = len(cac_lop)
    toi_thieu_moi_lop = min(4, so_mau // so_lop)

    chi_so_theo_lop = {int(c): np.flatnonzero(y_train == c) for c in cac_lop}
    da_chon: list[int] = []
    con_lai: list[int] = []

    for c in cac_lop:
        idx_c = chi_so_theo_lop[int(c)].copy()
        rng.shuffle(idx_c)
        muc_ty_le = max(toi_thieu_moi_lop, int(round(len(idx_c) * (so_mau / float(n_tong)))))
        lay = min(len(idx_c), muc_ty_le)
        da_chon.extend(int(i) for i in idx_c[:lay])
        con_lai.extend(int(i) for i in idx_c[lay:])

    if len(da_chon) > so_mau:
        # Giữ tối thiểu toi_thieu_moi_lop mẫu cho mỗi lớp rồi cắt bớt phần dư ngẫu nhiên.
        bo_giu: list[int] = []
        bo_du: list[int] = []
        dem_lop: dict[int, int] = {int(c): 0 for c in cac_lop}
        for i in da_chon:
            c = int(y_train[i])
            if dem_lop[c] < toi_thieu_moi_lop:
                bo_giu.append(i)
                dem_lop[c] += 1
            else:
                bo_du.append(i)
        rng.shuffle(bo_du)
        da_chon = bo_giu + bo_du[: max(0, so_mau - len(bo_giu))]
    elif len(da_chon) < so_mau and con_lai:
        rng.shuffle(con_lai)
        da_chon.extend(con_lai[: so_mau - len(da_chon)])

    return np.sort(np.array(da_chon[:so_mau], dtype=np.int64))


def _chay_luong_huan_luyen(
    job_id: str,
    cfg: CauHinhHuanLuyenReq,
    stop_event: threading.Event,
) -> None:
    t0 = time.perf_counter()
    try:
        kho_dl = lay_kho_du_lieu()
        kho_mh = lay_kho_mo_hinh()

        X_tr_all = kho_dl.tap_du_lieu["train"]["X"]
        y_tr_all = kho_dl.tap_du_lieu["train"]["y"]
        X_val_4d = kho_dl.tap_du_lieu["val"]["X"]
        y_val = kho_dl.tap_du_lieu["val"]["y"]
        ten_lop = kho_dl.ten_lop
        so_lop = len(ten_lop)

        def _bi_dung() -> bool:
            if stop_event.is_set():
                with _KHOA_JOB:
                    job = _DANH_SACH_JOB.get(job_id)
                    if job is not None:
                        job["nhat_ky"].append(
                            f"[{_gio_hien_tai()}] Đã nhận yêu cầu dừng từ người dùng. Hủy tiến trình."
                        )
                        job["trang_thai"] = "da_dung"
                return True
            return False

        _ghi_log(
            job_id,
            15,
            f"Lấy mẫu phân tầng {cfg.so_mau_train}/2.025 ảnh train và nạp 435 ảnh validation sạch...",
        )
        chi_so_tr = _chon_chi_so_phan_tang(y_tr_all, cfg.so_mau_train, HAT_GIONG)
        X_tr_4d = X_tr_all[chi_so_tr]
        y_tr = y_tr_all[chi_so_tr]
        if _bi_dung():
            return

        can_pixel = cfg.nhanh in ("pixel", "ghep_chuan_hoa", "ghep_tho")
        can_mau = cfg.nhanh in ("bieu_do_mau", "ghep_chuan_hoa", "ghep_tho")

        _ghi_log(
            job_id,
            35,
            f"Trích xuất đặc trưng nhánh '{cfg.nhanh}' (hệ {cfg.he_mau.upper()}, B={cfg.so_khoang_B})...",
        )
        X_tr_px = X_tr_4d.reshape(len(X_tr_4d), -1) if can_pixel else None
        X_val_px = X_val_4d.reshape(len(X_val_4d), -1) if can_pixel else None
        H_tr = trich_bieu_do_mau_tap(X_tr_4d, B=cfg.so_khoang_B, he=cfg.he_mau) if can_mau else None
        H_val = trich_bieu_do_mau_tap(X_val_4d, B=cfg.so_khoang_B, he=cfg.he_mau) if can_mau else None
        if _bi_dung():
            return

        su_dung_full_train = len(chi_so_tr) == len(y_tr_all)
        trung_mau_mac_dinh = cfg.he_mau == "hsv" and cfg.so_khoang_B == 32
        pv_tich_luy = 0.0
        k_thuc_te = cfg.k_pca

        if cfg.mo_hinh == "phan_tang_b8":
            _ghi_log(job_id, 60, f"Chuẩn bị không gian & khớp cây phân tầng 2 bậc + LDA (k_pca={cfg.k_pca})...")
            if cfg.nhanh == "pixel":
                assert X_tr_px is not None and X_val_px is not None
                X_b8_tr, X_b8_val = X_tr_px, X_val_px
                pca_san = kho_mh.pca_pixel if su_dung_full_train else None
            elif cfg.nhanh == "bieu_do_mau":
                assert H_tr is not None and H_val is not None
                X_b8_tr, X_b8_val = H_tr, H_val
                k_thuc_te = min(cfg.k_pca, 3 * cfg.so_khoang_B - 3, len(y_tr) - 1)
                pca_san = kho_mh.pca_mau if (su_dung_full_train and trung_mau_mac_dinh) else None
            else:
                assert X_tr_px is not None and X_val_px is not None and H_tr is not None and H_val is not None
                if cfg.nhanh == "ghep_chuan_hoa":
                    s_px = float(np.sqrt(np.maximum(np.sum(np.var(X_tr_px.astype(np.float64), axis=0)), 1e-12)))
                    s_m = float(np.sqrt(np.maximum(np.sum(np.var(H_tr.astype(np.float64), axis=0)), 1e-12)))
                else:
                    s_px, s_m = 1.0, 1.0
                X_b8_tr = np.hstack([X_tr_px / np.float32(s_px), H_tr / np.float32(s_m)]).astype(KDL_FLOAT)
                X_b8_val = np.hstack([X_val_px / np.float32(s_px), H_val / np.float32(s_m)]).astype(KDL_FLOAT)
                pca_san = (
                    kho_mh.phan_tang_b8["ghep_chuan_hoa"].pca_chung_
                    if (su_dung_full_train and trung_mau_mac_dinh and cfg.nhanh == "ghep_chuan_hoa")
                    else None
                )

            pca_nhanh_san = (
                kho_mh.phan_tang_b8[cfg.nhanh].pca_nhanh_
                if (su_dung_full_train and trung_mau_mac_dinh and cfg.nhanh in kho_mh.phan_tang_b8)
                else None
            )
            bo_tang = BoPhanLopTheoTang(
                ten_lop=ten_lop,
                k_pca=k_thuc_te,
                kien_truc="pca_lda_rieng",
                che_do=cfg.che_do_b8,
            )
            _ghi_log(job_id, 80, "Đang khớp LDA từng nhánh con và tâm lớp 2 bậc...")
            bo_tang.fit(X_b8_tr, y_tr, pca_chung_san=pca_san, pca_nhanh_san=pca_nhanh_san)
            if _bi_dung():
                return

            assert bo_tang.pca_chung_ is not None and bo_tang.pca_chung_.cumulative_variance_ratio_ is not None
            k_thuc_te = bo_tang.k_dung_chung_
            pv_tich_luy = float(bo_tang.pca_chung_.cumulative_variance_ratio_[k_thuc_te - 1])

            _ghi_log(job_id, 92, "Đang đánh giá trên 435 ảnh Validation...")
            tk_b8 = bo_tang.phan_tich_truyen_loi(X_b8_val, y_val)
            y_pred = bo_tang.predict(X_b8_val)
            macro_f1 = float(tk_b8["end2end_macro_f1"])
            acc = float(tk_b8["end2end_acc"])
            top3 = float(tk_b8["end2end_top3"])
        else:
            _ghi_log(job_id, 60, f"Khớp giảm chiều PCA tự viết (k={cfg.k_pca}) chỉ trên tập Train...")
            pca_px: PCATuViet | None = None
            pca_mau: PCATuViet | None = None

            if can_pixel:
                assert X_tr_px is not None and X_val_px is not None
                k_px = min(cfg.k_pca, X_tr_px.shape[0] - 1, X_tr_px.shape[1])
                if su_dung_full_train and k_px <= kho_mh.pca_pixel.components_.shape[0]:  # type: ignore[union-attr]
                    pca_px = kho_mh.pca_pixel
                else:
                    pca_px = PCATuViet(so_chieu=k_px).fit(X_tr_px)
                if _bi_dung():
                    return

            if can_mau:
                assert H_tr is not None and H_val is not None
                k_m = min(cfg.k_pca, 3 * cfg.so_khoang_B - 3, H_tr.shape[0] - 1)
                if su_dung_full_train and trung_mau_mac_dinh and k_m <= kho_mh.pca_mau.components_.shape[0]:  # type: ignore[union-attr]
                    pca_mau = kho_mh.pca_mau
                else:
                    pca_mau = PCATuViet(so_chieu=k_m).fit(H_tr)
                if _bi_dung():
                    return

            if cfg.nhanh == "pixel":
                assert pca_px is not None and X_tr_px is not None and X_val_px is not None
                k_thuc_te = min(cfg.k_pca, pca_px.components_.shape[0])  # type: ignore[union-attr]
                Z_tr = pca_px.transform(X_tr_px, k=k_thuc_te)
                Z_val = pca_px.transform(X_val_px, k=k_thuc_te)
                pv_tich_luy = float(pca_px.cumulative_variance_ratio_[k_thuc_te - 1])  # type: ignore[index]
            elif cfg.nhanh == "bieu_do_mau":
                assert pca_mau is not None and H_tr is not None and H_val is not None
                k_thuc_te = min(cfg.k_pca, pca_mau.components_.shape[0])  # type: ignore[union-attr]
                Z_tr = pca_mau.transform(H_tr, k=k_thuc_te)
                Z_val = pca_mau.transform(H_val, k=k_thuc_te)
                pv_tich_luy = float(pca_mau.cumulative_variance_ratio_[k_thuc_te - 1])  # type: ignore[index]
            else:
                assert pca_px is not None and pca_mau is not None
                assert X_tr_px is not None and X_val_px is not None and H_tr is not None and H_val is not None
                k_px = min(cfg.k_pca, pca_px.components_.shape[0])  # type: ignore[union-attr]
                k_m = min(cfg.k_pca, pca_mau.components_.shape[0])  # type: ignore[union-attr]
                k_thuc_te = k_px
                Z_tr_px = pca_px.transform(X_tr_px, k=k_px)
                Z_val_px = pca_px.transform(X_val_px, k=k_px)
                Z_tr_m = pca_mau.transform(H_tr, k=k_m)
                Z_val_m = pca_mau.transform(H_val, k=k_m)
                if cfg.nhanh == "ghep_chuan_hoa":
                    s_px = float(np.sqrt(np.maximum(np.sum(pca_px.explained_variance_[:k_px]), 1e-12)))  # type: ignore[index]
                    s_m = float(np.sqrt(np.maximum(np.sum(pca_mau.explained_variance_[:k_m]), 1e-12)))  # type: ignore[index]
                    Z_tr = np.hstack([Z_tr_px / np.float32(s_px), Z_tr_m / np.float32(s_m)])
                    Z_val = np.hstack([Z_val_px / np.float32(s_px), Z_val_m / np.float32(s_m)])
                else:
                    Z_tr = np.hstack([Z_tr_px, Z_tr_m])
                    Z_val = np.hstack([Z_val_px, Z_val_m])
                pv_px = float(pca_px.cumulative_variance_ratio_[k_px - 1])  # type: ignore[index]
                pv_m = float(pca_mau.cumulative_variance_ratio_[k_m - 1])  # type: ignore[index]
                pv_tich_luy = 0.5 * (pv_px + pv_m)

            _ghi_log(job_id, 82, f"Đang khớp bộ phân lớp '{cfg.mo_hinh}' trên {Z_tr.shape[1]} chiều...")
            if cfg.mo_hinh == "tam_lop_tu_viet":
                mh = BoPhanLopTamLop().fit(Z_tr, y_tr)
                y_pred = mh.predict(Z_val)
                d2 = mh.decision_distances(Z_val)
                top3 = tinh_top_k_accuracy(y_val, d2, k=3, la_khoang_cach=True)
            elif cfg.mo_hinh == "knn_sklearn":
                knn = KNeighborsClassifier(n_neighbors=5).fit(Z_tr, y_tr)
                y_pred = knn.predict(Z_val)
                proba = knn.predict_proba(Z_val)
                top3 = tinh_top_k_accuracy(y_val, proba, k=3)
            else:
                lr = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=HAT_GIONG).fit(Z_tr, y_tr)
                y_pred = lr.predict(Z_val)
                proba = lr.predict_proba(Z_val)
                top3 = tinh_top_k_accuracy(y_val, proba, k=3)

            if _bi_dung():
                return
            _ghi_log(job_id, 94, "Đang tính F1 từng lớp và ma trận nhầm lẫn 36×36 trên tập Validation...")
            macro_f1 = tinh_macro_f1(y_val, y_pred, so_lop=so_lop)
            acc = tinh_accuracy(y_val, y_pred)

        f1_arr = tinh_f1_theo_lop(y_val, y_pred, so_lop=so_lop)
        cm_raw = confusion_matrix(y_val, y_pred, labels=list(range(so_lop)))
        tong_hang = np.maximum(cm_raw.sum(axis=1, keepdims=True), 1)
        cm_norm = cm_raw.astype(np.float64) / tong_hang

        so_mau_val_lop = np.bincount(y_val, minlength=so_lop)
        bang_f1 = [
            {
                "lop": ten_lop[i],
                "ten_nhom_cha": TEN_NHOM_CHA_VI[kho_mh.ten_nhom_cha[int(kho_mh.lop_sang_nhom_cha[i])]],
                "f1": round(float(f1_arr[i]), 4),
                "so_mau_val": int(so_mau_val_lop[i]),
            }
            for i in range(so_lop)
        ]

        thoi_gian_giay = round(time.perf_counter() - t0, 3)
        ket_qua = {
            "macro_f1": round(macro_f1, 4),
            "accuracy": round(acc, 4),
            "top3_accuracy": round(top3, 4),
            "phuong_sai_tich_luy": round(pv_tich_luy, 4),
            "k_thuc_te": int(k_thuc_te),
            "so_mau_train_thuc_te": int(len(y_tr)),
            "thoi_gian_giay": thoi_gian_giay,
            "ten_lop": ten_lop,
            "f1_theo_lop": bang_f1,
            "cm_raw": cm_raw.astype(int).tolist(),
            "cm_norm": np.round(cm_norm, 4).tolist(),
        }
        if _bi_dung():
            return
        with _KHOA_JOB:
            if job_id in _DANH_SACH_JOB and _DANH_SACH_JOB[job_id].get("stop_event") and _DANH_SACH_JOB[job_id]["stop_event"].is_set():
                return
            _DANH_SACH_JOB[job_id]["phan_tram"] = 100
            _DANH_SACH_JOB[job_id]["nhat_ky"].append(
                f"Hoàn tất sau {thoi_gian_giay:.2f}s — Val macro-F1 = {macro_f1:.4f}, Top-3 = {top3:.4f}."
            )
            _DANH_SACH_JOB[job_id]["trang_thai"] = "hoan_tat"
            _DANH_SACH_JOB[job_id]["ket_qua"] = ket_qua
    except Exception as loi:
        with _KHOA_JOB:
            pct = _DANH_SACH_JOB.get(job_id, {}).get("phan_tram", 0)
        _ghi_log(job_id, pct, f"Lỗi: {loi}")
        _cap_nhat_job(job_id, trang_thai="loi", thong_bao_loi=str(loi))


@router.post("/bat-dau")
def bat_dau_huan_luyen(cfg: CauHinhHuanLuyenReq) -> dict[str, Any]:
    """Khởi chạy phiên huấn luyện mẫu con ở luồng nền và trả về job_id ngay lập tức."""
    if cfg.nhanh not in ("pixel", "bieu_do_mau", "ghep_chuan_hoa", "ghep_tho"):
        raise HTTPException(status_code=400, detail="Nhánh không hợp lệ.")
    if cfg.he_mau not in ("hsv", "rgb"):
        raise HTTPException(status_code=400, detail="Hệ màu phải là 'hsv' hoặc 'rgb'.")
    if cfg.so_khoang_B not in (8, 16, 32):
        raise HTTPException(status_code=400, detail="Số khoang B phải thuộc {8, 16, 32}.")
    if cfg.mo_hinh not in ("tam_lop_tu_viet", "phan_tang_b8", "knn_sklearn", "logreg_sklearn"):
        raise HTTPException(status_code=400, detail="Mô hình không hợp lệ.")
    if cfg.che_do_b8 not in ("hard", "soft"):
        raise HTTPException(status_code=400, detail="che_do_b8 phải là 'hard' hoặc 'soft'.")

    job_id = uuid.uuid4().hex[:10]
    stop_event = threading.Event()
    with _KHOA_JOB:
        # Giữ tối đa _MAX_LUU_JOB tiến trình đã kết thúc để tránh phình RAM.
        if len(_DANH_SACH_JOB) >= _MAX_LUU_JOB:
            for old_id in list(_DANH_SACH_JOB.keys()):
                if len(_DANH_SACH_JOB) < _MAX_LUU_JOB:
                    break
                if _DANH_SACH_JOB[old_id]["trang_thai"] != "dang_chay":
                    del _DANH_SACH_JOB[old_id]
        _DANH_SACH_JOB[job_id] = {
            "job_id": job_id,
            "trang_thai": "dang_chay",
            "phan_tram": 5,
            "cau_hinh": cfg.model_dump(),
            "nhat_ky": [f"[{_gio_hien_tai()}] Khởi tạo tiến trình {job_id}..."],
            "ket_qua": None,
            "thong_bao_loi": None,
            "stop_event": stop_event,
        }

    luong = threading.Thread(
        target=_chay_luong_huan_luyen,
        args=(job_id, cfg, stop_event),
        daemon=True,
    )
    luong.start()
    return {"job_id": job_id, "trang_thai": "dang_chay"}


@router.get("/trang-thai/{job_id}")
def xem_trang_thai_huan_luyen(job_id: str) -> dict[str, Any]:
    """Polling tiến độ, nhật ký từng bước và kết quả đánh giá của job_id."""
    with _KHOA_JOB:
        job = _DANH_SACH_JOB.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'.")
        return {
            "job_id": job["job_id"],
            "trang_thai": job["trang_thai"],
            "phan_tram": job["phan_tram"],
            "cau_hinh": job["cau_hinh"],
            "nhat_ky": list(job["nhat_ky"]),
            "ket_qua": job["ket_qua"],
            "thong_bao_loi": job["thong_bao_loi"],
        }


@router.post("/dung/{job_id}")
def dung_huan_luyen(job_id: str) -> dict[str, str]:
    """Kích hoạt cờ dừng an toàn cho tiến trình huấn luyện đang chạy."""
    with _KHOA_JOB:
        job = _DANH_SACH_JOB.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy job '{job_id}'.")
        stop_event: threading.Event = job["stop_event"]
        stop_event.set()
        if job["trang_thai"] == "dang_chay":
            job["trang_thai"] = "da_dung"
            job["nhat_ky"].append(f"[{_gio_hien_tai()}] Đã gửi tín hiệu dừng tiến trình.")
        return {"job_id": job_id, "trang_thai": job["trang_thai"]}
