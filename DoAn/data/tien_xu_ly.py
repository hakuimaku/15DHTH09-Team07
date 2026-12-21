"""Tiền xử lý ảnh và quản lý pipeline khớp chỉ trên tập huấn luyện (chống rò rỉ)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from experiments.cau_hinh import KDL_FLOAT, KICH_THUOC_ANH, THU_MUC_DU_LIEU

CAC_CHE_DO_CHUAN_HOA = ("none", "center", "zscore")


def nap_du_lieu_cache(duong_dan_cache: Path | str | None = None) -> dict[str, np.ndarray]:
    """Nạp dữ liệu đã chia sẵn từ tệp cache .npz, tuyệt đối không trộn lại các tập."""
    tep_cache = (
        Path(duong_dan_cache)
        if duong_dan_cache is not None
        else THU_MUC_DU_LIEU / f"cache_{KICH_THUOC_ANH}.npz"
    )
    if not tep_cache.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp đệm dữ liệu: {tep_cache}. Hãy chạy data/nap.py trước.")

    with np.load(tep_cache) as npz:
        return {khoa: npz[khoa] for khoa in npz.files}


class BoChuanHoaKhongRoRi:
    """Bộ chuẩn hóa ảnh chỉ học thống kê từ tập huấn luyện để tránh rò rỉ dữ liệu."""

    def __init__(self, chuan_hoa: str = "center", lam_phang: bool = True, eps: float = 1e-8) -> None:
        if chuan_hoa not in CAC_CHE_DO_CHUAN_HOA:
            raise ValueError(f"chuan_hoa phải thuộc {CAC_CHE_DO_CHUAN_HOA}, nhận được: {chuan_hoa!r}")
        if eps <= 0:
            raise ValueError("eps phải dương.")
        self.chuan_hoa = chuan_hoa
        self.lam_phang = lam_phang
        self.eps = float(eps)
        self.hinh_dang_goc_: tuple[int, ...] | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self._da_khop = False

    def _dinh_hinh_dau_vao(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=KDL_FLOAT)
        if arr.ndim < 2:
            raise ValueError(f"Dữ liệu ảnh phải có ít nhất 2 chiều (N, ...), nhận shape={arr.shape}")
        if self.lam_phang:
            return arr.reshape(arr.shape[0], -1)
        return arr

    def fit(self, X_train: np.ndarray) -> BoChuanHoaKhongRoRi:
        """Tính mean và std chỉ từ X_train."""
        arr = self._dinh_hinh_dau_vao(X_train)
        self.hinh_dang_goc_ = tuple(np.asarray(X_train).shape[1:])

        if self.chuan_hoa == "none":
            self.mean_ = np.zeros((1, *arr.shape[1:]), dtype=KDL_FLOAT)
            self.std_ = np.ones((1, *arr.shape[1:]), dtype=KDL_FLOAT)
        else:
            self.mean_ = arr.mean(axis=0, keepdims=True, dtype=np.float64).astype(KDL_FLOAT)
            if self.chuan_hoa == "center":
                self.std_ = np.ones_like(self.mean_, dtype=KDL_FLOAT)
            else:
                std_arr = arr.std(axis=0, keepdims=True, dtype=np.float64).astype(KDL_FLOAT)
                self.std_ = np.where(std_arr < self.eps, np.dtype(KDL_FLOAT).type(1.0), std_arr)

        self._da_khop = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Biến đổi tập dữ liệu bất kỳ dùng thống kê đã fit trên train."""
        if not self._da_khop or self.mean_ is None or self.std_ is None:
            raise RuntimeError("BoChuanHoaKhongRoRi chưa được fit trên tập huấn luyện.")
        arr = self._dinh_hinh_dau_vao(X)
        if arr.shape[1:] != self.mean_.shape[1:]:
            raise ValueError(f"Số chiều đặc trưng không khớp: kỳ vọng {self.mean_.shape[1:]}, nhận {arr.shape[1:]}")

        if self.chuan_hoa == "none":
            return arr.copy()
        if self.chuan_hoa == "center":
            return (arr - self.mean_).astype(KDL_FLOAT, copy=False)
        return ((arr - self.mean_) / self.std_).astype(KDL_FLOAT, copy=False)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Khớp trên X_train và biến đổi chính X_train."""
        return self.fit(X_train).transform(X_train)

    def inverse_transform(self, X_bien_doi: np.ndarray) -> np.ndarray:
        """Khôi phục về thang giá trị gốc (giữ nguyên hình dạng đầu vào theo chế độ lam_phang)."""
        if not self._da_khop or self.mean_ is None or self.std_ is None:
            raise RuntimeError("BoChuanHoaKhongRoRi chưa được fit trên tập huấn luyện.")
        arr = np.asarray(X_bien_doi, dtype=KDL_FLOAT)
        if self.chuan_hoa == "none":
            return arr.copy()
        if self.chuan_hoa == "center":
            return (arr + self.mean_).astype(KDL_FLOAT, copy=False)
        return (arr * self.std_ + self.mean_).astype(KDL_FLOAT, copy=False)


def tien_xu_ly_ba_tap(
    X_tr_raw: np.ndarray,
    X_val_raw: np.ndarray,
    X_te_raw: np.ndarray,
    chuan_hoa: str = "center",
    lam_phang: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, BoChuanHoaKhongRoRi]:
    """Khớp bộ chuẩn hóa chỉ trên X_tr_raw rồi biến đổi sang ba tập."""
    bo_bien_doi = BoChuanHoaKhongRoRi(chuan_hoa=chuan_hoa, lam_phang=lam_phang)
    X_tr = bo_bien_doi.fit_transform(X_tr_raw)
    X_val = bo_bien_doi.transform(X_val_raw)
    X_te = bo_bien_doi.transform(X_te_raw)
    return X_tr, X_val, X_te, bo_bien_doi


def nap_va_tien_xu_ly(
    duong_dan_cache: Path | str | None = None,
    chuan_hoa: str = "center",
    lam_phang: bool = True,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    BoChuanHoaKhongRoRi,
]:
    """Nạp cache 3 tập tách biệt và trả về bộ dữ liệu tiền xử lý không rò rỉ."""
    du_lieu = nap_du_lieu_cache(duong_dan_cache)
    X_tr, X_val, X_te, bo_bien_doi = tien_xu_ly_ba_tap(
        du_lieu["X_train"],
        du_lieu["X_val"],
        du_lieu["X_test"],
        chuan_hoa=chuan_hoa,
        lam_phang=lam_phang,
    )
    y_tr = du_lieu["y_train"].astype(np.int64, copy=False)
    y_val = du_lieu["y_val"].astype(np.int64, copy=False)
    y_te = du_lieu["y_test"].astype(np.int64, copy=False)
    ten_lop = [str(x) for x in du_lieu["ten_lop"]]
    return X_tr, X_val, X_te, y_tr, y_val, y_te, ten_lop, bo_bien_doi
