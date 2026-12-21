"""Trích xuất đặc trưng biểu đồ màu tự viết bằng NumPy cho hai hệ màu RGB và HSV."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from experiments.cau_hinh import DS_HE_MAU, HE_MAU_MAC_DINH, SO_KHOANG_MAC_DINH


def _chuan_hoa_anh_rgb(anh: np.ndarray, expected_ndim: int | None = None) -> np.ndarray:
    arr = np.asarray(anh)
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise ValueError(f"Kỳ vọng mảng {expected_ndim}D, nhận shape={arr.shape}")
    if arr.shape[-1] != 3:
        raise ValueError(f"Kênh màu cuối phải có kích thước 3, nhận shape={arr.shape}")
    if arr.dtype == np.uint8:
        arr_f = arr.astype(np.float32) / np.float32(255.0)
    else:
        arr_f = arr.astype(np.float32, copy=False)
    return np.clip(arr_f, 0.0, 1.0)


def rgb_sang_hsv(anh_rgb: np.ndarray) -> np.ndarray:
    """Chuyển mảng ảnh RGB trong [0, 1] sang HSV chuẩn hóa trong [0, 1]."""
    arr = _chuan_hoa_anh_rgb(anh_rgb).astype(np.float64, copy=False)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    c_max = np.max(arr, axis=-1)
    c_min = np.min(arr, axis=-1)
    delta = c_max - c_min

    v = c_max
    s = np.where(c_max > 0.0, delta / np.where(c_max > 0.0, c_max, 1.0), 0.0)
    h = np.zeros_like(c_max)

    co_mau = delta > 0.0
    mr = co_mau & (c_max == r)
    mg = co_mau & (c_max == g) & (~mr)
    mb = co_mau & (~mr) & (~mg)

    h[mr] = ((g[mr] - b[mr]) / delta[mr]) % 6.0
    h[mg] = ((b[mg] - r[mg]) / delta[mg]) + 2.0
    h[mb] = ((r[mb] - g[mb]) / delta[mb]) + 4.0
    h = (h / 6.0) % 1.0
    h = np.where(h >= 1.0, 0.0, h)

    return np.stack([h, s, v], axis=-1).astype(np.float32)


def _kiem_tra_tham_so_bieu_do(B: int, he: str) -> str:
    if int(B) < 1:
        raise ValueError(f"Số khoang B phải >= 1, nhận B={B}")
    he_chuan = he.lower()
    if he_chuan not in DS_HE_MAU:
        raise ValueError(f"Hệ màu phải thuộc {DS_HE_MAU}, nhận {he!r}")
    return he_chuan


def bieu_do_mau(
    anh: np.ndarray,
    B: int = SO_KHOANG_MAC_DINH,
    he: str = HE_MAU_MAC_DINH,
) -> np.ndarray:
    """Tính véc-tơ biểu đồ màu 3*B chiều đã chuẩn hóa theo số điểm ảnh cho một ảnh."""
    he_chuan = _kiem_tra_tham_so_bieu_do(B, he)
    arr = _chuan_hoa_anh_rgb(anh, expected_ndim=3)
    if he_chuan == "hsv":
        arr = rgb_sang_hsv(arr)

    so_diem_anh = float(arr.shape[0] * arr.shape[1])
    khoang_all = np.clip(np.floor(arr * B).astype(np.int64), 0, B - 1)
    cac_kenh = [
        (np.bincount(khoang_all[:, :, c].ravel(), minlength=B) / so_diem_anh).astype(np.float32)
        for c in range(3)
    ]
    return np.concatenate(cac_kenh, axis=0)


def trich_bieu_do_mau_tap(
    X_anh: np.ndarray,
    B: int = SO_KHOANG_MAC_DINH,
    he: str = HE_MAU_MAC_DINH,
) -> np.ndarray:
    """Trích ma trận biểu đồ màu (N, 3*B) vector hóa cho lô ảnh 4D (N, H, W, 3)."""
    he_chuan = _kiem_tra_tham_so_bieu_do(B, he)
    arr = _chuan_hoa_anh_rgb(X_anh, expected_ndim=4)
    if he_chuan == "hsv":
        arr = rgb_sang_hsv(arr)

    n_anh, cao, rong, _ = arr.shape
    so_diem_anh = float(cao * rong)
    khoang_all = np.clip(np.floor(arr * B).astype(np.int64), 0, B - 1).reshape(n_anh, cao * rong, 3)
    buoc_hang = (np.arange(n_anh, dtype=np.int64) * B)[:, None]

    ket_qua = np.empty((n_anh, 3 * B), dtype=np.float32)
    for c in range(3):
        chi_so_phang = (khoang_all[:, :, c] + buoc_hang).ravel()
        dem = np.bincount(chi_so_phang, minlength=n_anh * B).reshape(n_anh, B)
        ket_qua[:, c * B : (c + 1) * B] = (dem / so_diem_anh).astype(np.float32)
    return ket_qua
