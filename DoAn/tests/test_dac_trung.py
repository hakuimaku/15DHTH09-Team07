"""Kiểm chứng bộ trích biểu đồ màu tự viết RGB/HSV và chuyển đổi RGB->HSV."""

import matplotlib.colors as mcolors
import numpy as np
import pytest

from data.dac_trung import bieu_do_mau, rgb_sang_hsv, trich_bieu_do_mau_tap


def test_rgb_sang_hsv_khop_matplotlib() -> None:
    rng = np.random.default_rng(20262027)
    anh_ngau_nhien = rng.uniform(0.0, 1.0, size=(32, 32, 3)).astype(np.float32)
    mau_co_ban = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]],
        ],
        dtype=np.float32,
    )

    for anh in (anh_ngau_nhien, mau_co_ban):
        hsv_tu_viet = rgb_sang_hsv(anh)
        hsv_mpl = mcolors.rgb_to_hsv(anh)
        assert hsv_tu_viet.dtype == np.float32
        assert np.allclose(hsv_tu_viet, hsv_mpl, atol=1e-5)


@pytest.mark.parametrize("B", [8, 16, 32])
@pytest.mark.parametrize("he", ["rgb", "hsv"])
def test_bieu_do_mau_tong_moi_kenh_bang_mot(B: int, he: str) -> None:
    rng = np.random.default_rng(20262027 + B)
    anh = rng.uniform(0.0, 1.0, size=(24, 30, 3)).astype(np.float32)
    anh[0, 0] = [0.0, 0.0, 0.0]
    anh[0, 1] = [1.0, 1.0, 1.0]

    vec = bieu_do_mau(anh, B=B, he=he)
    assert vec.shape == (3 * B,)
    assert vec.dtype == np.float32
    assert np.all(vec >= 0.0)
    for kenh in range(3):
        tong_kenh = float(vec[kenh * B : (kenh + 1) * B].sum())
        assert np.isclose(tong_kenh, 1.0, atol=1e-6)


@pytest.mark.parametrize("B", [8, 16, 32])
@pytest.mark.parametrize("he", ["rgb", "hsv"])
def test_bieu_do_mau_bat_bien_vi_tri_va_ti_le(B: int, he: str) -> None:
    rng = np.random.default_rng(42)
    anh = rng.uniform(0.0, 1.0, size=(16, 16, 3)).astype(np.float32)
    vec_goc = bieu_do_mau(anh, B=B, he=he)

    pixel_phang = anh.reshape(-1, 3)
    hoan_vi = pixel_phang[rng.permutation(pixel_phang.shape[0])].reshape(16, 16, 3)
    vec_hoan_vi = bieu_do_mau(hoan_vi, B=B, he=he)
    assert np.allclose(vec_goc, vec_hoan_vi, atol=1e-6)

    anh_phong_2x = np.repeat(np.repeat(anh, 2, axis=0), 2, axis=1)
    vec_2x = bieu_do_mau(anh_phong_2x, B=B, he=he)
    assert np.allclose(vec_goc, vec_2x, atol=1e-6)


def test_trich_bieu_do_mau_tap_khop_tung_anh() -> None:
    rng = np.random.default_rng(99)
    lo_anh = rng.uniform(0.0, 1.0, size=(10, 20, 20, 3)).astype(np.float32)
    for he in ("rgb", "hsv"):
        ma_tran = trich_bieu_do_mau_tap(lo_anh, B=16, he=he)
        assert ma_tran.shape == (10, 48)
        assert ma_tran.dtype == np.float32
        tung_anh = np.stack([bieu_do_mau(anh, B=16, he=he) for anh in lo_anh], axis=0)
        assert np.allclose(ma_tran, tung_anh, atol=1e-6)
