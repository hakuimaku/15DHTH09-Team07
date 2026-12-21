"""Kiểm thử tính chống rò rỉ dữ liệu và toàn vẹn kiểu dữ liệu của bước B3."""

import numpy as np
import pytest

from data.tien_xu_ly import BoChuanHoaKhongRoRi, nap_du_lieu_cache, nap_va_tien_xu_ly, tien_xu_ly_ba_tap


@pytest.mark.parametrize("chuan_hoa", ["center", "zscore"])
def test_khong_ro_ri_khi_bien_doi_val_test(chuan_hoa: str) -> None:
    """Thay đổi mạnh phân phối val/test không được làm biến động tham số đã fit trên train."""
    rng = np.random.default_rng(20262027)
    X_tr = rng.uniform(0.0, 1.0, size=(30, 8, 8, 3)).astype(np.float32)
    X_val_goc = rng.uniform(0.0, 1.0, size=(12, 8, 8, 3)).astype(np.float32)
    X_te_goc = rng.uniform(0.0, 1.0, size=(12, 8, 8, 3)).astype(np.float32)

    X_val_bi_pha = (X_val_goc * 100.0 + 500.0).astype(np.float32)
    X_te_bi_pha = (X_te_goc * -50.0 + 999.0).astype(np.float32)

    X_tr_a, X_val_a, _, bo_a = tien_xu_ly_ba_tap(
        X_tr, X_val_goc, X_te_goc, chuan_hoa=chuan_hoa, lam_phang=True
    )
    X_tr_b, X_val_b, _, bo_b = tien_xu_ly_ba_tap(
        X_tr, X_val_bi_pha, X_te_bi_pha, chuan_hoa=chuan_hoa, lam_phang=True
    )

    assert bo_a.mean_ is not None and bo_b.mean_ is not None
    assert bo_a.std_ is not None and bo_b.std_ is not None
    assert np.allclose(bo_a.mean_, bo_b.mean_, atol=0.0, rtol=0.0)
    assert np.allclose(bo_a.std_, bo_b.std_, atol=0.0, rtol=0.0)
    assert np.allclose(X_tr_a, X_tr_b, atol=0.0, rtol=0.0)
    assert not np.allclose(X_val_a, X_val_b)


def test_chua_fit_goi_transform_bao_loi() -> None:
    bo = BoChuanHoaKhongRoRi()
    X_mau = np.zeros((4, 8, 8, 3), dtype=np.float32)
    with pytest.raises(RuntimeError):
        bo.transform(X_mau)


def test_khong_ro_ri_duong_dan_hash_va_cum_gan_trung() -> None:
    """Ba tập train/validation/test trong cache không giao nhau theo đường dẫn, hash hay cụm."""
    du_lieu = nap_du_lieu_cache()

    cac_cap = (("train", "val"), ("train", "test"), ("val", "test"))
    for tap_a, tap_b in cac_cap:
        paths_a = {str(p) for p in du_lieu[f"paths_{tap_a}"]}
        paths_b = {str(p) for p in du_lieu[f"paths_{tap_b}"]}
        assert (paths_a & paths_b) == set(), f"Trùng đường dẫn giữa {tap_a} và {tap_b}"

        hashes_a = {str(h) for h in du_lieu[f"hashes_{tap_a}"]}
        hashes_b = {str(h) for h in du_lieu[f"hashes_{tap_b}"]}
        assert (hashes_a & hashes_b) == set(), f"Trùng PIXEL_SHA256 giữa {tap_a} và {tap_b}"

        groups_a = {int(g) for g in du_lieu[f"groups_{tap_a}"]}
        groups_b = {int(g) for g in du_lieu[f"groups_{tap_b}"]}
        assert (groups_a & groups_b) == set(), f"Trùng cụm gần trùng giữa {tap_a} và {tap_b}"


@pytest.mark.parametrize("chuan_hoa", ["none", "center", "zscore"])
def test_kieu_du_lieu_va_mien_gia_tri(chuan_hoa: str) -> None:
    """Đầu ra phải là float32, không NaN/Inf, đúng shape và khôi phục ngược hợp lệ."""
    X_tr, X_val, X_te, y_tr, y_val, y_te, ten_lop, bo = nap_va_tien_xu_ly(
        chuan_hoa=chuan_hoa, lam_phang=True
    )

    assert len(ten_lop) == 36
    assert X_tr.dtype == np.float32
    assert X_val.dtype == np.float32
    assert X_te.dtype == np.float32
    assert X_tr.shape[1] == 64 * 64 * 3
    assert X_val.shape[1] == 64 * 64 * 3
    assert X_te.shape[1] == 64 * 64 * 3

    for mang in (X_tr, X_val, X_te):
        assert np.isfinite(mang).all()

    for y in (y_tr, y_val, y_te):
        assert y.min() == 0 and y.max() == 35
        assert len(np.unique(y)) == 36

    if chuan_hoa == "none":
        assert X_tr.min() >= 0.0 and X_tr.max() <= 1.0
    elif chuan_hoa == "center":
        assert X_tr.min() >= -1.0 and X_tr.max() <= 1.0
        assert np.allclose(X_tr.mean(axis=0), 0.0, atol=1e-5)
    else:
        assert np.allclose(X_tr.mean(axis=0), 0.0, atol=1e-4)

    cache = nap_du_lieu_cache()
    X_tr_phuc_hoi = bo.inverse_transform(X_tr[:16]).reshape(-1, 64, 64, 3)
    assert np.allclose(X_tr_phuc_hoi, cache["X_train"][:16], atol=1e-5)


def test_khong_lam_phang_giu_nguyen_shape_4d() -> None:
    X_tr, X_val, X_te, _, _, _, _, _ = nap_va_tien_xu_ly(chuan_hoa="none", lam_phang=False)
    assert X_tr.ndim == 4 and X_tr.shape[1:] == (64, 64, 3)
    assert X_val.ndim == 4 and X_val.shape[1:] == (64, 64, 3)
    assert X_te.ndim == 4 and X_te.shape[1:] == (64, 64, 3)
