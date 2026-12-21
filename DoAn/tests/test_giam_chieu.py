"""Kiểm chứng PCA tự viết qua SVD với scikit-learn PCA trên dữ liệu tổng hợp và dữ liệu thật."""

import numpy as np
from sklearn.decomposition import PCA

from data.dac_trung import trich_bieu_do_mau_tap
from data.tien_xu_ly import nap_du_lieu_cache, nap_va_tien_xu_ly
from models.giam_chieu import PCATuViet


def test_pca_khop_sklearn_chinh_xac_float64() -> None:
    rng = np.random.default_rng(20262027)
    X_tr = rng.normal(size=(180, 40)).astype(np.float64)
    X_te = rng.normal(size=(45, 40)).astype(np.float64)

    pca_tv = PCATuViet(so_chieu=10, dtype=np.float64).fit(X_tr)
    Z_tr_tv = pca_tv.transform(X_tr)
    Z_te_tv = pca_tv.transform(X_te)

    pca_sk = PCA(n_components=10, svd_solver="full").fit(X_tr)
    Z_tr_sk = pca_sk.transform(X_tr)
    Z_te_sk = pca_sk.transform(X_te)

    assert Z_tr_tv.dtype == np.float64
    assert np.allclose(np.abs(Z_tr_tv), np.abs(Z_tr_sk), atol=1e-10)
    assert np.allclose(np.abs(Z_te_tv), np.abs(Z_te_sk), atol=1e-10)
    assert np.allclose(pca_tv.explained_variance_ratio_, pca_sk.explained_variance_ratio_, atol=1e-10)
    assert np.allclose(pca_tv.inverse_transform(Z_te_tv), pca_sk.inverse_transform(Z_te_sk), atol=1e-10)


def test_pca_khop_sklearn_du_lieu_tong_hop_float32() -> None:
    rng = np.random.default_rng(20262027)
    thang_cot = np.geomspace(1.0, 0.04, 40).astype(np.float32)
    X_tr = (rng.uniform(0.0, 1.0, size=(180, 40)).astype(np.float32)) * thang_cot
    X_te = (rng.uniform(0.0, 1.0, size=(45, 40)).astype(np.float32)) * thang_cot

    pca_tv = PCATuViet(so_chieu=10).fit(X_tr)
    Z_tr_tv = pca_tv.transform(X_tr)
    Z_te_tv = pca_tv.transform(X_te)

    pca_sk = PCA(n_components=10, svd_solver="full").fit(X_tr)
    Z_tr_sk = pca_sk.transform(X_tr)
    Z_te_sk = pca_sk.transform(X_te)

    assert Z_tr_tv.dtype == np.float32
    assert Z_te_tv.dtype == np.float32
    assert np.allclose(np.abs(Z_tr_tv), np.abs(Z_tr_sk), atol=1e-5)
    assert np.allclose(np.abs(Z_te_tv), np.abs(Z_te_sk), atol=1e-5)
    assert np.allclose(pca_tv.explained_variance_ratio_, pca_sk.explained_variance_ratio_, atol=1e-6)
    assert np.allclose(pca_tv.inverse_transform(Z_te_tv), pca_sk.inverse_transform(Z_te_sk), atol=1e-5)

    Z_cat_k = pca_tv.transform(X_te, k=5)
    assert Z_cat_k.shape == (45, 5)
    assert np.allclose(Z_cat_k, Z_te_tv[:, :5], atol=1e-6)


def test_pca_khong_ro_ri_tu_validation() -> None:
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(100, 20)).astype(np.float32)
    X_val_a = rng.normal(size=(30, 20)).astype(np.float32)
    X_val_b = (X_val_a * 500.0 + 1000.0).astype(np.float32)

    pca_a = PCATuViet(so_chieu=8).fit(X_tr)
    pca_b = PCATuViet(so_chieu=8).fit(X_tr)
    _ = pca_a.transform(X_val_a)
    _ = pca_b.transform(X_val_b)

    assert pca_a.mean_ is not None and pca_b.mean_ is not None
    assert pca_a.components_ is not None and pca_b.components_ is not None
    assert np.allclose(pca_a.mean_, pca_b.mean_, atol=0.0, rtol=0.0)
    assert np.allclose(pca_a.components_, pca_b.components_, atol=0.0, rtol=0.0)


def test_pca_tren_du_lieu_that_pixel_va_bieu_do_mau() -> None:
    X_tr_px, X_val_px, _, _, _, _, _, _ = nap_va_tien_xu_ly(chuan_hoa="none", lam_phang=True)
    assert X_tr_px.shape == (2025, 12288)

    pca_px = PCATuViet().fit(X_tr_px)
    Z_val_px = pca_px.transform(X_val_px, k=50)
    rec_val_px = pca_px.inverse_transform(Z_val_px, k=50)
    assert Z_val_px.shape == (435, 50)
    assert Z_val_px.dtype == np.float32
    assert np.isfinite(Z_val_px).all()
    assert rec_val_px.shape == X_val_px.shape
    assert pca_px.cumulative_variance_ratio_ is not None
    assert float(pca_px.cumulative_variance_ratio_[-1]) <= 1.0001

    cache = nap_du_lieu_cache()
    H_tr = trich_bieu_do_mau_tap(cache["X_train"], B=32, he="hsv")
    H_val = trich_bieu_do_mau_tap(cache["X_val"], B=32, he="hsv")
    assert H_tr.shape == (2025, 96)

    pca_mau_tv = PCATuViet(so_chieu=20).fit(H_tr)
    pca_mau_sk = PCA(n_components=20, svd_solver="full").fit(H_tr)

    Z_val_mau_tv = pca_mau_tv.transform(H_val)
    Z_val_mau_sk = pca_mau_sk.transform(H_val)
    assert np.allclose(np.abs(Z_val_mau_tv), np.abs(Z_val_mau_sk), atol=1e-5)
    assert np.allclose(
        pca_mau_tv.explained_variance_ratio_,
        pca_mau_sk.explained_variance_ratio_,
        atol=1e-6,
    )
