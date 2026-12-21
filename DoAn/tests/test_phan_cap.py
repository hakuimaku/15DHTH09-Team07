"""Kiểm chứng gom cụm phân cấp average linkage tự viết với scipy.cluster.hierarchy."""

import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist, squareform

from data.tien_xu_ly import nap_va_tien_xu_ly
from models.phan_cap import gom_cum_phan_cap, ma_tran_khoang_cach_euclid
from models.tam_lop import BoPhanLopTamLop


@pytest.mark.parametrize("so_cum,so_chieu", [(12, 8), (25, 16)])
def test_phan_cap_khop_scipy_ngau_nhien(so_cum: int, so_chieu: int) -> None:
    rng = np.random.default_rng(20262027 + so_cum)
    X = rng.normal(size=(so_cum, so_chieu))

    D_tu_viet = ma_tran_khoang_cach_euclid(X)
    D_scipy = cdist(X, X, metric="euclidean")
    assert np.allclose(D_tu_viet, D_scipy, atol=1e-6)

    Z_tu_viet = gom_cum_phan_cap(D_tu_viet)
    Z_scipy = linkage(squareform(D_tu_viet, checks=False), method="average")
    assert Z_tu_viet.shape == Z_scipy.shape
    assert np.allclose(Z_tu_viet, Z_scipy, atol=1e-6)


def test_phan_cap_khop_scipy_36_tam_lop_that() -> None:
    X_tr, _, _, y_tr, _, _, ten_lop, _ = nap_va_tien_xu_ly(chuan_hoa="center", lam_phang=True)
    bo_tam = BoPhanLopTamLop().fit(X_tr, y_tr)
    assert bo_tam.centroids_ is not None
    assert bo_tam.centroids_.shape[0] == len(ten_lop) == 36

    D_tu_viet = ma_tran_khoang_cach_euclid(bo_tam.centroids_)
    D_scipy = cdist(bo_tam.centroids_, bo_tam.centroids_, metric="euclidean")
    assert np.allclose(D_tu_viet, D_scipy, atol=1e-6)

    Z_tu_viet = gom_cum_phan_cap(D_tu_viet)
    Z_scipy = linkage(squareform(D_tu_viet, checks=False), method="average")
    assert Z_tu_viet.shape == (35, 4)
    assert np.allclose(Z_tu_viet, Z_scipy, atol=1e-6)
