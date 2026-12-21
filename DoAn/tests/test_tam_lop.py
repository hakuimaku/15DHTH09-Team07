"""Kiểm chứng bộ phân lớp tâm lớp gần nhất và các độ đo đa lớp với scikit-learn."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.neighbors import NearestCentroid

from data.tien_xu_ly import nap_va_tien_xu_ly
from models.tam_lop import (
    BoPhanLopTamLop,
    tam_lop_gan_nhat,
    tinh_accuracy,
    tinh_f1_theo_lop,
    tinh_macro_f1,
    tinh_top_k_accuracy,
)


def test_tam_lop_khop_sklearn_du_lieu_tong_hop() -> None:
    rng = np.random.default_rng(20262027)
    X_tr = rng.normal(size=(240, 32)).astype(np.float32)
    y_tr = rng.integers(0, 12, size=240, dtype=np.int64)
    X_te = rng.normal(size=(80, 32)).astype(np.float32)
    y_te = rng.integers(0, 12, size=80, dtype=np.int64)

    mo_hinh = BoPhanLopTamLop().fit(X_tr, y_tr)
    pred_tu_viet = mo_hinh.predict(X_te)
    pred_ham = tam_lop_gan_nhat(X_tr, y_tr, X_te)

    sk = NearestCentroid().fit(X_tr, y_tr)
    pred_sk = sk.predict(X_te)

    assert np.array_equal(pred_tu_viet, pred_sk)
    assert np.array_equal(pred_ham, pred_sk)

    proba = mo_hinh.predict_proba(X_te)
    assert np.all(proba >= 0.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(mo_hinh.classes_[np.argmax(proba, axis=1)], pred_tu_viet)

    top3 = mo_hinh.predict_topk(X_te, k=3)
    assert top3.shape == (80, 3)
    assert np.array_equal(top3[:, 0], pred_tu_viet)

    nhan_day_du = np.arange(12)
    f1_lop_tv = tinh_f1_theo_lop(y_te, pred_tu_viet, so_lop=12)
    f1_lop_sk = f1_score(y_te, pred_tu_viet, labels=nhan_day_du, average=None, zero_division=0)
    assert np.allclose(f1_lop_tv, f1_lop_sk, atol=1e-6)
    assert np.isclose(
        tinh_macro_f1(y_te, pred_tu_viet, so_lop=12),
        f1_score(y_te, pred_tu_viet, labels=nhan_day_du, average="macro", zero_division=0),
        atol=1e-6,
    )
    assert np.isclose(tinh_accuracy(y_te, pred_tu_viet), accuracy_score(y_te, pred_tu_viet), atol=1e-6)
    assert np.isclose(
        tinh_top_k_accuracy(y_te, proba, k=3),
        top_k_accuracy_score(y_te, proba, k=3, labels=nhan_day_du),
        atol=1e-6,
    )
    d2 = mo_hinh.decision_distances(X_te)
    assert np.isclose(
        tinh_top_k_accuracy(y_te, d2, k=3, la_khoang_cach=True),
        top_k_accuracy_score(y_te, -d2, k=3, labels=nhan_day_du),
        atol=1e-6,
    )


def test_tam_lop_khop_sklearn_du_lieu_that() -> None:
    X_tr, X_val, _, y_tr, y_val, _, ten_lop, _ = nap_va_tien_xu_ly(chuan_hoa="center", lam_phang=True)
    so_lop = len(ten_lop)

    mo_hinh = BoPhanLopTamLop().fit(X_tr, y_tr)
    pred_tv = mo_hinh.predict(X_val)
    pred_sk = NearestCentroid().fit(X_tr, y_tr).predict(X_val)
    assert np.array_equal(pred_tv, pred_sk)

    proba = mo_hinh.predict_proba(X_val)
    nhan = np.arange(so_lop)
    assert np.allclose(
        tinh_f1_theo_lop(y_val, pred_tv, so_lop=so_lop),
        f1_score(y_val, pred_tv, labels=nhan, average=None, zero_division=0),
        atol=1e-6,
    )
    assert np.isclose(
        tinh_macro_f1(y_val, pred_tv, so_lop=so_lop),
        f1_score(y_val, pred_tv, labels=nhan, average="macro", zero_division=0),
        atol=1e-6,
    )
    assert np.isclose(tinh_accuracy(y_val, pred_tv), accuracy_score(y_val, pred_tv), atol=1e-6)
    assert np.isclose(
        tinh_top_k_accuracy(y_val, proba, k=3),
        top_k_accuracy_score(y_val, proba, k=3, labels=nhan),
        atol=1e-6,
    )
