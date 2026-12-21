"""Kiểm chứng mở rộng chiều rộng B8: LDA tự viết, góc chính, cây 2 bậc và phân lớp theo tầng."""

import numpy as np
import pytest
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from data.tien_xu_ly import nap_du_lieu_cache
from models.mo_rong_phan_tang import (
    CAY_NHAN_2_BAC,
    BoPhanLopTheoTang,
    LDATuViet,
    khoang_cach_cay_nhan,
    tao_anh_xa_cay_nhan,
    tinh_goc_chinh_khong_gian_con,
    tinh_loi_phan_cap,
)
from models.tam_lop import BoPhanLopTamLop, tinh_accuracy


def test_lda_tu_viet_khop_sklearn() -> None:
    rng = np.random.default_rng(20262027)
    so_lop, so_chieu, mau_moi_lop = 5, 15, 50
    tam_lop = rng.normal(scale=2.5, size=(so_lop, so_chieu))
    X_tr = np.vstack([tam_lop[c] + rng.normal(scale=1.0, size=(mau_moi_lop, so_chieu)) for c in range(so_lop)])
    y_tr = np.repeat(np.arange(so_lop, dtype=np.int64), mau_moi_lop)
    X_te = np.vstack([tam_lop[c] + rng.normal(scale=1.0, size=(20, so_chieu)) for c in range(so_lop)])
    y_te = np.repeat(np.arange(so_lop, dtype=np.int64), 20)

    lda_tv = LDATuViet(reg=1e-6).fit(X_tr, y_tr)
    lda_sk = LinearDiscriminantAnalysis(solver="svd").fit(X_tr, y_tr)

    assert lda_tv.scalings_ is not None
    assert lda_tv.scalings_.shape == (so_chieu, so_lop - 1)

    cos_goc, goc_do = tinh_goc_chinh_khong_gian_con(
        lda_tv.scalings_.T,
        lda_sk.scalings_[:, : so_lop - 1].T,
    )
    assert np.all(cos_goc >= 0.99), f"Cosin không gian con LDA quá thấp: {cos_goc}"
    assert np.all(goc_do <= 0.05)

    Z_tr_tv = lda_tv.transform(X_tr)
    Z_te_tv = lda_tv.transform(X_te)
    Z_tr_sk = lda_sk.transform(X_tr)
    Z_te_sk = lda_sk.transform(X_te)

    acc_tv = tinh_accuracy(y_te, BoPhanLopTamLop().fit(Z_tr_tv, y_tr).predict(Z_te_tv))
    acc_sk = tinh_accuracy(y_te, BoPhanLopTamLop().fit(Z_tr_sk, y_tr).predict(Z_te_sk))
    assert abs(acc_tv - acc_sk) <= 0.03


def test_goc_chinh_khong_gian_con() -> None:
    rng = np.random.default_rng(77)
    Q, _ = np.linalg.qr(rng.normal(size=(12, 5)))
    V1 = Q[:, :3].T
    V2_truc_giao = Q[:, 3:5].T

    cos_cung, goc_cung = tinh_goc_chinh_khong_gian_con(V1, V1)
    assert np.allclose(cos_cung, 1.0, atol=1e-5)
    assert np.allclose(goc_cung, 0.0, atol=1e-4)

    cos_vg, goc_vg = tinh_goc_chinh_khong_gian_con(V1, V2_truc_giao)
    assert np.allclose(cos_vg, 0.0, atol=1e-5)
    assert np.allclose(goc_vg, 90.0, atol=1e-4)

    goc_30 = np.radians(30.0)
    u = np.array([[1.0, 0.0, 0.0, 0.0]])
    v = np.array([[np.cos(goc_30), np.sin(goc_30), 0.0, 0.0]])
    cos_30, deg_30 = tinh_goc_chinh_khong_gian_con(u, v)
    assert np.allclose(deg_30, [30.0], atol=1e-4)
    assert np.allclose(cos_30, [np.cos(goc_30)], atol=1e-6)


def test_cay_nhan_2_bac_va_loi_phan_cap() -> None:
    cache = nap_du_lieu_cache()
    ten_lop = [str(x) for x in cache["ten_lop"]]
    ten_nhom_cha, lop_sang_cha, cha_sang_con = tao_anh_xa_cay_nhan(ten_lop, CAY_NHAN_2_BAC)

    assert len(ten_nhom_cha) == len(CAY_NHAN_2_BAC) == 6
    assert len(lop_sang_cha) == 36
    assert set(lop_sang_cha.tolist()) == set(range(6))
    for ds_con in cha_sang_con.values():
        assert 4 <= len(ds_con) <= 10

    id_apple = ten_lop.index("apple")
    id_pear = ten_lop.index("pear")
    id_potato = ten_lop.index("potato")

    kc = khoang_cach_cay_nhan(
        np.array([id_apple, id_apple, id_apple]),
        np.array([id_apple, id_pear, id_potato]),
        lop_sang_cha,
    )
    assert np.array_equal(kc, np.array([0.0, 1.0, 2.0]))

    loi_noi = tinh_loi_phan_cap(np.array([id_apple]), np.array([id_pear]), lop_sang_cha)["loi_phan_cap"]
    loi_xuyen = tinh_loi_phan_cap(np.array([id_apple]), np.array([id_potato]), lop_sang_cha)["loi_phan_cap"]
    assert 0.0 < loi_noi < loi_xuyen


@pytest.mark.parametrize("kien_truc", ["pca_chung", "pca_rieng", "pca_lda_rieng"])
@pytest.mark.parametrize("che_do", ["hard", "soft"])
def test_bo_phan_lop_theo_tang_du_kien_truc_va_che_do(kien_truc: str, che_do: str) -> None:
    ten_lop_gia = [f"lop_{i:02d}" for i in range(12)]
    cay_gia = {
        "nhom_a": ten_lop_gia[0:4],
        "nhom_b": ten_lop_gia[4:8],
        "nhom_c": ten_lop_gia[8:12],
    }
    rng = np.random.default_rng(20262027)
    X_tr = rng.normal(size=(180, 24)).astype(np.float32)
    y_tr = np.repeat(np.arange(12, dtype=np.int64), 15)
    for idx in range(180):
        X_tr[idx, y_tr[idx]] += 2.0

    X_val = rng.normal(size=(36, 24)).astype(np.float32)
    y_val = np.repeat(np.arange(12, dtype=np.int64), 3)
    for idx in range(36):
        X_val[idx, y_val[idx]] += 2.0

    mh = BoPhanLopTheoTang(
        ten_lop=ten_lop_gia,
        k_pca=8,
        kien_truc=kien_truc,
        che_do=che_do,
        cay_nhan=cay_gia,
    ).fit(X_tr, y_tr)

    y_pred = mh.predict(X_val)
    assert y_pred.shape == (36,)
    assert y_pred.min() >= 0 and y_pred.max() < 12

    proba = mh.predict_proba_36(X_val)
    assert proba.shape == (36, 12)
    assert np.all(proba >= 0.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    tk = mh.phan_tich_truyen_loi(X_val, y_val)
    assert 0.0 <= tk["tang1_acc"] <= 1.0
    assert 0.0 <= tk["loi_phan_cap"] <= 2.0
    if che_do == "hard":
        assert tk["oracle_tang2_acc"] + 1e-12 >= tk["end2end_acc"]
