"""Mở rộng chiều rộng B8: Cây nhãn 2 bậc, LDA đa lớp, góc chính và phân lớp theo tầng bằng NumPy."""

from __future__ import annotations

import numpy as np

from models.giam_chieu import PCATuViet
from models.tam_lop import (
    BoPhanLopTamLop,
    tinh_accuracy,
    tinh_macro_f1,
    tinh_top_k_accuracy,
)

CAY_NHAN_2_BAC: dict[str, list[str]] = {
    "qua_thit_va_mong": [
        "apple",
        "grapes",
        "kiwi",
        "pear",
        "pomegranate",
        "watermelon",
    ],
    "qua_nhiet_doi_va_cam_chanh": [
        "banana",
        "lemon",
        "mango",
        "orange",
        "pineapple",
    ],
    "rau_an_la_va_hoa": [
        "cabbage",
        "cauliflower",
        "lettuce",
        "spinach",
    ],
    "cu_re_va_hanh_toi": [
        "beetroot",
        "carrot",
        "garlic",
        "ginger",
        "onion",
        "potato",
        "raddish",
        "sweetpotato",
        "turnip",
    ],
    "ho_ot_va_gia_vi_cay": [
        "bell pepper",
        "capsicum",
        "chilli pepper",
        "jalepeno",
        "paprika",
    ],
    "qua_nau_an_va_hat_dau": [
        "corn",
        "cucumber",
        "eggplant",
        "peas",
        "soy beans",
        "sweetcorn",
        "tomato",
    ],
}

BIEN_LUAN_CA_GIAP_RANH: dict[str, str] = {
    "tomato": "Về thực vật học là quả mọng, nhưng trên quầy rau củ và trong dữ liệu ảnh thường chụp cụm đỏ-xanh gắn cuống/lá và dùng nấu ăn cùng nhóm bầu bí, đậu, cà; xếp vào qua_nau_an_va_hat_dau.",
    "cucumber": "Về thực vật học là quả, nhưng hình thái thuôn xanh và ngữ cảnh dùng làm rau trộn/nấu ăn; xếp vào qua_nau_an_va_hat_dau.",
    "eggplant": "Là quả về thực vật học, nhưng luôn sử dụng như rau nấu ăn cùng họ cà; xếp vào qua_nau_an_va_hat_dau.",
    "bell pepper": "Là quả của cây ớt ngọt, nhưng mang hình thái và phổ màu đặc trưng của họ Capsicum; gom chung vào ho_ot_va_gia_vi_cay để tránh tách rời các lớp gần nghĩa bell pepper/capsicum/paprika.",
    "capsicum": "Tên gọi khác/gần nghĩa với bell pepper trong bộ dữ liệu Kaggle (đã phát hiện trùng ảnh giữa hai lớp); buộc phải nằm chung nhánh ho_ot_va_gia_vi_cay.",
    "paprika": "Trong bộ dữ liệu có nhiều ảnh bột ớt đỏ và quả ớt ngọt sấy; xếp chung ho_ot_va_gia_vi_cay để gom trọn phổ màu đỏ-lục-vàng của họ ớt.",
    "chilli pepper": "Ớt cay dài đỏ/xanh; xếp chung ho_ot_va_gia_vi_cay cùng jalepeno.",
    "jalepeno": "Biến thể ớt xanh cay gần nghĩa chilli pepper; xếp cùng ho_ot_va_gia_vi_cay.",
    "corn": "Hạt ngũ cốc/bắp nguyên bắp hoặc hạt vàng; xếp vào qua_nau_an_va_hat_dau cùng sweetcorn, peas và soy beans.",
    "sweetcorn": "Bắp ngọt gần trùng nhãn với corn trong bộ gốc; xếp chung qua_nau_an_va_hat_dau.",
    "peas": "Đậu hạt xanh có hình thái hạt tròn và vỏ quả xanh; xếp vào qua_nau_an_va_hat_dau thay vì rau ăn lá.",
    "soy beans": "Hạt đậu tương khô/tươi dạng hạt rời; xếp vào qua_nau_an_va_hat_dau.",
    "cauliflower": "Là cụm hoa ăn được (súp lơ) thay vì lá, nhưng hình thái cụm tròn viền lá xanh gần với cabbage nên xếp chung rau_an_la_va_hoa.",
    "garlic": "Thân hành (củ tỏi) có màu trắng-nâu sáng giống onion và ginger; xếp vào cu_re_va_hanh_toi.",
    "ginger": "Thân rễ (củ gừng) cùng nhóm thương phẩm và tông màu nâu đất với potato/sweetpotato; xếp vào cu_re_va_hanh_toi.",
    "onion": "Thân hành (củ hành) xếp vào nhóm củ thương phẩm cu_re_va_hanh_toi.",
    "lemon": "Quả họ cam chanh vỏ vàng tươi tương đồng sắc tố và bề mặt với orange/banana; xếp vào qua_nhiet_doi_va_cam_chanh.",
}


def tao_anh_xa_cay_nhan(
    ten_lop: list[str],
    cay_nhan: dict[str, list[str]] = CAY_NHAN_2_BAC,
) -> tuple[list[str], np.ndarray, dict[int, np.ndarray]]:
    """Kiểm chứng cây nhãn phủ đúng 36 lớp và trả về bảng ánh xạ chỉ số hai bậc."""
    lop_sang_id = {ten: idx for idx, ten in enumerate(ten_lop)}
    ten_nhom_cha = sorted(cay_nhan.keys())
    lop_sang_nhom_cha = np.full(len(ten_lop), -1, dtype=np.int64)
    nhom_cha_sang_lop_con: dict[int, np.ndarray] = {}

    da_thay: set[str] = set()
    for nhom_id, ten_nhom in enumerate(ten_nhom_cha):
        ds_con = cay_nhan[ten_nhom]
        if not ds_con:
            raise ValueError(f"Nhóm cha '{ten_nhom}' không có lớp con nào.")
        ids_con: list[int] = []
        for lop in ds_con:
            if lop in da_thay:
                raise ValueError(f"Lớp '{lop}' bị lặp trong cây nhãn 2 bậc.")
            if lop not in lop_sang_id:
                raise ValueError(f"Lớp '{lop}' trong cây nhãn không có trong ten_lop.")
            da_thay.add(lop)
            lop_id = lop_sang_id[lop]
            lop_sang_nhom_cha[lop_id] = nhom_id
            ids_con.append(lop_id)
        nhom_cha_sang_lop_con[nhom_id] = np.array(sorted(ids_con), dtype=np.int64)

    thieu = set(ten_lop) - da_thay
    if thieu:
        raise ValueError(f"Cây nhãn 2 bậc còn thiếu các lớp: {sorted(thieu)}")
    return ten_nhom_cha, lop_sang_nhom_cha, nhom_cha_sang_lop_con


def khoang_cach_cay_nhan(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lop_sang_nhom_cha: np.ndarray,
) -> np.ndarray:
    """Tính khoảng cách trên cây 2 bậc: 0 (đúng lá), 1 (nhầm nội nhóm), 2 (nhầm xuyên nhóm)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cha_true = lop_sang_nhom_cha[yt]
    cha_pred = lop_sang_nhom_cha[yp]

    kc = np.full(yt.shape[0], 2.0, dtype=np.float64)
    cung_cha = cha_true == cha_pred
    kc[cung_cha] = 1.0
    kc[yt == yp] = 0.0
    return kc


def tinh_loi_phan_cap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lop_sang_nhom_cha: np.ndarray,
) -> dict[str, float]:
    """Tính chi phí lỗi phân cấp trung bình và phân rã tỷ lệ nhầm nội nhóm / xuyên nhóm."""
    kc = khoang_cach_cay_nhan(y_true, y_pred, lop_sang_nhom_cha)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    cha_dung = lop_sang_nhom_cha[yt] == lop_sang_nhom_cha[yp]
    return {
        "loi_phan_cap": float(np.mean(kc)),
        "loi_phan_cap_chuan_hoa": float(np.mean(kc) / 2.0),
        "ty_le_dung_la": float(np.mean(kc == 0.0)),
        "ty_le_nham_noi_nhom": float(np.mean(kc == 1.0)),
        "ty_le_nham_xuyen_nhom": float(np.mean(kc == 2.0)),
        "ty_le_dung_tang_1": float(np.mean(cha_dung)),
    }


class LDATuViet:
    """Phân tích biệt thức tuyến tính Fisher đa lớp (LDA) tự viết bằng NumPy."""

    def __init__(self, so_chieu: int | None = None, reg: float = 1e-4) -> None:
        if so_chieu is not None and int(so_chieu) < 1:
            raise ValueError(f"so_chieu phải >= 1 hoặc None, nhận {so_chieu}")
        if reg < 0.0:
            raise ValueError(f"reg phải >= 0, nhận {reg}")
        self.so_chieu = int(so_chieu) if so_chieu is not None else None
        self.reg = float(reg)
        self.classes_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scalings_: np.ndarray | None = None
        self.eigenvalues_: np.ndarray | None = None
        self.n_features_: int = 0

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> LDATuViet:
        """Tính các hướng chiếu LDA từ S_W và S_B chỉ trên tập huấn luyện."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.int64)
        if X_arr.ndim != 2:
            raise ValueError(f"X_train phải là ma trận 2D, nhận shape={X_arr.shape}")
        n, p = X_arr.shape
        self.classes_ = np.unique(y_arr)
        so_lop = len(self.classes_)
        if so_lop < 2:
            raise ValueError("Cần ít nhất 2 lớp để khớp LDA.")

        self.n_features_ = p
        self.mean_ = np.mean(X_arr, axis=0)

        S_W = np.zeros((p, p), dtype=np.float64)
        S_B = np.zeros((p, p), dtype=np.float64)
        for lop in self.classes_:
            Xc = X_arr[y_arr == lop]
            mc = np.mean(Xc, axis=0)
            lech = Xc - mc
            S_W += lech.T @ lech
            hieu_tam = (mc - self.mean_)[:, None]
            S_B += float(Xc.shape[0]) * (hieu_tam @ hieu_tam.T)

        S_W_n = 0.5 * (S_W + S_W.T) / float(n)
        S_B_n = 0.5 * (S_B + S_B.T) / float(n)
        thang_w = max(float(np.trace(S_W_n)) / float(p), 1e-12)
        alpha = max(self.reg * thang_w, 1e-12)

        L: np.ndarray | None = None
        for he_so in (1.0, 10.0, 100.0, 1000.0):
            try:
                S_W_reg = S_W_n + (alpha * he_so) * np.eye(p, dtype=np.float64)
                L = np.linalg.cholesky(S_W_reg)
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            raise np.linalg.LinAlgError("Không thể phân rã Cholesky cho ma trận phân tán nội lớp S_W.")

        T = np.linalg.solve(L, S_B_n)
        A = np.linalg.solve(L, T.T).T
        A = 0.5 * (A + A.T)

        evals, evecs = np.linalg.eigh(A)
        thu_tu = np.argsort(evals)[::-1]
        evals = evals[thu_tu]
        evecs = evecs[:, thu_tu]

        k_toi_da = min(p, so_lop - 1)
        k_luu = k_toi_da if self.so_chieu is None else min(self.so_chieu, k_toi_da)

        W = np.linalg.solve(L.T, evecs[:, :k_luu])
        chuan_cot = np.linalg.norm(W, axis=0, keepdims=True)
        chuan_cot = np.where(chuan_cot > 1e-12, chuan_cot, 1.0)
        self.scalings_ = (W / chuan_cot).astype(np.float64, copy=False)
        self.eigenvalues_ = np.maximum(evals[:k_luu], 0.0)
        return self

    def transform(self, X: np.ndarray, k: int | None = None) -> np.ndarray:
        """Chiếu X lên k hướng biệt thức Fisher đầu tiên."""
        if self.mean_ is None or self.scalings_ is None:
            raise RuntimeError("LDATuViet chưa được gọi fit.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_:
            raise ValueError(f"Số chiều không khớp: kỳ vọng {self.n_features_}, nhận shape={X_arr.shape}")
        k_toi_da = self.scalings_.shape[1]
        k_dung = k_toi_da if k is None else min(int(k), k_toi_da)
        if k_dung < 1:
            raise ValueError(f"k phải >= 1, nhận k={k_dung}")
        return ((X_arr - self.mean_) @ self.scalings_[:, :k_dung]).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray, y_train: np.ndarray, k: int | None = None) -> np.ndarray:
        """Khớp trên X_train và trả về tọa độ chiếu."""
        return self.fit(X_train, y_train).transform(X_train, k=k)


def tinh_goc_chinh_khong_gian_con(
    V_chung: np.ndarray,
    V_rieng: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Tính cosin góc chính và góc chính (độ) giữa hai không gian con sinh bởi các hàng."""
    A = np.asarray(V_chung, dtype=np.float64)
    B = np.asarray(V_rieng, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError(f"Hai ma trận cơ sở phải có cùng số cột: {A.shape} vs {B.shape}")
    m = min(A.shape[0], B.shape[0])
    if m < 1:
        raise ValueError("Cần ít nhất 1 chiều cho mỗi không gian con.")

    Q1, _ = np.linalg.qr(A[:m].T, mode="reduced")
    Q2, _ = np.linalg.qr(B[:m].T, mode="reduced")
    gia_tri_ky_di = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    cos_goc = np.clip(gia_tri_ky_di, 0.0, 1.0)
    goc_do = np.degrees(np.arccos(cos_goc))
    return cos_goc, goc_do


CAC_KIEN_TRUC_PHAN_TANG = ("pca_chung", "pca_rieng", "pca_lda_rieng")
CAC_CHE_DO_PHAN_TANG = ("hard", "soft")


class BoPhanLopTheoTang:
    """Bộ phân lớp theo tầng 2 bậc tự viết hỗ trợ PCA chung, PCA riêng và LDA từng nhánh."""

    def __init__(
        self,
        ten_lop: list[str],
        k_pca: int = 20,
        kien_truc: str = "pca_lda_rieng",
        che_do: str = "soft",
        reg_lda: float = 1e-4,
        cay_nhan: dict[str, list[str]] = CAY_NHAN_2_BAC,
    ) -> None:
        if kien_truc not in CAC_KIEN_TRUC_PHAN_TANG:
            raise ValueError(f"kien_truc phải thuộc {CAC_KIEN_TRUC_PHAN_TANG}, nhận {kien_truc!r}")
        if che_do not in CAC_CHE_DO_PHAN_TANG:
            raise ValueError(f"che_do phải thuộc {CAC_CHE_DO_PHAN_TANG}, nhận {che_do!r}")
        self.ten_lop = list(ten_lop)
        self.so_lop = len(self.ten_lop)
        self.k_pca = int(k_pca)
        self.kien_truc = kien_truc
        self.che_do = che_do
        self.reg_lda = float(reg_lda)

        self.ten_nhom_cha, self.lop_sang_nhom_cha, self.nhom_cha_sang_lop_con = tao_anh_xa_cay_nhan(
            self.ten_lop, cay_nhan=cay_nhan
        )
        self.so_nhom_cha = len(self.ten_nhom_cha)

        self.pca_chung_: PCATuViet | None = None
        self.k_dung_chung_: int = 0
        self.lda_tang1_: LDATuViet | None = None
        self.bo_tang1_: BoPhanLopTamLop | None = None

        self.pca_nhanh_: dict[int, PCATuViet] = {}
        self.k_dung_nhanh_: dict[int, int] = {}
        self.lda_nhanh_: dict[int, LDATuViet] = {}
        self.bo_nhanh_: dict[int, BoPhanLopTamLop] = {}

    def _fit_mot_nhanh(
        self,
        nhom_id: int,
        X_nhanh: np.ndarray,
        y_nhanh: np.ndarray,
        pca_nhanh_san: PCATuViet | None,
    ) -> None:
        n_r, p = X_nhanh.shape
        if self.kien_truc == "pca_chung":
            assert self.pca_chung_ is not None
            k_r = self.k_dung_chung_
            Z_r = self.pca_chung_.transform(X_nhanh, k=k_r)
        else:
            rank_r = min(n_r - 1, p)
            k_r = max(1, min(self.k_pca, rank_r))
            if pca_nhanh_san is not None and pca_nhanh_san.components_ is not None:
                pca_r = pca_nhanh_san
                k_r = max(1, min(self.k_pca, pca_r.components_.shape[0]))
            else:
                pca_r = PCATuViet(so_chieu=k_r).fit(X_nhanh)
            self.pca_nhanh_[nhom_id] = pca_r
            Z_r = pca_r.transform(X_nhanh, k=k_r)

        self.k_dung_nhanh_[nhom_id] = k_r
        if self.kien_truc == "pca_lda_rieng":
            lda_r = LDATuViet(reg=self.reg_lda).fit(Z_r, y_nhanh)
            self.lda_nhanh_[nhom_id] = lda_r
            Z_r = lda_r.transform(Z_r)

        self.bo_nhanh_[nhom_id] = BoPhanLopTamLop().fit(Z_r, y_nhanh)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        pca_chung_san: PCATuViet | None = None,
        pca_nhanh_san: dict[int, PCATuViet] | None = None,
    ) -> BoPhanLopTheoTang:
        """Huấn luyện bộ phân lớp gốc Tầng 1 và các bộ phân lớp nhánh con Tầng 2."""
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.int64)
        n, p = X_arr.shape

        if pca_chung_san is not None and pca_chung_san.components_ is not None:
            self.pca_chung_ = pca_chung_san
            self.k_dung_chung_ = max(1, min(self.k_pca, pca_chung_san.components_.shape[0]))
        else:
            self.k_dung_chung_ = max(1, min(self.k_pca, min(n - 1, p)))
            self.pca_chung_ = PCATuViet(so_chieu=self.k_dung_chung_).fit(X_arr)

        y_cha = self.lop_sang_nhom_cha[y_arr]
        Z1 = self.pca_chung_.transform(X_arr, k=self.k_dung_chung_)
        if self.kien_truc == "pca_lda_rieng":
            self.lda_tang1_ = LDATuViet(reg=self.reg_lda).fit(Z1, y_cha)
            Z1_fit = self.lda_tang1_.transform(Z1)
        else:
            self.lda_tang1_ = None
            Z1_fit = Z1
        self.bo_tang1_ = BoPhanLopTamLop().fit(Z1_fit, y_cha)

        self.pca_nhanh_.clear()
        self.k_dung_nhanh_.clear()
        self.lda_nhanh_.clear()
        self.bo_nhanh_.clear()
        for nhom_id in range(self.so_nhom_cha):
            mask = y_cha == nhom_id
            if not np.any(mask):
                raise ValueError(f"Nhóm cha {self.ten_nhom_cha[nhom_id]} không có mẫu train.")
            pca_san_r = pca_nhanh_san.get(nhom_id) if pca_nhanh_san is not None else None
            self._fit_mot_nhanh(nhom_id, X_arr[mask], y_arr[mask], pca_san_r)

        return self

    def _dac_trung_tang1(self, X: np.ndarray) -> np.ndarray:
        assert self.pca_chung_ is not None
        Z1 = self.pca_chung_.transform(X, k=self.k_dung_chung_)
        if self.lda_tang1_ is not None:
            return self.lda_tang1_.transform(Z1)
        return Z1

    def _dac_trung_nhanh(self, X: np.ndarray, nhom_id: int) -> np.ndarray:
        k_r = self.k_dung_nhanh_[nhom_id]
        if self.kien_truc == "pca_chung":
            assert self.pca_chung_ is not None
            Z2 = self.pca_chung_.transform(X, k=k_r)
        else:
            Z2 = self.pca_nhanh_[nhom_id].transform(X, k=k_r)
        if nhom_id in self.lda_nhanh_:
            return self.lda_nhanh_[nhom_id].transform(Z2)
        return Z2

    def predict_tang1(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhóm cha ở Tầng 1."""
        if self.bo_tang1_ is None:
            raise RuntimeError("BoPhanLopTheoTang chưa được gọi fit.")
        return self.bo_tang1_.predict(self._dac_trung_tang1(X))

    def predict_oracle_tang2(self, X: np.ndarray, y_true: np.ndarray) -> np.ndarray:
        """Dự đoán Tầng 2 khi giả định biết trước nhóm cha đúng của từng mẫu."""
        if self.bo_tang1_ is None:
            raise RuntimeError("BoPhanLopTheoTang chưa được gọi fit.")
        X_arr = np.asarray(X, dtype=np.float32)
        y_cha_dung = self.lop_sang_nhom_cha[np.asarray(y_true, dtype=np.int64)]
        y_pred = np.empty(X_arr.shape[0], dtype=np.int64)
        for nhom_id in range(self.so_nhom_cha):
            mask = y_cha_dung == nhom_id
            if np.any(mask):
                y_pred[mask] = self.bo_nhanh_[nhom_id].predict(self._dac_trung_nhanh(X_arr[mask], nhom_id))
        return y_pred

    def predict_proba_36(self, X: np.ndarray) -> np.ndarray:
        """Nhân xác suất dọc đường P(c|x) = P(r(c)|x) * P(c|r(c), x) cho đủ 36 lớp."""
        if self.bo_tang1_ is None:
            raise RuntimeError("BoPhanLopTheoTang chưa được gọi fit.")
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]
        p_t1 = self.bo_tang1_.predict_proba(self._dac_trung_tang1(X_arr))
        proba_36 = np.zeros((n, self.so_lop), dtype=np.float64)

        for nhom_id in range(self.so_nhom_cha):
            bo_r = self.bo_nhanh_[nhom_id]
            assert bo_r.classes_ is not None
            p_r = bo_r.predict_proba(self._dac_trung_nhanh(X_arr, nhom_id))
            proba_36[:, bo_r.classes_] = p_t1[:, [nhom_id]] * p_r
        return proba_36

    def _predict_hard_va_diem(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.bo_tang1_ is not None
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]
        r_hat = self.predict_tang1(X_arr)
        y_pred = np.empty(n, dtype=np.int64)
        bang_diem = np.full((n, self.so_lop), -1e12, dtype=np.float64)

        for nhom_id in range(self.so_nhom_cha):
            bo_r = self.bo_nhanh_[nhom_id]
            assert bo_r.classes_ is not None
            Z2_all = self._dac_trung_nhanh(X_arr, nhom_id)
            d2_all = bo_r.decision_distances(Z2_all)
            mask = r_hat == nhom_id
            if np.any(mask):
                y_pred[mask] = bo_r.classes_[np.argmin(d2_all[mask], axis=1)]
            uu_tien = np.where(mask[:, None], -d2_all, -1e9 - d2_all)
            bang_diem[:, bo_r.classes_] = uu_tien

        return y_pred, bang_diem

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán nhãn cuối cùng theo chế độ hard hoặc soft đã cấu hình."""
        if self.che_do == "hard":
            y_pred, _ = self._predict_hard_va_diem(X)
            return y_pred
        return np.argmax(self.predict_proba_36(X), axis=1).astype(np.int64)

    def phan_tich_truyen_loi(self, X: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
        """Đo tách biệt Tầng 1, Oracle Tầng 2, lỗi truyền tầng và hiệu năng đầu-cuối 36 lớp."""
        yt = np.asarray(y_true, dtype=np.int64)
        y_cha_true = self.lop_sang_nhom_cha[yt]
        r_hat = self.predict_tang1(X)

        y_oracle = self.predict_oracle_tang2(X, yt)
        y_hard, diem_hard = self._predict_hard_va_diem(X)
        proba_soft = self.predict_proba_36(X)
        y_soft = np.argmax(proba_soft, axis=1).astype(np.int64)

        if self.che_do == "hard":
            y_end, bang_diem, la_kc = y_hard, diem_hard, False
        else:
            y_end, bang_diem, la_kc = y_soft, proba_soft, False

        loi_t1 = r_hat != y_cha_true
        so_mau_soft_cuu = int(np.sum(loi_t1 & (y_soft == yt)))
        tk_pc = tinh_top_k_accuracy(yt, bang_diem, k=3, la_khoang_cach=la_kc)
        loi_pc = tinh_loi_phan_cap(yt, y_end, self.lop_sang_nhom_cha)

        return {
            "tang1_acc": tinh_accuracy(y_cha_true, r_hat),
            "tang1_macro_f1": tinh_macro_f1(y_cha_true, r_hat, so_lop=self.so_nhom_cha),
            "oracle_tang2_acc": tinh_accuracy(yt, y_oracle),
            "oracle_tang2_macro_f1": tinh_macro_f1(yt, y_oracle, so_lop=self.so_lop),
            "ty_le_loi_truyen_tang": float(np.mean(loi_t1)),
            "ty_le_loi_t1_trong_sai_hard": float(
                np.sum(loi_t1 & (y_hard != yt)) / max(int(np.sum(y_hard != yt)), 1)
            ),
            "so_mau_soft_cuu_duoc": float(so_mau_soft_cuu),
            "end2end_macro_f1": tinh_macro_f1(yt, y_end, so_lop=self.so_lop),
            "end2end_acc": tinh_accuracy(yt, y_end),
            "end2end_top3": tk_pc,
            "loi_phan_cap": loi_pc["loi_phan_cap"],
            "ty_le_nham_noi_nhom": loi_pc["ty_le_nham_noi_nhom"],
            "ty_le_nham_xuyen_nhom": loi_pc["ty_le_nham_xuyen_nhom"],
        }
