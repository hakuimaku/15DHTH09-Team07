"""Cấu hình tập trung, hạt giống ngẫu nhiên và đường dẫn chuẩn cho đồ án DA-07."""

from pathlib import Path

HAT_GIONG: int = 20262027
SO_LAN_CHAY: int = 5
DS_HAT_GIONG: list[int] = [HAT_GIONG + i for i in range(SO_LAN_CHAY)]

KICH_THUOC_ANH: int = 64
DS_KICH_THUOC_KHAO_SAT: list[int] = [32, 64, 96]
CACH_THU_NHO: str = "direct_resize"

HE_MAU_MAC_DINH: str = "hsv"
DS_HE_MAU: list[str] = ["rgb", "hsv"]
SO_KHOANG_MAC_DINH: int = 32
DS_SO_KHOANG: list[int] = [8, 16, 32]

# Nhánh biểu đồ màu có 3*B chiều (hạng tối đa 3*B - 3 do tổng mỗi kênh bằng 1.0);
# khi quét PCA nhánh này cần lọc k <= min(n_train - 1, p).
DS_K: list[int] = [2, 5, 10, 20, 50, 100, 200]

HUONG_MO_RONG: str = "chieu_rong"
DO_DO_CHINH: str = "macro_f1"
DO_DO_PHU: list[str] = ["accuracy", "top3_accuracy"]
SO_LOP_THAM_CHIEU: int = 36
KDL_FLOAT: str = "float32"

TY_LE_TRAIN: float = 0.70
TY_LE_VAL: float = 0.15
TY_LE_TEST: float = 0.15
NGUONG_DHASH_GAN_TRUNG: int = 4
NGUONG_MAE_GAN_TRUNG: float = 0.05

THU_MUC_GOC: Path = Path(__file__).resolve().parent.parent
THU_MUC_DU_LIEU: Path = THU_MUC_GOC / "data"
THU_MUC_DU_LIEU_THO: Path = THU_MUC_DU_LIEU / "raw"
THU_MUC_KET_QUA: Path = THU_MUC_GOC / "results"
THU_MUC_HINH: Path = THU_MUC_KET_QUA / "hinh"
THU_MUC_MO_HINH_APP: Path = THU_MUC_GOC / "app" / "models"
