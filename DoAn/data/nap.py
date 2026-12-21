"""Nạp bộ ảnh nông sản 36 lớp, kiểm kê trung thực, khử trùng toàn cục và chia sạch 70/15/15."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageOps

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from experiments.cau_hinh import (
    CACH_THU_NHO,
    HAT_GIONG,
    KDL_FLOAT,
    KICH_THUOC_ANH,
    NGUONG_DHASH_GAN_TRUNG,
    NGUONG_MAE_GAN_TRUNG,
    THU_MUC_DU_LIEU,
    THU_MUC_DU_LIEU_THO,
    THU_MUC_KET_QUA,
    TY_LE_TEST,
    TY_LE_TRAIN,
    TY_LE_VAL,
)

CAC_TAP_KAGGLE = ("train", "validation", "test")
_BANG_POPCOUNT_U8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass
class BanGhiAnh:
    """Thông tin một ảnh đã giải mã và chuẩn hóa sơ bộ."""

    tap_goc: str
    lop: str
    duong_dan: str
    kich_thuoc_goc: tuple[int, int]
    pixel_hash: str
    dhash_64: int
    mang_anh: np.ndarray


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.cha = list(range(n))
        self.bac = [0] * n

    def tim(self, x: int) -> int:
        while self.cha[x] != x:
            self.cha[x] = self.cha[self.cha[x]]
            x = self.cha[x]
        return x

    def gop(self, a: int, b: int) -> bool:
        ra, rb = self.tim(a), self.tim(b)
        if ra == rb:
            return False
        if self.bac[ra] < self.bac[rb]:
            ra, rb = rb, ra
        self.cha[rb] = ra
        if self.bac[ra] == self.bac[rb]:
            self.bac[ra] += 1
        return True


def _chuyen_sang_rgb(anh: Image.Image) -> Image.Image:
    anh = ImageOps.exif_transpose(anh)
    if anh.mode == "P" and "transparency" in anh.info:
        return anh.convert("RGBA").convert("RGB")
    if anh.mode in ("RGBA", "LA"):
        return anh.convert("RGBA").convert("RGB")
    if anh.mode != "RGB":
        return anh.convert("RGB")
    return anh


def _tinh_dhash_64(anh_rgb: Image.Image) -> int:
    anh_xam = anh_rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    mang = np.asarray(anh_xam, dtype=np.uint8)
    bit_mat = (mang[:, 1:] > mang[:, :-1]).reshape(-1)
    gia_tri = 0
    for b in bit_mat:
        gia_tri = (gia_tri << 1) | int(b)
    return gia_tri


def _thu_nho_anh(anh_rgb: Image.Image, kich_thuoc: int, cach_thu_nho: str, kdl: str) -> np.ndarray:
    if cach_thu_nho != "direct_resize":
        raise ValueError(f"Chưa hỗ trợ chiến lược thu nhỏ: {cach_thu_nho}")
    anh_nho = anh_rgb.resize((kich_thuoc, kich_thuoc), Image.Resampling.BILINEAR)
    return (np.asarray(anh_nho, dtype=kdl) / np.dtype(kdl).type(255.0)).astype(kdl, copy=False)


def _doc_toan_bo_anh_tho(
    thu_muc_tho: Path, kich_thuoc: int, cach_thu_nho: str, kdl: str
) -> tuple[list[str], list[BanGhiAnh], dict[tuple[str, str], int], dict[str, int], list[dict[str, str]]]:
    for tap in CAC_TAP_KAGGLE:
        if not (thu_muc_tho / tap).is_dir():
            raise FileNotFoundError(f"Thiếu thư mục '{tap}' tại {thu_muc_tho}")

    tap_lop_theo_split = {
        tap: sorted(p.name for p in (thu_muc_tho / tap).iterdir() if p.is_dir())
        for tap in CAC_TAP_KAGGLE
    }
    if not (tap_lop_theo_split["train"] == tap_lop_theo_split["validation"] == tap_lop_theo_split["test"]):
        raise ValueError("Danh sách lớp giữa train / validation / test trong data/raw không khớp.")

    ten_lop = tap_lop_theo_split["train"]
    ban_ghi: list[BanGhiAnh] = []
    dem_goc: dict[tuple[str, str], int] = Counter()
    dem_hong: dict[str, int] = Counter()
    su_kien: list[dict[str, str]] = []

    for tap in CAC_TAP_KAGGLE:
        for lop in ten_lop:
            thu_muc_lop = thu_muc_tho / tap / lop
            ds_tep = sorted(p for p in thu_muc_lop.iterdir() if p.is_file())
            dem_goc[(lop, tap)] = len(ds_tep)
            for tep in ds_tep:
                duong_dan_tuong_doi = tep.relative_to(thu_muc_tho).as_posix()
                try:
                    with Image.open(tep) as im:
                        im.load()
                        anh_rgb = _chuyen_sang_rgb(im)
                        kich_thuoc_goc = anh_rgb.size
                        pixel_hash = hashlib.sha256(
                            f"{kich_thuoc_goc[0]}x{kich_thuoc_goc[1]}:".encode("utf-8") + anh_rgb.tobytes()
                        ).hexdigest()
                        dhash_64 = _tinh_dhash_64(anh_rgb)
                        mang_anh = _thu_nho_anh(anh_rgb, kich_thuoc, cach_thu_nho, kdl)
                except Exception as loi:
                    dem_hong[lop] += 1
                    su_kien.append(
                        {
                            "loai_su_kien": "anh_hong",
                            "hash_hoac_cum": "",
                            "tap_goc": tap,
                            "lop": lop,
                            "duong_dan": duong_dan_tuong_doi,
                            "ghi_chu": repr(loi),
                        }
                    )
                    continue

                ban_ghi.append(
                    BanGhiAnh(
                        tap_goc=tap,
                        lop=lop,
                        duong_dan=duong_dan_tuong_doi,
                        kich_thuoc_goc=kich_thuoc_goc,
                        pixel_hash=pixel_hash,
                        dhash_64=dhash_64,
                        mang_anh=mang_anh,
                    )
                )

    return ten_lop, ban_ghi, dem_goc, dem_hong, su_kien


def _khu_trung_pixel_hash(
    ban_ghi: list[BanGhiAnh], su_kien: list[dict[str, str]]
) -> tuple[list[BanGhiAnh], dict[str, int], dict[str, int]]:
    nhom_theo_hash: dict[str, list[BanGhiAnh]] = defaultdict(list)
    for bg in ban_ghi:
        nhom_theo_hash[bg.pixel_hash].append(bg)

    sach: list[BanGhiAnh] = []
    dem_trung_chinh_xac: dict[str, int] = Counter()
    dem_xung_dot_nhan: dict[str, int] = Counter()

    for pixel_hash, ds in nhom_theo_hash.items():
        cac_lop_khac_nhau = sorted({item.lop for item in ds})
        if len(cac_lop_khac_nhau) > 1:
            ds_lop_str = ", ".join(cac_lop_khac_nhau)
            for item in ds:
                dem_xung_dot_nhan[item.lop] += 1
                su_kien.append(
                    {
                        "loai_su_kien": "xung_dot_nhan",
                        "hash_hoac_cum": pixel_hash[:16],
                        "tap_goc": item.tap_goc,
                        "lop": item.lop,
                        "duong_dan": item.duong_dan,
                        "ghi_chu": f"trung_hash_giua_cac_lop: [{ds_lop_str}]",
                    }
                )
            continue

        sach.append(ds[0])
        for ban_sao in ds[1:]:
            dem_trung_chinh_xac[ban_sao.lop] += 1
            su_kien.append(
                {
                    "loai_su_kien": "trung_chinh_xac",
                    "hash_hoac_cum": pixel_hash[:16],
                    "tap_goc": ban_sao.tap_goc,
                    "lop": ban_sao.lop,
                    "duong_dan": ban_sao.duong_dan,
                    "ghi_chu": f"ban_sao_cua: {ds[0].duong_dan}",
                }
            )

    return sach, dem_trung_chinh_xac, dem_xung_dot_nhan


def _gom_cum_gan_trung(
    sach: list[BanGhiAnh],
    nguong_dhash: int,
    nguong_mae: float,
    su_kien: list[dict[str, str]],
) -> tuple[list[int], dict[str, int]]:
    n = len(sach)
    dhashes = np.array([bg.dhash_64 for bg in sach], dtype=np.uint64)
    anh_stack = np.stack([bg.mang_anh for bg in sach], axis=0)
    uf = _UnionFind(n)

    so_cap_ung_vien = 0
    so_cap_gan_trung = 0
    cap_xac_nhan: list[tuple[int, int, int, float]] = []

    for i in range(n - 1):
        xor_vec = dhashes[i + 1 :] ^ dhashes[i]
        khoang_cach = _BANG_POPCOUNT_U8[xor_vec.view(np.uint8).reshape(-1, 8)].sum(axis=1)
        chi_so_uv = np.flatnonzero(khoang_cach <= nguong_dhash) + (i + 1)
        if chi_so_uv.size == 0:
            continue
        so_cap_ung_vien += int(chi_so_uv.size)
        hieu = np.abs(anh_stack[chi_so_uv] - anh_stack[i])
        mae_vec = hieu.mean(axis=(1, 2, 3))
        for k, j in enumerate(chi_so_uv.tolist()):
            mae_val = float(mae_vec[k])
            if mae_val <= nguong_mae:
                so_cap_gan_trung += 1
                dist_val = int(khoang_cach[j - (i + 1)])
                uf.gop(i, j)
                cap_xac_nhan.append((i, j, dist_val, mae_val))

    goc_thanh_id: dict[int, int] = {}
    group_ids: list[int] = []
    thanh_vien_cum: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        goc = uf.tim(idx)
        if goc not in goc_thanh_id:
            goc_thanh_id[goc] = len(goc_thanh_id)
        gid = goc_thanh_id[goc]
        group_ids.append(gid)
        thanh_vien_cum[gid].append(idx)

    cum_nhieu_anh = [tv for tv in thanh_vien_cum.values() if len(tv) >= 2]
    cum_khac_lop = [tv for tv in cum_nhieu_anh if len({sach[idx].lop for idx in tv}) > 1]

    for i, j, dist_val, mae_val in cap_xac_nhan:
        gid = group_ids[i]
        su_kien.append(
            {
                "loai_su_kien": "cum_gan_trung",
                "hash_hoac_cum": f"group_{gid:04d}",
                "tap_goc": f"{sach[i].tap_goc}|{sach[j].tap_goc}",
                "lop": f"{sach[i].lop}|{sach[j].lop}",
                "duong_dan": f"{sach[i].duong_dan} <-> {sach[j].duong_dan}",
                "ghi_chu": f"dHash_hamming={dist_val}; MAE={mae_val:.5f}",
            }
        )

    thong_ke = {
        "so_cap_ung_vien_dhash": so_cap_ung_vien,
        "so_cap_xac_nhan_gan_trung": so_cap_gan_trung,
        "so_cum_gan_trung": len(cum_nhieu_anh),
        "tong_anh_trong_cum": sum(len(tv) for tv in cum_nhieu_anh),
        "kich_thuoc_cum_lon_nhat": max((len(tv) for tv in thanh_vien_cum.values()), default=1),
        "so_cum_khac_lop": len(cum_khac_lop),
    }
    return group_ids, thong_ke


def _chia_phan_tang_theo_nhom(
    sach: list[BanGhiAnh],
    ten_lop: list[str],
    group_ids: list[int],
    hat_giong: int,
    ty_le_val: float,
    ty_le_test: float,
) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(hat_giong)
    thanh_vien_cum: dict[int, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        thanh_vien_cum[gid].append(idx)

    chi_so_train: list[int] = []
    chi_so_val: list[int] = []
    chi_so_test: list[int] = []

    cum_theo_lop: dict[str, list[list[int]]] = defaultdict(list)
    for tv in thanh_vien_cum.values():
        cac_lop = {sach[i].lop for i in tv}
        if len(cac_lop) > 1:
            # Nếu một cụm gần trùng nối qua >= 2 lớp khác nhau, giữ trọn trong train để không rò rỉ sang val/test.
            chi_so_train.extend(tv)
        else:
            cum_theo_lop[next(iter(cac_lop))].append(tv)

    for lop in ten_lop:
        ds_cum = cum_theo_lop[lop]
        thu_tu = rng.permutation(len(ds_cum))
        ds_cum_xao = [ds_cum[k] for k in thu_tu]

        tong_anh_lop = sum(len(c) for c in ds_cum_xao)
        if len(ds_cum_xao) < 3:
            raise ValueError(f"Lớp '{lop}' chỉ có {len(ds_cum_xao)} nhóm độc lập, không đủ chia 3 tập.")

        muc_tieu_test = max(1, int(round(ty_le_test * tong_anh_lop)))
        muc_tieu_val = max(1, int(round(ty_le_val * tong_anh_lop)))

        da_chon = [False] * len(ds_cum_xao)
        dem_test = 0
        dem_val = 0

        # Chọn nguyên cụm cho test và val nhưng luôn chừa tối thiểu đủ số cụm còn lại cho các tập sau.
        con_lai_cum = len(ds_cum_xao)
        for idx_c, cum in enumerate(ds_cum_xao):
            if con_lai_cum <= 2 and dem_test > 0:
                break
            if dem_test == 0 or (dem_test + len(cum) <= muc_tieu_test + 1 and con_lai_cum - 1 >= 2):
                if abs((dem_test + len(cum)) - muc_tieu_test) <= abs(dem_test - muc_tieu_test) or dem_test == 0:
                    chi_so_test.extend(cum)
                    da_chon[idx_c] = True
                    dem_test += len(cum)
                    con_lai_cum -= 1
                    if dem_test >= muc_tieu_test:
                        break

        for idx_c, cum in enumerate(ds_cum_xao):
            if da_chon[idx_c]:
                continue
            if con_lai_cum <= 1 and dem_val > 0:
                break
            if dem_val == 0 or (dem_val + len(cum) <= muc_tieu_val + 1 and con_lai_cum - 1 >= 1):
                if abs((dem_val + len(cum)) - muc_tieu_val) <= abs(dem_val - muc_tieu_val) or dem_val == 0:
                    chi_so_val.extend(cum)
                    da_chon[idx_c] = True
                    dem_val += len(cum)
                    con_lai_cum -= 1
                    if dem_val >= muc_tieu_val:
                        break

        for idx_c, cum in enumerate(ds_cum_xao):
            if not da_chon[idx_c]:
                chi_so_train.extend(cum)

    return sorted(chi_so_train), sorted(chi_so_val), sorted(chi_so_test)


def _kiem_tra_khong_ro_ri_truoc_khi_luu(
    sach: list[BanGhiAnh],
    group_ids: list[int],
    idx_tr: list[int],
    idx_val: list[int],
    idx_te: list[int],
) -> None:
    tap_chi_so = {"train": idx_tr, "validation": idx_val, "test": idx_te}
    for ten_a, ten_b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        a, b = tap_chi_so[ten_a], tap_chi_so[ten_b]
        assert not ({sach[i].duong_dan for i in a} & {sach[i].duong_dan for i in b}), f"Trùng đường dẫn {ten_a}-{ten_b}"
        assert not ({sach[i].pixel_hash for i in a} & {sach[i].pixel_hash for i in b}), f"Trùng hash {ten_a}-{ten_b}"
        assert not ({group_ids[i] for i in a} & {group_ids[i] for i in b}), f"Trùng nhóm gần trùng {ten_a}-{ten_b}"


def chay_nap_du_lieu() -> dict[str, object]:
    """Thực hiện nạp ảnh gốc, khử trùng toàn cục, chia 70/15/15 và xuất cache + kiểm kê."""
    ten_lop, ban_ghi_tho, dem_goc, dem_hong, su_kien = _doc_toan_bo_anh_tho(
        THU_MUC_DU_LIEU_THO, KICH_THUOC_ANH, CACH_THU_NHO, KDL_FLOAT
    )
    lop_sang_id = {ten: idx for idx, ten in enumerate(ten_lop)}

    sach, dem_trung_cx, dem_xung_dot = _khu_trung_pixel_hash(ban_ghi_tho, su_kien)
    group_ids, tk_gan_trung = _gom_cum_gan_trung(
        sach, NGUONG_DHASH_GAN_TRUNG, NGUONG_MAE_GAN_TRUNG, su_kien
    )

    idx_tr, idx_val, idx_te = _chia_phan_tang_theo_nhom(
        sach, ten_lop, group_ids, HAT_GIONG, TY_LE_VAL, TY_LE_TEST
    )
    _kiem_tra_khong_ro_ri_truoc_khi_luu(sach, group_ids, idx_tr, idx_val, idx_te)

    def _dong_goi(ds_idx: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        X = np.stack([sach[i].mang_anh for i in ds_idx], axis=0).astype(KDL_FLOAT, copy=False)
        y = np.array([lop_sang_id[sach[i].lop] for i in ds_idx], dtype=np.int64)
        paths = np.array([sach[i].duong_dan for i in ds_idx])
        sizes = np.array([sach[i].kich_thuoc_goc for i in ds_idx], dtype=np.int32)
        hashes = np.array([sach[i].pixel_hash for i in ds_idx])
        groups = np.array([group_ids[i] for i in ds_idx], dtype=np.int64)
        return X, y, paths, sizes, hashes, groups

    X_tr, y_tr, p_tr, s_tr, h_tr, g_tr = _dong_goi(idx_tr)
    X_val, y_val, p_val, s_val, h_val, g_val = _dong_goi(idx_val)
    X_te, y_te, p_te, s_te, h_te, g_te = _dong_goi(idx_te)

    THU_MUC_DU_LIEU.mkdir(parents=True, exist_ok=True)
    THU_MUC_KET_QUA.mkdir(parents=True, exist_ok=True)
    duong_dan_cache = THU_MUC_DU_LIEU / f"cache_{KICH_THUOC_ANH}.npz"
    np.savez(
        duong_dan_cache,
        X_train=X_tr,
        X_val=X_val,
        X_test=X_te,
        y_train=y_tr,
        y_val=y_val,
        y_test=y_te,
        paths_train=p_tr,
        paths_val=p_val,
        paths_test=p_te,
        sizes_train=s_tr,
        sizes_val=s_val,
        sizes_test=s_te,
        hashes_train=h_tr,
        hashes_val=h_val,
        hashes_test=h_te,
        groups_train=g_tr,
        groups_val=g_val,
        groups_test=g_te,
        ten_lop=np.array(ten_lop),
        kich_thuoc_anh=np.int32(KICH_THUOC_ANH),
        cach_thu_nho=np.array(CACH_THU_NHO),
        resampling=np.array("BILINEAR"),
        hat_giong=np.int64(HAT_GIONG),
        ty_le_chia=np.array([TY_LE_TRAIN, TY_LE_VAL, TY_LE_TEST], dtype=np.float32),
    )

    dem_sach_tr = Counter(sach[i].lop for i in idx_tr)
    dem_sach_val = Counter(sach[i].lop for i in idx_val)
    dem_sach_te = Counter(sach[i].lop for i in idx_te)

    duong_dan_csv_lop = THU_MUC_KET_QUA / "kiem_ke_lop.csv"
    with duong_dan_csv_lop.open("w", newline="", encoding="utf-8") as f:
        truong = [
            "lop",
            "kaggle_train_goc",
            "kaggle_val_goc",
            "kaggle_test_goc",
            "kaggle_tong_goc",
            "anh_hong",
            "trung_chinh_xac_loai",
            "xung_dot_nhan_loai",
            "hop_le_duy_nhat",
            "train_sach",
            "val_sach",
            "test_sach",
        ]
        writer = csv.DictWriter(f, fieldnames=truong)
        writer.writeheader()
        for lop in ten_lop:
            tr_g = dem_goc[(lop, "train")]
            va_g = dem_goc[(lop, "validation")]
            te_g = dem_goc[(lop, "test")]
            tr_s = dem_sach_tr[lop]
            va_s = dem_sach_val[lop]
            te_s = dem_sach_te[lop]
            writer.writerow(
                {
                    "lop": lop,
                    "kaggle_train_goc": tr_g,
                    "kaggle_val_goc": va_g,
                    "kaggle_test_goc": te_g,
                    "kaggle_tong_goc": tr_g + va_g + te_g,
                    "anh_hong": dem_hong[lop],
                    "trung_chinh_xac_loai": dem_trung_cx[lop],
                    "xung_dot_nhan_loai": dem_xung_dot[lop],
                    "hop_le_duy_nhat": tr_s + va_s + te_s,
                    "train_sach": tr_s,
                    "val_sach": va_s,
                    "test_sach": te_s,
                }
            )

    duong_dan_csv_trung = THU_MUC_KET_QUA / "kiem_ke_trung_lap.csv"
    with duong_dan_csv_trung.open("w", newline="", encoding="utf-8") as f:
        truong_log = ["loai_su_kien", "hash_hoac_cum", "tap_goc", "lop", "duong_dan", "ghi_chu"]
        writer = csv.DictWriter(f, fieldnames=truong_log)
        writer.writeheader()
        writer.writerows(su_kien)

    return {
        "ten_lop": ten_lop,
        "duong_dan_cache": duong_dan_cache,
        "duong_dan_csv_lop": duong_dan_csv_lop,
        "duong_dan_csv_trung": duong_dan_csv_trung,
        "tong_goc": {
            tap: sum(dem_goc[(lop, tap)] for lop in ten_lop) for tap in CAC_TAP_KAGGLE
        },
        "tong_hong": sum(dem_hong.values()),
        "tong_trung_chinh_xac": sum(dem_trung_cx.values()),
        "tong_xung_dot_nhan": sum(dem_xung_dot.values()),
        "tong_hop_le_duy_nhat": len(sach),
        "tong_sach": {"train": len(idx_tr), "validation": len(idx_val), "test": len(idx_te)},
        "thong_ke_gan_trung": tk_gan_trung,
    }


def _in_bao_cao(ket_qua: dict[str, object]) -> None:
    csv_lop: Path = ket_qua["duong_dan_csv_lop"]  # type: ignore[assignment]
    tg = ket_qua["tong_goc"]  # type: ignore[assignment]
    ts = ket_qua["tong_sach"]  # type: ignore[assignment]
    gt = ket_qua["thong_ke_gan_trung"]  # type: ignore[assignment]

    print("=== KIỂM KÊ DỮ LIỆU DA-07 (PHƯƠNG ÁN 1: KHỬ TRÙNG TOÀN CỤC + CHIA 70/15/15) ===")
    print(f"Cấu hình resize : {KICH_THUOC_ANH}x{KICH_THUOC_ANH} ({CACH_THU_NHO}, Pillow BILINEAR), dtype={KDL_FLOAT}")
    print(
        f"Kaggle gốc      : train={tg['train']}, validation={tg['validation']}, test={tg['test']} "
        f"(tổng {sum(tg.values())}) | Tham chiếu đề tài: ~3.100 / ~350 / ~350"
    )
    print(
        f"Làm sạch        : ảnh hỏng={ket_qua['tong_hong']}, "
        f"trùng chính xác loại={ket_qua['tong_trung_chinh_xac']}, "
        f"xung đột nhãn loại={ket_qua['tong_xung_dot_nhan']}, "
        f"còn duy nhất sạch={ket_qua['tong_hop_le_duy_nhat']}"
    )
    print(
        f"Gần trùng       : ứng viên dHash<={NGUONG_DHASH_GAN_TRUNG}={gt['so_cap_ung_vien_dhash']} cặp | "
        f"xác nhận (MAE<={NGUONG_MAE_GAN_TRUNG})={gt['so_cap_xac_nhan_gan_trung']} cặp | "
        f"số cụm={gt['so_cum_gan_trung']} ({gt['tong_anh_trong_cum']} ảnh, max={gt['kich_thuoc_cum_lon_nhat']}, "
        f"cụm khác lớp={gt['so_cum_khac_lop']})"
    )
    print(
        f"Chia sạch 70/15/15 (HAT_GIONG={HAT_GIONG}): "
        f"train={ts['train']} ({100*ts['train']/ket_qua['tong_hop_le_duy_nhat']:.1f}%), "
        f"validation={ts['validation']} ({100*ts['validation']/ket_qua['tong_hop_le_duy_nhat']:.1f}%), "
        f"test={ts['test']} ({100*ts['test']/ket_qua['tong_hop_le_duy_nhat']:.1f}%)"
    )
    print("\n--- Bảng kiểm kê 36 lớp ---")
    print(f"{'Lớp':<16} {'Kg_Tr':>5} {'Kg_Va':>5} {'Kg_Te':>5} {'Trùng':>5} {'XĐột':>4} {'DuyNh':>5} | {'Tr':>4} {'Va':>4} {'Te':>4}")
    print("-" * 74)
    with csv_lop.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            print(
                f"{row['lop']:<16} {row['kaggle_train_goc']:>5} {row['kaggle_val_goc']:>5} {row['kaggle_test_goc']:>5} "
                f"{row['trung_chinh_xac_loai']:>5} {row['xung_dot_nhan_loai']:>4} {row['hop_le_duy_nhat']:>5} | "
                f"{row['train_sach']:>4} {row['val_sach']:>4} {row['test_sach']:>4}"
            )
    print(f"\nĐã lưu cache: {ket_qua['duong_dan_cache']}")
    print(f"Đã lưu bảng lớp: {ket_qua['duong_dan_csv_lop']}")
    print(f"Đã lưu log trùng lặp: {ket_qua['duong_dan_csv_trung']}")


if __name__ == "__main__":
    _in_bao_cao(chay_nap_du_lieu())
