"""Khám phá dữ liệu ảnh sạch DA-07 và xuất 6 biểu đồ EDA khác loại ra results/hinh/."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from experiments.cau_hinh import (
    HAT_GIONG,
    KICH_THUOC_ANH,
    THU_MUC_DU_LIEU,
    THU_MUC_HINH,
    THU_MUC_KET_QUA,
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    }
)

NHOM_NONG_SAN: dict[str, tuple[str, str, str]] = {
    "Quả ngọt": ("#1D4ED8", "o", "apple,banana,grapes,kiwi,lemon,mango,orange,pear,pineapple,pomegranate,watermelon"),
    "Rau lá & hoa cải": ("#0F766E", "s", "cabbage,cauliflower,lettuce,spinach"),
    "Củ & rễ": ("#B45309", "^", "beetroot,carrot,garlic,ginger,onion,potato,raddish,sweetpotato,turnip"),
    "Quả nấu & họ ớt": ("#6D28D9", "D", "bell pepper,capsicum,chilli pepper,cucumber,eggplant,jalepeno,paprika,tomato"),
    "Ngô & họ đậu": ("#334155", "P", "corn,peas,soy beans,sweetcorn"),
}


def _tao_ban_do_nhom(ten_lop: list[str]) -> dict[str, str]:
    lop_sang_nhom: dict[str, str] = {}
    for ten_nhom, (_, _, ds_chuoi) in NHOM_NONG_SAN.items():
        for lop in ds_chuoi.split(","):
            lop_sang_nhom[lop.strip()] = ten_nhom
    thieu = set(ten_lop) - set(lop_sang_nhom)
    if thieu:
        raise ValueError(f"Thiếu ánh xạ nhóm cho lớp: {sorted(thieu)}")
    return lop_sang_nhom


def _ve_eda_01_luoi_anh(
    X_tr: np.ndarray, y_tr: np.ndarray, ten_lop: list[str], thu_muc_hinh: Path
) -> Path:
    fig, axes = plt.subplots(6, 6, figsize=(13, 13.5), constrained_layout=True)
    for idx, ax in enumerate(axes.ravel()):
        chi_so = np.flatnonzero(y_tr == idx)
        anh = np.clip(X_tr[chi_so[0]], 0.0, 1.0)
        ax.imshow(anh)
        ax.set_title(f"{ten_lop[idx]} (n={len(chi_so)})", fontsize=9, fontweight="bold", color="#0F172A", pad=4)
        ax.set_xlabel("Rộng (64 px)", fontsize=7, color="#475569")
        ax.set_ylabel("Cao (64 px)", fontsize=7, color="#475569")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"EDA 01: Ảnh mẫu đại diện 36 lớp nông sản trên tập train sạch ({KICH_THUOC_ANH}×{KICH_THUOC_ANH} pixel)",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "eda_01_luoi_anh_36_lop.png"
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)
    return duong_dan


def _ve_eda_02_so_anh_theo_lop(duong_dan_csv: Path, thu_muc_hinh: Path) -> tuple[Path, dict[str, object]]:
    dong_csv = list(csv.DictReader(duong_dan_csv.open("r", encoding="utf-8")))
    dong_csv.sort(key=lambda r: (int(r["hop_le_duy_nhat"]), r["lop"]))

    cac_lop = [r["lop"] for r in dong_csv]
    tr = np.array([int(r["train_sach"]) for r in dong_csv])
    va = np.array([int(r["val_sach"]) for r in dong_csv])
    te = np.array([int(r["test_sach"]) for r in dong_csv])
    tong = tr + va + te
    y_pos = np.arange(len(cac_lop))

    fig, ax = plt.subplots(figsize=(12, 10.5), constrained_layout=True)
    ax.barh(y_pos, tr, color="#1D4ED8", edgecolor="#0F172A", linewidth=0.5, label="Train sạch (~70%)")
    ax.barh(
        y_pos, va, left=tr, color="#B45309", edgecolor="#0F172A", linewidth=0.5, hatch="///", label="Validation sạch (~15%)"
    )
    ax.barh(
        y_pos,
        te,
        left=tr + va,
        color="#6D28D9",
        edgecolor="#0F172A",
        linewidth=0.5,
        hatch="...",
        label="Test sạch (~15%)",
    )

    for i, val_tong in enumerate(tong):
        ax.text(val_tong + 1.0, i, f"{val_tong} ({tr[i]}/{va[i]}/{te[i]})", va="center", fontsize=7.8, color="#0F172A")

    idx_min = int(np.argmin(tong))
    idx_max = int(np.argmax(tong))
    ax.get_yticklabels()
    ax.set_yticks(y_pos, labels=cac_lop)
    for tick_idx, nhan in enumerate(ax.get_yticklabels()):
        if tick_idx in (idx_min, idx_max):
            nhan.set_fontweight("bold")
            nhan.set_color("#B91C1C" if tick_idx == idx_min else "#1D4ED8")

    ax.annotate(
        f"Ít nhất: {cac_lop[idx_min]} ({tong[idx_min]} ảnh)",
        xy=(tong[idx_min], idx_min),
        xytext=(tong[idx_min] + 18, idx_min + 1.2),
        arrowprops={"arrowstyle": "->", "color": "#B91C1C", "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color="#B91C1C",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FEF2F2", "ec": "#B91C1C"},
    )
    ax.annotate(
        f"Nhiều nhất: {cac_lop[idx_max]} ({tong[idx_max]} ảnh)",
        xy=(tong[idx_max], idx_max),
        xytext=(tong[idx_max] - 32, idx_max - 4.5),
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color="#1D4ED8",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#EFF6FF", "ec": "#1D4ED8"},
    )

    ax.set_xlim(0, float(tong.max()) + 28)
    ax.set_xlabel("Số lượng ảnh hợp lệ sau khử trùng (ảnh)")
    ax.set_ylabel("Loại nông sản (36 lớp)")
    ax.set_title("EDA 02: Phân bố số ảnh sạch theo lớp ở ba tập Train / Validation / Test", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)

    duong_dan = thu_muc_hinh / "eda_02_so_anh_theo_lop.png"
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)

    tk = {
        "min_lop": cac_lop[idx_min],
        "min_tong": int(tong[idx_min]),
        "min_tr": int(tr[idx_min]),
        "max_lop": cac_lop[idx_max],
        "max_tong": int(tong[idx_max]),
        "max_tr": int(tr[idx_max]),
        "trung_vi_tong": float(np.median(tong)),
    }
    return duong_dan, tk


def _ve_eda_03_anh_trung_binh(
    X_tr: np.ndarray, y_tr: np.ndarray, ten_lop: list[str], thu_muc_hinh: Path
) -> Path:
    lop_tieu_bieu = [
        ("apple", "Quả đỏ/xanh"),
        ("tomato", "Quả đỏ"),
        ("bell pepper", "Ớt chuông"),
        ("spinach", "Rau lá xanh"),
        ("lettuce", "Rau lá xanh"),
        ("cabbage", "Bắp cải"),
        ("banana", "Quả thuôn vàng"),
        ("carrot", "Củ cam dài"),
        ("corn", "Bắp vàng"),
    ]
    lop_sang_id = {ten: idx for idx, ten in enumerate(ten_lop)}
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 9.8), constrained_layout=True)

    for ax, (lop, nhom_mo_ta) in zip(axes.ravel(), lop_tieu_bieu):
        chi_so = np.flatnonzero(y_tr == lop_sang_id[lop])
        anh_tb = np.clip(X_tr[chi_so].mean(axis=0), 0.0, 1.0)
        ax.imshow(anh_tb)
        ax.set_title(f"{lop} ({nhom_mo_ta})\nn={len(chi_so)} ảnh train", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Chiều rộng (64 px)", fontsize=8, color="#475569")
        ax.set_ylabel("Chiều cao (64 px)", fontsize=8, color="#475569")
        ax.set_xticks([0, 31, 63])
        ax.set_yticks([0, 31, 63])

    fig.suptitle(
        "EDA 03: Ảnh trung bình trên tập train của 9 lớp tiêu biểu (64×64 pixel)",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "eda_03_anh_trung_binh.png"
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)
    return duong_dan


def _ve_eda_04_mau_trung_binh_hsv(
    X_tr: np.ndarray, y_tr: np.ndarray, ten_lop: list[str], thu_muc_hinh: Path
) -> tuple[Path, list[tuple[str, float, float, float]]]:
    hsv_tr = mcolors.rgb_to_hsv(np.clip(X_tr, 0.0, 1.0))
    ds_chi_so: list[tuple[str, float, float, float]] = []
    mau_rgb: list[np.ndarray] = []

    for idx, lop in enumerate(ten_lop):
        mask = y_tr == idx
        h_vals = hsv_tr[mask, :, :, 0]
        s_vals = hsv_tr[mask, :, :, 1]
        v_vals = hsv_tr[mask, :, :, 2]

        # Trung bình vòng tròn cho sắc độ H để màu đỏ quanh 0° và 360° không bị kéo về 180°.
        goc = 2.0 * np.pi * h_vals
        h_tb = (np.arctan2(np.mean(np.sin(goc)), np.mean(np.cos(goc))) % (2.0 * np.pi)) / (2.0 * np.pi)
        s_tb = float(np.mean(s_vals))
        v_tb = float(np.mean(v_vals))
        h_do = float(h_tb * 360.0)
        ds_chi_so.append((lop, h_do, s_tb, v_tb))
        mau_rgb.append(mcolors.hsv_to_rgb([h_tb, s_tb, v_tb]))

    h_arr = np.array([x[1] for x in ds_chi_so])
    s_arr = np.array([x[2] for x in ds_chi_so])
    v_arr = np.array([x[3] for x in ds_chi_so])

    fig, (ax_toan_canh, ax) = plt.subplots(
        2, 1, figsize=(13.5, 9.6), gridspec_kw={"height_ratios": [1.0, 4.5]}, constrained_layout=True
    )

    ax_toan_canh.axvspan(0, 30, color="#FEE2E2", alpha=0.28)
    ax_toan_canh.axvspan(30, 75, color="#FEF3C7", alpha=0.32)
    ax_toan_canh.axvspan(75, 165, color="#D1FAE5", alpha=0.28)
    ax_toan_canh.axvspan(165, 360, color="#E2E8F0", alpha=0.25, label="Vùng lam–tím (165°–360°): không có tâm màu lớp nào")
    ax_toan_canh.scatter(h_arr, s_arr, s=45, c=mau_rgb, edgecolors="#0F172A", linewidths=0.7)
    ax_toan_canh.axvspan(0, 102, fill=False, edgecolor="#1D4ED8", linestyle="--", linewidth=1.4, label="Khung phóng đại bên dưới (0°–102°)")
    ax_toan_canh.set_xlim(-5, 365)
    ax_toan_canh.set_ylim(0.20, 0.66)
    ax_toan_canh.set_xticks(np.arange(0, 361, 30))
    ax_toan_canh.set_ylabel("S (tỉ lệ)", fontsize=8.5)
    ax_toan_canh.set_title("Toàn dải sắc độ 0°–360° (36 lớp tập trung hoàn toàn trong dải 12°–90°)", fontsize=10, fontweight="bold")
    ax_toan_canh.grid(True, linestyle=":", alpha=0.35)
    ax_toan_canh.legend(loc="upper right", fontsize=8.5, frameon=True)

    ax.axvspan(0, 30, color="#FEE2E2", alpha=0.22, label="Vùng đỏ–cam (0°–30°)")
    ax.axvspan(30, 75, color="#FEF3C7", alpha=0.25, label="Vùng vàng (30°–75°)")
    ax.axvspan(75, 105, color="#D1FAE5", alpha=0.22, label="Vùng lục (75°–105°)")

    ax.scatter(
        h_arr,
        s_arr,
        s=110.0 + 620.0 * (v_arr ** 2),
        c=mau_rgb,
        edgecolors="#0F172A",
        linewidths=1.2,
        alpha=0.92,
        zorder=3,
    )

    # Đẩy lặp nhẹ vị trí đặt nhãn trong không gian chuẩn hóa để 36 tên lớp không đè lên nhau.
    h_span = 102.0
    s_min_lim = max(0.20, float(s_arr.min()) - 0.04)
    s_max_lim = min(0.66, float(s_arr.max()) + 0.05)
    s_span = s_max_lim - s_min_lim
    pos_x = h_arr.copy()
    pos_y = s_arr.copy() + 0.014
    for _ in range(90):
        for i in range(len(pos_x)):
            for j in range(i + 1, len(pos_x)):
                dx = (pos_x[i] - pos_x[j]) / h_span
                dy = (pos_y[i] - pos_y[j]) / s_span
                if abs(dx) < 0.085 and abs(dy) < 0.042:
                    dau_y = 1.0 if (pos_y[i] >= pos_y[j]) else -1.0
                    dau_x = 1.0 if (pos_x[i] >= pos_x[j]) else -1.0
                    pos_y[i] += dau_y * 0.0045
                    pos_y[j] -= dau_y * 0.0045
                    pos_x[i] += dau_x * 0.65
                    pos_x[j] -= dau_x * 0.65
            pos_x[i] = float(np.clip(pos_x[i], 4.0, 96.0))
            pos_y[i] = float(np.clip(pos_y[i], s_min_lim + 0.012, s_max_lim - 0.015))

    for idx, lop in enumerate(ten_lop):
        ax.annotate(
            lop,
            (h_arr[idx], s_arr[idx]),
            xytext=(pos_x[idx], pos_y[idx]),
            textcoords="data",
            ha="center",
            va="center",
            fontsize=8.0,
            color="#0F172A",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.6, "alpha": 0.75},
            bbox={"boxstyle": "round,pad=0.12", "fc": "#FFFFFF", "ec": "none", "alpha": 0.72},
            zorder=4,
        )

    for v_moc in (0.4, 0.6, 0.8):
        ax.scatter([], [], s=110.0 + 620.0 * (v_moc ** 2), color="#CBD5E1", edgecolors="#0F172A", label=f"Độ sáng V = {v_moc:.1f}")

    ax.set_xlim(0, 102)
    ax.set_ylim(s_min_lim, s_max_lim)
    ax.set_xticks(np.arange(0, 106, 15))
    ax.set_xlabel("Sắc độ trung bình vòng tròn H (độ, vùng tập trung 0°–102°)")
    ax.set_ylabel("Độ bão hòa màu trung bình S (tỉ lệ, 0–1)")
    ax.set_title("EDA 04: Đặc trưng màu HSV trung bình của 36 lớp nông sản trên tập train (phóng đại vùng 0°–102°)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", ncol=2, fontsize=8.3, frameon=True)

    duong_dan = thu_muc_hinh / "eda_04_mau_trung_binh_hsv.png"
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)
    return duong_dan, ds_chi_so


def _ve_eda_05_phan_bo_kich_thuoc_goc(
    sizes_all: np.ndarray, thu_muc_hinh: Path
) -> tuple[Path, dict[str, float]]:
    rong = sizes_all[:, 0].astype(np.float64)
    cao = sizes_all[:, 1].astype(np.float64)
    ti_le = rong / np.maximum(cao, 1.0)

    fig = plt.figure(figsize=(10.5, 9.2))
    gs = fig.add_gridspec(
        2, 2, width_ratios=(4.2, 1.1), height_ratios=(1.1, 4.2), hspace=0.06, wspace=0.06
    )
    ax_main = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)

    ax_main.scatter(rong, cao, s=14, alpha=0.38, color="#1D4ED8", edgecolors="none", label=f"Ảnh gốc (n={len(rong)})")
    gioi_han_min = min(float(rong.min()), float(cao.min()), 48.0) * 0.85
    gioi_han_max = max(float(rong.max()), float(cao.max())) * 1.15
    moc_duong = np.array([gioi_han_min, gioi_han_max])
    ax_main.plot(moc_duong, moc_duong, linestyle="--", color="#B45309", linewidth=1.6, label="Tỉ lệ vuông 1:1 (Rộng = Cao)")
    ax_main.scatter([KICH_THUOC_ANH], [KICH_THUOC_ANH], s=110, marker="X", color="#B91C1C", zorder=5, label=f"Đích thu nhỏ ({KICH_THUOC_ANH}×{KICH_THUOC_ANH} px)")

    ax_main.set_xscale("log")
    ax_main.set_yscale("log")
    ax_main.set_xlim(gioi_han_min, gioi_han_max)
    ax_main.set_ylim(gioi_han_min, gioi_han_max)
    ax_main.set_xlabel("Chiều rộng ảnh gốc (pixel, thang log)")
    ax_main.set_ylabel("Chiều cao ảnh gốc (pixel, thang log)")
    ax_main.grid(True, which="both", linestyle=":", alpha=0.4)
    ax_main.legend(loc="lower right", frameon=True, fontsize=8.5)

    hop_thong_ke = (
        f"Rộng (px): min={int(rong.min())}, trung vị={int(np.median(rong))}, max={int(rong.max())}\n"
        f"Cao (px) : min={int(cao.min())}, trung vị={int(np.median(cao))}, max={int(cao.max())}\n"
        f"Tỉ lệ W/H: min={ti_le.min():.2f}, trung vị={np.median(ti_le):.2f}, max={ti_le.max():.2f}"
    )
    ax_main.text(
        0.03,
        0.97,
        hop_thong_ke,
        transform=ax_main.transAxes,
        va="top",
        fontsize=8.5,
        family="DejaVu Sans Mono",
        bbox={"boxstyle": "round,pad=0.4", "fc": "#FFFFFF", "ec": "#334155", "alpha": 0.92},
    )

    bins_log_w = np.geomspace(float(rong.min()), float(rong.max()), 32)
    bins_log_h = np.geomspace(float(cao.min()), float(cao.max()), 32)
    ax_top.hist(rong, bins=bins_log_w, color="#1D4ED8", alpha=0.75, edgecolor="#0F172A", linewidth=0.5)
    ax_top.set_ylabel("Số ảnh (ảnh)", fontsize=8.5)
    ax_top.tick_params(labelbottom=False)
    ax_top.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_top.set_title("EDA 05: Phân bố kích thước ảnh gốc trước khi thu nhỏ về 64×64 pixel", fontweight="bold", pad=10)

    ax_right.hist(cao, bins=bins_log_h, orientation="horizontal", color="#6D28D9", alpha=0.75, edgecolor="#0F172A", linewidth=0.5)
    ax_right.set_xlabel("Số ảnh (ảnh)", fontsize=8.5)
    ax_right.tick_params(labelleft=False)
    ax_right.grid(True, axis="x", linestyle=":", alpha=0.35)

    duong_dan = thu_muc_hinh / "eda_05_phan_bo_kich_thuoc_goc.png"
    fig.savefig(duong_dan, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return duong_dan, {
        "w_min": float(rong.min()),
        "w_med": float(np.median(rong)),
        "w_max": float(rong.max()),
        "h_min": float(cao.min()),
        "h_med": float(np.median(cao)),
        "h_max": float(cao.max()),
        "ratio_min": float(ti_le.min()),
        "ratio_med": float(np.median(ti_le)),
        "ratio_max": float(ti_le.max()),
    }


def _ve_eda_06_scatter_pca_2d(
    X_tr: np.ndarray, y_tr: np.ndarray, ten_lop: list[str], thu_muc_hinh: Path
) -> tuple[Path, np.ndarray]:
    lop_sang_nhom = _tao_ban_do_nhom(ten_lop)
    X_flat = X_tr.reshape(X_tr.shape[0], -1)
    pca = PCA(n_components=2, svd_solver="randomized", random_state=HAT_GIONG)
    Z = pca.fit_transform(X_flat)
    ty_le_pv = pca.explained_variance_ratio_ * 100.0

    nhom_theo_mau = np.array([lop_sang_nhom[ten_lop[idx]] for idx in y_tr])

    vi_tri_nhan_tam = {
        "Quả ngọt": (35, -36),
        "Rau lá & hoa cải": (-140, -34),
        "Củ & rễ": (32, 34),
        "Quả nấu & họ ớt": (24, -42),
        "Ngô & họ đậu": (-135, 32),
    }

    fig, ax = plt.subplots(figsize=(11.5, 8.0), constrained_layout=True)
    for ten_nhom, (mau, ky_hieu, _) in NHOM_NONG_SAN.items():
        mask = nhom_theo_mau == ten_nhom
        ax.scatter(
            Z[mask, 0],
            Z[mask, 1],
            c=mau,
            marker=ky_hieu,
            s=30,
            alpha=0.68,
            edgecolors="#FFFFFF",
            linewidths=0.4,
            label=f"{ten_nhom} (n={int(mask.sum())})",
        )
        tam = Z[mask].mean(axis=0)
        ax.scatter(
            [tam[0]],
            [tam[1]],
            c=mau,
            marker=ky_hieu,
            s=190,
            edgecolors="#0F172A",
            linewidths=1.8,
            zorder=5,
        )
        dx, dy = vi_tri_nhan_tam[ten_nhom]
        ax.annotate(
            f"Tâm {ten_nhom}",
            (tam[0], tam[1]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#0F172A",
            arrowprops={"arrowstyle": "->", "color": mau, "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FFFFFF", "ec": mau, "alpha": 0.92},
            zorder=6,
        )

    ax.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.8)
    ax.axvline(0.0, color="#94A3B8", linestyle="--", linewidth=0.8)
    ax.set_xlabel(f"Thành phần chính PC1 ({ty_le_pv[0]:.2f}% phương sai giải thích)")
    ax.set_ylabel(f"Thành phần chính PC2 ({ty_le_pv[1]:.2f}% phương sai giải thích)")
    ax.set_title(
        f"EDA 06: Chiếu PCA 2D nhánh điểm ảnh thô trên tập train (tổng 2 trục = {ty_le_pv.sum():.2f}% phương sai)",
        fontweight="bold",
    )
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", frameon=True, title="Nhóm nông sản (màu + hình dạng)")

    duong_dan = thu_muc_hinh / "eda_06_scatter_pca_2d.png"
    fig.savefig(duong_dan, dpi=150)
    plt.close(fig)
    return duong_dan, ty_le_pv


def chay_kham_pha() -> dict[str, object]:
    """Sinh đủ 6 biểu đồ EDA vào results/hinh/ và trả về các số liệu thống kê."""
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    cache = np.load(THU_MUC_DU_LIEU / f"cache_{KICH_THUOC_ANH}.npz")
    X_tr = cache["X_train"]
    y_tr = cache["y_train"]
    ten_lop = [str(x) for x in cache["ten_lop"]]
    sizes_all = np.concatenate([cache["sizes_train"], cache["sizes_val"], cache["sizes_test"]], axis=0)

    p1 = _ve_eda_01_luoi_anh(X_tr, y_tr, ten_lop, THU_MUC_HINH)
    p2, tk2 = _ve_eda_02_so_anh_theo_lop(THU_MUC_KET_QUA / "kiem_ke_lop.csv", THU_MUC_HINH)
    p3 = _ve_eda_03_anh_trung_binh(X_tr, y_tr, ten_lop, THU_MUC_HINH)
    p4, hsv_list = _ve_eda_04_mau_trung_binh_hsv(X_tr, y_tr, ten_lop, THU_MUC_HINH)
    p5, tk5 = _ve_eda_05_phan_bo_kich_thuoc_goc(sizes_all, THU_MUC_HINH)
    p6, pv2 = _ve_eda_06_scatter_pca_2d(X_tr, y_tr, ten_lop, THU_MUC_HINH)

    hsv_theo_s_max = max(hsv_list, key=lambda x: x[2])
    hsv_theo_s_min = min(hsv_list, key=lambda x: x[2])
    la_xanh = [x for x in hsv_list if x[0] in ("spinach", "lettuce", "cabbage", "cucumber", "peas")]
    do_cam = [x for x in hsv_list if x[0] in ("apple", "tomato", "carrot", "orange")]

    print("=== TÓM TẮT SỐ LIỆU EDA (BƯỚC B2) ===")
    print("6 hình đã tạo:", [p.name for p in (p1, p2, p3, p4, p5, p6)])
    print(f"EDA 02 min/max tổng ảnh sạch: min={tk2['min_lop']} ({tk2['min_tong']}), max={tk2['max_lop']} ({tk2['max_tong']}), trung vị={tk2['trung_vi_tong']:.1f}")
    print(f"EDA 04 S max={hsv_theo_s_max}, S min={hsv_theo_s_min}")
    print(f"EDA 04 nhóm xanh lá (H,S,V): {[(x[0], round(x[1],1), round(x[2],2), round(x[3],2)) for x in la_xanh]}")
    print(f"EDA 04 nhóm đỏ-cam (H,S,V): {[(x[0], round(x[1],1), round(x[2],2), round(x[3],2)) for x in do_cam]}")
    print(f"EDA 05 kích thước gốc: W=[{int(tk5['w_min'])}, med={int(tk5['w_med'])}, {int(tk5['w_max'])}], H=[{int(tk5['h_min'])}, med={int(tk5['h_med'])}, {int(tk5['h_max'])}], ratio=[{tk5['ratio_min']:.2f}, {tk5['ratio_max']:.2f}]")
    print(f"EDA 06 PCA 2D phương sai: PC1={pv2[0]:.2f}%, PC2={pv2[1]:.2f}%, tổng={pv2.sum():.2f}%")

    return {
        "files": [p1, p2, p3, p4, p5, p6],
        "tk2": tk2,
        "hsv_list": hsv_list,
        "tk5": tk5,
        "pv2": pv2,
    }


if __name__ == "__main__":
    chay_kham_pha()
