"""Sinh toàn bộ 9 hình báo cáo thực nghiệm từ dữ liệu đã chốt trong results/."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.cluster.hierarchy import dendrogram

_THU_MUC_GOC = Path(__file__).resolve().parent.parent
if str(_THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(_THU_MUC_GOC))

from experiments.cau_hinh import THU_MUC_HINH, THU_MUC_KET_QUA

DPI_XUAT = 200

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
    }
)

MAU_NHANH = {
    "pixel": "#1D4ED8",
    "bieu_do_mau": "#0F766E",
    "ghep_chuan_hoa": "#B45309",
    "ghep_tho": "#64748B",
}

NHAN_NHANH = {
    "pixel": "Điểm ảnh thô (Pixel)",
    "bieu_do_mau": "Biểu đồ màu HSV (B=32)",
    "ghep_chuan_hoa": "Ghép chuẩn hóa phương sai",
    "ghep_tho": "Ghép thô (không chuẩn hóa)",
}

NHAN_MO_HINH = {
    "tam_lop_tu_viet": "Tâm lớp tự cài (BoPhanLopTamLop)",
    "knn_sklearn": "k-NN đối chiếu (k=5, sklearn)",
    "logreg_sklearn": "Logistic Regression đối chiếu (sklearn)",
}

TEN_NHOM_VI = {
    "cu_re_va_hanh_toi": "Củ, rễ & hành tỏi",
    "ho_ot_va_gia_vi_cay": "Họ ớt & gia vị cay",
    "qua_nau_an_va_hat_dau": "Quả nấu ăn & hạt đậu",
    "qua_nhiet_doi_va_cam_chanh": "Quả nhiệt đới & cam chanh",
    "qua_thit_va_mong": "Quả thịt & mọng",
    "rau_an_la_va_hoa": "Rau ăn lá & hoa",
}


def _doc_csv(duong_dan: Path) -> list[dict[str, str]]:
    with duong_dan.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _dinh_dang_doi_sanh(ma: str) -> str:
    if ma.startswith("pca_chung_vs_"):
        nhom = ma.removeprefix("pca_chung_vs_")
        return f"PCA chung vs {TEN_NHOM_VI.get(nhom, nhom)}"
    if ma == "rau_an_la_va_hoa_vs_qua_thit_va_mong":
        return "Rau ăn lá & hoa vs Quả thịt & mọng"
    return ma


def _ve_fig_01_phuong_sai_va_eigenfruits(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    du_lieu = np.load(thu_muc_kq / "pca_thanh_phan.npz", allow_pickle=True)
    cum_px = np.asarray(du_lieu["cum_var_pixel"], dtype=np.float64) * 100.0
    cum_mau_full = np.asarray(du_lieu["cum_var_mau"], dtype=np.float64) * 100.0
    evr_px = np.asarray(du_lieu["evr_pixel"], dtype=np.float64) * 100.0
    pc_px_16 = np.asarray(du_lieu["pc_pixel_16"], dtype=np.float32)

    # Nhánh biểu đồ màu có trần hạng 3B - 3 = 93 (đạt 100% tại k=93).
    tran_mau = min(93, len(cum_mau_full))
    cum_mau = cum_mau_full[:tran_mau]

    k_px = np.arange(1, len(cum_px) + 1)
    k_mau = np.arange(1, len(cum_mau) + 1)

    k90_px = int(np.searchsorted(cum_px, 90.0) + 1)
    k95_px = int(np.searchsorted(cum_px, 95.0) + 1)
    k90_mau = int(np.searchsorted(cum_mau, 90.0) + 1)
    k95_mau = int(np.searchsorted(cum_mau, 95.0) + 1)

    fig = plt.figure(figsize=(15.5, 9.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.34)

    ax_top = fig.add_subplot(gs[0])
    ax_top.plot(
        k_px,
        cum_px,
        color=MAU_NHANH["pixel"],
        linewidth=2.2,
        label=f"Điểm ảnh thô (12.288 chiều, tối đa k={len(cum_px)})",
    )
    ax_top.plot(
        k_mau,
        cum_mau,
        color=MAU_NHANH["bieu_do_mau"],
        linewidth=2.4,
        label=f"Biểu đồ màu HSV (96 chiều, trần hạng k={tran_mau})",
    )
    ax_top.axhline(90.0, color="#D97706", linestyle="--", linewidth=1.2, label="Mốc 90% phương sai")
    ax_top.axhline(95.0, color="#DC2626", linestyle=":", linewidth=1.3, label="Mốc 95% phương sai")

    diem_moc = [
        (k90_mau, cum_mau[k90_mau - 1], MAU_NHANH["bieu_do_mau"], f"HSV 90%: k={k90_mau}", (-15, -24)),
        (k95_mau, cum_mau[k95_mau - 1], MAU_NHANH["bieu_do_mau"], f"HSV 95%: k={k95_mau}", (12, -16)),
        (tran_mau, cum_mau[-1], MAU_NHANH["bieu_do_mau"], f"HSV 100%: k={tran_mau}", (10, -14)),
        (k90_px, cum_px[k90_px - 1], MAU_NHANH["pixel"], f"Pixel 90%: k={k90_px}", (12, -22)),
        (k95_px, cum_px[k95_px - 1], MAU_NHANH["pixel"], f"Pixel 95%: k={k95_px}", (12, -18)),
    ]
    for x_m, y_m, mau_m, txt_m, offset_m in diem_moc:
        ax_top.scatter([x_m], [y_m], color=mau_m, edgecolor="#FFFFFF", s=55, zorder=5)
        ax_top.annotate(
            txt_m,
            (x_m, y_m),
            xytext=offset_m,
            textcoords="offset points",
            fontsize=8.3,
            fontweight="bold",
            color=mau_m,
            arrowprops={"arrowstyle": "->", "color": mau_m, "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFFFF", "ec": mau_m, "alpha": 0.92},
        )

    ax_top.set_xscale("log")
    ax_top.set_xlim(1, len(cum_px) * 1.12)
    ax_top.set_ylim(38, 105)
    moc_ticks = [1, 2, 5, 10, 15, 23, 50, 93, 170, 383, 1000, 2025]
    ax_top.set_xticks(moc_ticks)
    ax_top.set_xticklabels([str(t) for t in moc_ticks])
    ax_top.minorticks_off()
    ax_top.set_xlabel("Số chiều thành phần chính k (thang log)")
    ax_top.set_ylabel("Phương sai tích lũy (%)")
    ax_top.set_title(
        "Panel A — Đường cong phương sai tích lũy PCA: Điểm ảnh thô vs Biểu đồ màu HSV",
        fontweight="bold",
        color="#0F172A",
    )
    ax_top.grid(True, linestyle="--", alpha=0.35)
    ax_top.legend(loc="lower right", frameon=True, fontsize=8.6)

    gs_bot = gs[1].subgridspec(2, 8, wspace=0.08, hspace=0.28)
    ax_title_b = fig.add_subplot(gs[1])
    ax_title_b.axis("off")
    ax_title_b.set_title(
        "Panel B — 16 \"Rau củ riêng\" (Eigenfruits) đầu tiên của nhánh Điểm ảnh thô (chuẩn hóa min-max từng thành phần)",
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )

    for idx in range(16):
        ax_img = fig.add_subplot(gs_bot[idx // 8, idx % 8])
        pc = pc_px_16[idx].astype(np.float32)
        c_min = float(pc.min())
        c_max = float(pc.max())
        anh = (pc - c_min) / max(c_max - c_min, 1e-8)
        ax_img.imshow(np.clip(anh, 0.0, 1.0))
        ax_img.set_title(f"PC{idx + 1} ({evr_px[idx]:.2f}%)", fontsize=8.4, fontweight="bold", color="#0F172A", pad=3)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    fig.suptitle(
        "Hình 1: Bảo toàn phương sai theo k và trực quan hóa 16 thành phần chính đầu tiên trên tập Train sạch",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    duong_dan = thu_muc_hinh / "fig_01_phuong_sai_va_eigenfruits.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_02_duong_cong_macro_f1_theo_k(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    rows = _doc_csv(thu_muc_kq / "hai_nhanh.csv")
    rows_bl = _doc_csv(thu_muc_kq / "baseline_khong_giam_chieu.csv")

    bl_ngau_nhien = next(float(r["macro_f1_mean"]) for r in rows_bl if "ngau nhien" in r["ten_baseline"])
    bl_pixel_tho = next(float(r["macro_f1_mean"]) for r in rows_bl if "khong PCA" in r["ten_baseline"])

    ds_mo_hinh = ["tam_lop_tu_viet", "knn_sklearn", "logreg_sklearn"]
    cau_hinh_nhanh = [
        ("pixel", MAU_NHANH["pixel"], "-", "o", 2.0, NHAN_NHANH["pixel"]),
        ("bieu_do_mau", MAU_NHANH["bieu_do_mau"], "-", "s", 2.1, NHAN_NHANH["bieu_do_mau"]),
        ("ghep_chuan_hoa", MAU_NHANH["ghep_chuan_hoa"], "-", "D", 2.4, NHAN_NHANH["ghep_chuan_hoa"]),
        ("ghep_tho", MAU_NHANH["ghep_tho"], "--", "^", 1.7, NHAN_NHANH["ghep_tho"]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.9), sharey=True, constrained_layout=True)

    for ax, mh in zip(axes, ds_mo_hinh):
        for nhanh, mau, ls, marker, lw, nhan in cau_hinh_nhanh:
            loc = [
                r
                for r in rows
                if r["mo_hinh"] == mh and r["nhanh"] == nhanh and r["macro_f1_mean"] != "N/A"
            ]
            loc.sort(key=lambda r: int(r["k"]))
            xs = np.array([int(r["k"]) for r in loc], dtype=np.float64)
            ys = np.array([float(r["macro_f1_mean"]) for r in loc], dtype=np.float64)
            stds = np.array([float(r["macro_f1_std"]) for r in loc], dtype=np.float64)

            ax.plot(xs, ys, color=mau, linestyle=ls, marker=marker, markersize=5.2, linewidth=lw, label=nhan)
            if np.any(stds > 0):
                ax.fill_between(xs, ys - stds, ys + stds, color=mau, alpha=0.15)

            if nhanh == "ghep_chuan_hoa":
                idx_max = int(np.argmax(ys))
                dx_opt = -78 if idx_max == len(xs) - 1 else -45
                dy_opt = 14
                ax.annotate(
                    f"Đỉnh k={int(xs[idx_max])}\n({ys[idx_max]:.4f})",
                    (xs[idx_max], ys[idx_max]),
                    xytext=(dx_opt, dy_opt),
                    textcoords="offset points",
                    fontsize=8.2,
                    fontweight="bold",
                    color=mau,
                    arrowprops={"arrowstyle": "->", "color": mau, "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.2", "fc": "#FFFBEB", "ec": mau, "alpha": 0.95},
                )
            elif nhanh == "bieu_do_mau":
                ax.annotate(
                    f"k=93 ({ys[-1]:.3f})",
                    (xs[-1], ys[-1]),
                    xytext=(-34, 9 if mh != "knn_sklearn" else 11),
                    textcoords="offset points",
                    fontsize=7.6,
                    color=mau,
                    fontweight="bold",
                    bbox={"boxstyle": "round,pad=0.12", "fc": "#FFFFFF", "ec": "none", "alpha": 0.85},
                )

        ax.axhline(
            bl_pixel_tho,
            color="#DC2626",
            linestyle="-.",
            linewidth=1.3,
            label=f"Baseline Tâm lớp pixel thô không PCA ({bl_pixel_tho:.4f})",
        )
        ax.axhline(
            bl_ngau_nhien,
            color="#94A3B8",
            linestyle=":",
            linewidth=1.3,
            label=f"Baseline đoán ngẫu nhiên ({bl_ngau_nhien:.4f})",
        )

        ax.set_xscale("log")
        ax.set_xlim(1.7, 240)
        ax.set_ylim(0.0, 0.31)
        ticks_k = [2, 5, 10, 20, 50, 100, 200]
        ax.set_xticks(ticks_k)
        ax.set_xticklabels([str(t) for t in ticks_k])
        ax.minorticks_off()
        ax.set_xlabel("Số chiều PCA (k, thang log)")
        ax.set_title(NHAN_MO_HINH[mh], fontweight="bold", color="#0F172A")
        ax.grid(True, linestyle="--", alpha=0.35)

    axes[0].set_ylabel("Validation macro-F1 (36 lớp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=8.8,
        bbox_to_anchor=(0.5, -0.10),
    )
    fig.suptitle(
        "Hình 2: Đường cong Validation macro-F1 theo số chiều PCA trên 4 nhánh đặc trưng và 3 bộ phân lớp",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "fig_02_duong_cong_macro_f1_theo_k.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_03_khao_sat_bieu_do_mau(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    rows = _doc_csv(thu_muc_kq / "khao_sat_bieu_do_mau.csv")
    ds_b = sorted({int(r["so_khoang_B"]) for r in rows})
    trac_nghiem = [
        ("rgb", "khong_pca", "RGB — Không PCA", "#64748B", ""),
        ("rgb", "pca", "RGB — PCA (k=20)", "#94A3B8", "//"),
        ("hsv", "khong_pca", "HSV — Không PCA", "#0F766E", ""),
        ("hsv", "pca", "HSV — PCA (k=20)", "#2DD4BF", "//"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.9), constrained_layout=True)
    chi_so_panels = [
        ("macro_f1", "Panel A — Validation macro-F1 theo hệ màu và số khoang B", "macro-F1", 0.185),
        ("top3_accuracy", "Panel B — Validation Top-3 Accuracy theo hệ màu và số khoang B", "Top-3 Accuracy", 0.44),
    ]

    x_goc = np.arange(len(ds_b)) * 1.18
    rong_cot = 0.22
    do_lech = np.array([-1.5, -0.5, 0.5, 1.5]) * rong_cot

    for ax, (cot_gt, tieu_de, nhan_y, y_max) in zip(axes, chi_so_panels):
        for idx_c, (he_mau, che_do, nhan, mau, hatch) in enumerate(trac_nghiem):
            vals = []
            for b in ds_b:
                r_khop = next(
                    r
                    for r in rows
                    if r["he_mau"] == he_mau and r["che_do"] == che_do and int(r["so_khoang_B"]) == b
                )
                vals.append(float(r_khop[cot_gt]))

            pos = x_goc + do_lech[idx_c]
            bars = ax.bar(
                pos,
                vals,
                width=rong_cot,
                color=mau,
                edgecolor="#0F172A",
                linewidth=0.7,
                hatch=hatch,
                label=nhan,
            )
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + y_max * 0.015,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold" if (he_mau == "hsv" and v == max(vals)) else "normal",
                    color="#0F172A",
                )

        if cot_gt == "macro_f1":
            idx_max_b = ds_b.index(32)
            x_peak = x_goc[idx_max_b] + do_lech[2]
            v_peak = float(
                next(r["macro_f1"] for r in rows if r["he_mau"] == "hsv" and r["che_do"] == "khong_pca" and int(r["so_khoang_B"]) == 32)
            )
            ax.annotate(
                f"Tốt nhất: HSV B=32\n({v_peak:.4f})",
                (x_peak, v_peak + 0.008),
                xytext=(x_peak - 0.55, y_max * 0.90),
                fontsize=8.3,
                fontweight="bold",
                color="#0F766E",
                arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.1},
                bbox={"boxstyle": "round,pad=0.22", "fc": "#F0FDFA", "ec": "#0F766E"},
            )

        ax.set_xticks(x_goc)
        ax.set_xticklabels([f"B = {b}\n({3 * b} chiều)" for b in ds_b])
        ax.set_ylim(0.0, y_max)
        ax.set_ylabel(nhan_y)
        ax.set_title(tieu_de, fontweight="bold", color="#0F172A")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(
        "Hình 3: Khảo sát hệ màu (RGB vs HSV), số khoang B ∈ {8, 16, 32} và PCA k=20 với Tâm lớp gần nhất",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "fig_03_khao_sat_bieu_do_mau.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_04_so_sanh_f1_theo_lop(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    rows = _doc_csv(thu_muc_kq / "so_sanh_f1_theo_lop.csv")
    dem_mau = sum(1 for r in rows if r["nhanh_thang"] == "bieu_do_mau")
    dem_px = sum(1 for r in rows if r["nhanh_thang"] == "pixel")
    dem_hoa = sum(1 for r in rows if r["nhanh_thang"] == "hoa")

    duong = sorted(
        [r for r in rows if float(r["delta_color_tru_pixel"]) > 0],
        key=lambda r: float(r["delta_color_tru_pixel"]),
        reverse=True,
    )[:10]
    am = sorted(
        [r for r in rows if float(r["delta_color_tru_pixel"]) < 0],
        key=lambda r: float(r["delta_color_tru_pixel"]),
    )[:10]
    chon = duong + list(reversed(am))

    ten_lop = [f"{r['lop']} (n={r['so_mau_val']})" for r in chon]
    deltas = np.array([float(r["delta_color_tru_pixel"]) for r in chon], dtype=np.float64)
    f1_px = np.array([float(r["f1_pixel"]) for r in chon], dtype=np.float64)
    f1_col = np.array([float(r["f1_color"]) for r in chon], dtype=np.float64)

    y_pos = np.arange(len(chon))
    mau_thanh = ["#0F766E" if d >= 0 else "#1D4ED8" for d in deltas]

    fig, ax = plt.subplots(figsize=(13.6, 8.8), constrained_layout=True)
    ax.barh(y_pos, deltas, color=mau_thanh, edgecolor="#0F172A", linewidth=0.65, height=0.68)
    ax.axvline(0.0, color="#0F172A", linewidth=1.2)
    ax.axhline(len(duong) - 0.5, color="#94A3B8", linestyle="--", linewidth=1.0)

    for idx, (d, fp, fc) in enumerate(zip(deltas, f1_px, f1_col)):
        if d >= 0:
            ax.text(
                d + 0.008,
                idx,
                f"+{d:.3f} (px {fp:.2f} → màu {fc:.2f})",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#0F172A",
                fontweight="bold" if idx < 3 else "normal",
            )
        else:
            ax.text(
                d - 0.008,
                idx,
                f"{d:.3f} (px {fp:.2f} → màu {fc:.2f})",
                va="center",
                ha="right",
                fontsize=8.2,
                color="#0F172A",
                fontweight="bold" if idx >= len(chon) - 3 else "normal",
            )

    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ten_lop, fontsize=9.0)
    ax.set_xlim(-0.49, 0.59)
    ax.set_xlabel(r"Chênh lệch $\Delta\mathrm{F1} = \mathrm{F1}_{\mathrm{color}}(k=93) - \mathrm{F1}_{\mathrm{pixel}}(k=200)$")
    ax.set_title(
        "Hình 4: Hiện tượng đảo ngược thứ tự lớp — Top 10 lớp Nhánh Màu thắng vs Top 10 lớp Nhánh Điểm ảnh thắng",
        fontsize=12.6,
        fontweight="bold",
        color="#0F172A",
    )
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)

    ax.text(
        0.98,
        0.04,
        (
            f"Tổng kết 36 lớp (Validation):\n"
            f"• Biểu đồ màu thắng: {dem_mau} lớp\n"
            f"• Điểm ảnh thô thắng: {dem_px} lớp\n"
            f"• Hòa (F1 = 0,0 ở cả 2): {dem_hoa} lớp\n"
            f"→ Phân hóa đối xứng (Wilcoxon p=0,642)"
        ),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.45", "fc": "#F8FAFC", "ec": "#334155", "alpha": 0.96},
    )

    chu_giai = [
        Patch(facecolor="#0F766E", edgecolor="#0F172A", label="Biểu đồ màu HSV thắng (ΔF1 > 0)"),
        Patch(facecolor="#1D4ED8", edgecolor="#0F172A", label="Điểm ảnh thô thắng (ΔF1 < 0)"),
    ]
    ax.legend(handles=chu_giai, loc="upper left", frameon=True, fontsize=8.8)

    duong_dan = thu_muc_hinh / "fig_04_so_sanh_f1_theo_lop.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_05_khao_sat_kich_thuoc_anh(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    rows = _doc_csv(thu_muc_kq / "khao_sat_kich_thuoc.csv")
    ds_kt = sorted({int(r["kich_thuoc"]) for r in rows})
    kt_sang_chieu = {kt: int(next(r["so_chieu_pixel"] for r in rows if int(r["kich_thuoc"]) == kt)) for kt in ds_kt}

    mau_kt = {32: "#64748B", 64: "#0F766E", 96: "#B45309"}
    marker_kt = {32: "o", 64: "s", 96: "^"}

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(15.4, 5.9), gridspec_kw={"width_ratios": [1.4, 1.0]}, constrained_layout=True
    )

    for kt in ds_kt:
        for nhanh, ls, nhan_nhanh in [
            ("ghep_chuan_hoa", "-", "Ghép chuẩn hóa"),
            ("pixel", "--", "Điểm ảnh thô"),
        ]:
            loc = [r for r in rows if int(r["kich_thuoc"]) == kt and r["nhanh"] == nhanh]
            loc.sort(key=lambda r: int(r["k"]))
            xs = [int(r["k"]) for r in loc]
            ys = [float(r["macro_f1"]) for r in loc]
            ax_a.plot(
                xs,
                ys,
                color=mau_kt.get(kt, "#1D4ED8"),
                linestyle=ls,
                marker=marker_kt.get(kt, "o"),
                markersize=4.8,
                linewidth=2.1 if kt == 64 else 1.7,
                label=f"{kt}×{kt} ({kt_sang_chieu[kt]:,}d) — {nhan_nhanh}",
            )

    f1_64 = float(next(r["macro_f1"] for r in rows if int(r["kich_thuoc"]) == 64 and r["nhanh"] == "ghep_chuan_hoa" and int(r["k"]) == 200))
    f1_96 = float(next(r["macro_f1"] for r in rows if int(r["kich_thuoc"]) == 96 and r["nhanh"] == "ghep_chuan_hoa" and int(r["k"]) == 200))
    ax_a.annotate(
        f"Bão hòa từ 64×64 ({f1_64:.4f})\n96×96 không tăng ({f1_96:.4f})",
        (200, f1_64),
        xytext=(-135, -36),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="bold",
        color="#0F766E",
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.1},
        bbox={"boxstyle": "round,pad=0.25", "fc": "#F0FDFA", "ec": "#0F766E"},
    )

    ax_a.set_xscale("log")
    ticks_k = [2, 5, 10, 20, 50, 100, 200]
    ax_a.set_xticks(ticks_k)
    ax_a.set_xticklabels([str(t) for t in ticks_k])
    ax_a.minorticks_off()
    ax_a.set_ylim(0.01, 0.20)
    ax_a.set_xlabel("Số chiều PCA (k, thang log)")
    ax_a.set_ylabel("Validation macro-F1")
    ax_a.set_title("Panel A — Độ chính xác theo k ở 3 kích thước ảnh", fontweight="bold", color="#0F172A")
    ax_a.grid(True, linestyle="--", alpha=0.35)
    ax_a.legend(loc="lower right", fontsize=7.9, frameon=True)

    x_b = np.arange(len(ds_kt))
    rong = 0.25
    ds_nhanh_svd = [
        ("pixel", "SVD Pixel", MAU_NHANH["pixel"]),
        ("bieu_do_mau", "SVD Biểu đồ màu (kèm trích HSV)", MAU_NHANH["bieu_do_mau"]),
        ("ghep_chuan_hoa", "Tổng thời gian SVD ghép", MAU_NHANH["ghep_chuan_hoa"]),
    ]
    for idx_n, (nhanh, nhan_n, mau_n) in enumerate(ds_nhanh_svd):
        tg = []
        for kt in ds_kt:
            r_svd = next(r for r in rows if int(r["kich_thuoc"]) == kt and r["nhanh"] == nhanh)
            tg.append(float(r_svd["thoi_gian_svd_giay"]))
        pos = x_b + (idx_n - 1) * rong
        bars = ax_b.bar(pos, tg, width=rong, color=mau_n, edgecolor="#0F172A", linewidth=0.65, label=nhan_n)
        for bar, val in zip(bars, tg):
            ax_b.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.6,
                f"{val:.1f}s",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#0F172A",
            )

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels([f"{kt}×{kt}\n({kt_sang_chieu[kt]:,} chiều)" for kt in ds_kt])
    ax_b.set_ylim(0.0, 38.0)
    ax_b.set_ylabel("Thời gian tính SVD (giây)")
    ax_b.set_title("Panel B — Chi phí thời gian tính SVD theo kích thước", fontweight="bold", color="#0F172A")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper left", fontsize=8.2, frameon=True)

    fig.suptitle(
        "Hình 5: Khảo sát kích thước thu nhỏ (32×32, 64×64, 96×96) — Lý giải điểm dừng tối ưu 64×64",
        fontsize=13.0,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "fig_05_khao_sat_kich_thuoc_anh.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _trich_cap_gop_som(Z: np.ndarray, ten_lop: list[str], gioi_han: int = 5) -> list[str]:
    so_lop = len(ten_lop)
    ket_qua: list[str] = []
    for buoc, (a, b, dist, _) in enumerate(Z, start=1):
        ia, ib = int(a), int(b)
        if ia < so_lop and ib < so_lop:
            ket_qua.append(f"B{buoc}: ({ten_lop[ia]}, {ten_lop[ib]}) d={dist:.2f}")
            if len(ket_qua) >= gioi_han:
                break
    return ket_qua


def _ve_fig_06_cay_phan_cap_36_lop(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    du_lieu = np.load(thu_muc_kq / "cay_phan_cap_36_lop.npz", allow_pickle=True)
    Z_px = np.asarray(du_lieu["Z_pixel"], dtype=np.float64)
    Z_col = np.asarray(du_lieu["Z_color"], dtype=np.float64)
    k_px = int(du_lieu["k_pixel_toi_uu"])
    k_col = int(du_lieu["k_color_toi_uu"])
    ten_lop = [str(x) for x in du_lieu["ten_lop"]]

    fig, (ax_px, ax_col) = plt.subplots(1, 2, figsize=(17.2, 11.4), constrained_layout=True)

    cau_hinh_cay = [
        (
            ax_px,
            Z_px,
            0.68 * float(Z_px[:, 2].max()),
            f"Panel A — Cây UPGMA 36 tâm lớp: Điểm ảnh thô (PCA k={k_px})",
            "Khoảng cách Euclid giữa hai cụm tâm lớp (không gian Pixel PCA)",
        ),
        (
            ax_col,
            Z_col,
            0.65 * float(Z_col[:, 2].max()),
            f"Panel B — Cây UPGMA 36 tâm lớp: Biểu đồ màu HSV (PCA k={k_col})",
            "Khoảng cách Euclid giữa hai cụm tâm lớp (không gian Màu HSV PCA)",
        ),
    ]

    for ax, Z, nguong, tieu_de, nhan_x in cau_hinh_cay:
        dendrogram(
            Z,
            ax=ax,
            orientation="right",
            labels=ten_lop,
            leaf_font_size=9.2,
            color_threshold=nguong,
            above_threshold_color="#475569",
        )
        ax.axvline(nguong, color="#94A3B8", linestyle="--", linewidth=1.0, label=f"Ngưỡng cắt cụm ({nguong:.2f})")
        ax.set_xlabel(nhan_x)
        ax.set_title(tieu_de, fontweight="bold", color="#0F172A")
        ax.grid(True, axis="x", linestyle=":", alpha=0.4)

        ds_som = _trich_cap_gop_som(Z, ten_lop, gioi_han=5)
        ax.text(
            0.98,
            0.02,
            "Các cặp lá gộp sớm nhất:\n" + "\n".join(ds_som),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.38", "fc": "#F8FAFC", "ec": "#334155", "alpha": 0.94},
        )
        ax.legend(loc="upper right", fontsize=8.4, frameon=True)

    fig.suptitle(
        "Hình 6: Cây phân cấp UPGMA (Average Linkage) của 36 tâm lớp trên hai không gian biểu diễn",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "fig_06_cay_phan_cap_36_lop.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_07_ma_tran_nham_lan_test(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    du_lieu = np.load(thu_muc_kq / "ma_tran_nham_lan_test.npz", allow_pickle=True)
    ten_lop = [str(x) for x in du_lieu["ten_lop"]]
    cm_ghep = np.asarray(du_lieu["cm_norm_ghep_chuan_hoa"], dtype=np.float64)
    cm_vd = np.asarray(du_lieu["cm_norm_vo_dich_val"], dtype=np.float64)
    mo_ta_vd = str(du_lieu["mo_ta_vo_dich_val"])

    fig, axes = plt.subplots(1, 2, figsize=(19.4, 9.5), constrained_layout=True)
    ds_panels = [
        (axes[0], cm_ghep, "Tâm lớp tự cài — Ghép chuẩn hóa (k=200+93)"),
        (axes[1], cm_vd, f"Mô hình vô địch Val — {mo_ta_vd}"),
    ]

    im_cuoi = None
    chi_so = np.arange(len(ten_lop))
    for ax, cm, tieu_de in ds_panels:
        im_cuoi = ax.imshow(cm, cmap="Blues", vmin=0.0, vmax=1.0, aspect="equal")
        recall_tb = float(np.diag(cm).mean()) * 100.0
        ax.set_title(f"{tieu_de}\n(Recall TB đường chéo = {recall_tb:.1f}%)", fontweight="bold", color="#0F172A")
        ax.set_xticks(chi_so)
        ax.set_yticks(chi_so)
        ax.set_xticklabels(ten_lop, rotation=90, fontsize=7.2)
        ax.set_yticklabels(ten_lop, fontsize=7.2)
        ax.set_xlabel("Nhãn dự đoán")
        ax.set_ylabel("Nhãn thật (chuẩn hóa theo hàng)")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                if val >= 0.25:
                    ax.text(
                        j,
                        i,
                        f"{round(val * 100):.0f}",
                        ha="center",
                        va="center",
                        fontsize=6.2,
                        fontweight="bold" if i == j else "normal",
                        color="#FFFFFF" if val >= 0.52 else "#0F172A",
                    )

    cbar = fig.colorbar(im_cuoi, ax=axes, fraction=0.018, pad=0.02)
    cbar.set_label("Tỷ lệ dự đoán theo hàng thật (0,0 → 1,0)", fontsize=9.5)

    fig.suptitle(
        "Hình 7: Ma trận nhầm lẫn chuẩn hóa theo hàng trên tập Test sạch (436 ảnh, 36 lớp)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "fig_07_ma_tran_nham_lan_test.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_08_mo_rong_phan_tang_b8(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    rows = _doc_csv(thu_muc_kq / "mo_rong_phan_tang.csv")
    ds_nhanh = ["pixel", "bieu_do_mau", "ghep_chuan_hoa"]

    cau_hinh_duong = [
        ("phang", "flat", "#0F172A", "-", "o", 2.1, "Phẳng (BoPhanLopTamLop)"),
        ("pca_chung", "hard", "#64748B", "-", "s", 1.5, "Phân tầng PCA chung (hard)"),
        ("pca_chung", "soft", "#64748B", "--", "s", 1.3, "Phân tầng PCA chung (soft)"),
        ("pca_rieng", "hard", "#B45309", "-", "^", 1.7, "Phân tầng PCA riêng (hard)"),
        ("pca_rieng", "soft", "#B45309", "--", "^", 1.4, "Phân tầng PCA riêng (soft)"),
        ("pca_lda_rieng", "hard", "#0F766E", "-", "D", 2.4, "Phân tầng PCA+LDA riêng (hard)"),
        ("pca_lda_rieng", "soft", "#0F766E", "--", "D", 2.0, "Phân tầng PCA+LDA riêng (soft)"),
    ]

    fig = plt.figure(figsize=(17.2, 11.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.40)

    gs_top = gs[0].subgridspec(1, 3, wspace=0.14)
    axes_top = [fig.add_subplot(gs_top[0, i]) for i in range(3)]

    for idx_n, (ax, nhanh) in enumerate(zip(axes_top, ds_nhanh)):
        for kien_truc, che_do, mau, ls, marker, lw, nhan in cau_hinh_duong:
            loc = [
                r
                for r in rows
                if r["nhanh"] == nhanh and r["kien_truc"] == kien_truc and r["che_do"] == che_do
            ]
            loc.sort(key=lambda r: int(r["k"]))
            xs = [int(r["k"]) for r in loc]
            ys = [float(r["end2end_macro_f1"]) for r in loc]
            ax.plot(xs, ys, color=mau, linestyle=ls, marker=marker, markersize=4.5, linewidth=lw, label=nhan)

            if kien_truc == "pca_lda_rieng" and che_do == "hard":
                idx_m = int(np.argmax(ys))
                dx_m = -72 if nhanh != "bieu_do_mau" else -60
                dy_m = 10 if nhanh != "ghep_chuan_hoa" else 8
                ax.annotate(
                    f"Đỉnh k={xs[idx_m]}\n({ys[idx_m]:.4f})",
                    (xs[idx_m], ys[idx_m]),
                    xytext=(dx_m, dy_m),
                    textcoords="offset points",
                    fontsize=8.0,
                    fontweight="bold",
                    color=mau,
                    arrowprops={"arrowstyle": "->", "color": mau, "lw": 1.0},
                    bbox={"boxstyle": "round,pad=0.2", "fc": "#F0FDFA", "ec": mau},
                )

        ax.set_xscale("log")
        ticks_k = [2, 5, 10, 20, 50, 100, 200]
        ax.set_xticks(ticks_k)
        ax.set_xticklabels([str(t) for t in ticks_k])
        ax.minorticks_off()
        ax.set_ylim(0.0, 0.275)
        ax.set_xlabel("Số chiều PCA (k, thang log)")
        if idx_n == 0:
            ax.set_ylabel("Validation end-to-end macro-F1")
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(f"Panel A{idx_n + 1} — {NHAN_NHANH[nhanh]}", fontweight="bold", color="#0F172A")
        ax.grid(True, linestyle="--", alpha=0.35)

    handles_top, labels_top = axes_top[0].get_legend_handles_labels()
    axes_top[1].legend(
        handles_top,
        labels_top,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=4,
        frameon=True,
        fontsize=8.3,
    )

    gs_bot = gs[1].subgridspec(1, 2, wspace=0.22)
    ax_loi = fig.add_subplot(gs_bot[0, 0])
    ax_phan_ra = fig.add_subplot(gs_bot[0, 1])

    def _dong_toi_uu(nhanh: str, kien_truc: str, che_do: str) -> dict[str, str]:
        ung_vien = [
            r
            for r in rows
            if r["nhanh"] == nhanh and r["kien_truc"] == kien_truc and r["che_do"] == che_do
        ]
        return max(ung_vien, key=lambda r: float(r["end2end_macro_f1"]))

    ds_cot_loi = [
        ("phang", "flat", "Phẳng", "#334155", ""),
        ("pca_chung", "hard", "PCA chung (hard)", "#94A3B8", ""),
        ("pca_rieng", "hard", "PCA riêng (hard)", "#D97706", ""),
        ("pca_lda_rieng", "hard", "PCA+LDA riêng (hard)", "#0F766E", ""),
        ("pca_lda_rieng", "soft", "PCA+LDA riêng (soft)", "#2DD4BF", "//"),
    ]
    x_nhanh = np.arange(len(ds_nhanh)) * 1.15
    rong_l = 0.19
    for idx_c, (kt, cd, nhan_c, mau_c, hatch_c) in enumerate(ds_cot_loi):
        gia_tri = [float(_dong_toi_uu(nh, kt, cd)["loi_phan_cap"]) for nh in ds_nhanh]
        pos = x_nhanh + (idx_c - 2.0) * rong_l
        bars = ax_loi.bar(
            pos, gia_tri, width=rong_l, color=mau_c, edgecolor="#0F172A", linewidth=0.65, hatch=hatch_c, label=nhan_c
        )
        for bar, v in zip(bars, gia_tri):
            ax_loi.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.02,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold" if kt == "pca_lda_rieng" and cd == "hard" else "normal",
                color="#0F172A",
            )

    ax_loi.set_xticks(x_nhanh)
    ax_loi.set_xticklabels(["Pixel", "Biểu đồ màu HSV", "Ghép chuẩn hóa"])
    ax_loi.set_ylim(0.0, 1.90)
    ax_loi.set_ylabel("Lỗi phân cấp TB\n(0 = đúng; 1 = nội nhóm; 2 = xuyên nhóm)")
    ax_loi.set_title("Panel B1 — Lỗi phân cấp tại k* tối ưu (thấp hơn là tốt hơn)", fontweight="bold", color="#0F172A")
    ax_loi.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_loi.legend(loc="lower right", ncol=2, fontsize=7.8, frameon=True)

    ds_cot_stack = [
        ("phang", "flat", "Phẳng"),
        ("pca_rieng", "hard", "PCA riêng"),
        ("pca_lda_rieng", "hard", "PCA+LDA"),
    ]
    vi_tri_x: list[float] = []
    nhan_x_stack: list[str] = []
    acc_arr: list[float] = []
    noi_arr: list[float] = []
    xuyen_arr: list[float] = []

    for idx_n, nh in enumerate(ds_nhanh):
        base_x = idx_n * 3.8
        for idx_s, (kt, cd, nhan_ngan) in enumerate(ds_cot_stack):
            r_opt = _dong_toi_uu(nh, kt, cd)
            vi_tri_x.append(base_x + idx_s)
            nhan_x_stack.append(f"{nhan_ngan}\n(k={r_opt['k']})")
            acc_arr.append(float(r_opt["end2end_acc"]) * 100.0)
            noi_arr.append(float(r_opt["ty_le_nham_noi_nhom"]) * 100.0)
            xuyen_arr.append(float(r_opt["ty_le_nham_xuyen_nhom"]) * 100.0)

    acc_np = np.array(acc_arr)
    noi_np = np.array(noi_arr)
    xuyen_np = np.array(xuyen_arr)
    x_st = np.array(vi_tri_x)

    ax_phan_ra.bar(x_st, acc_np, width=0.72, color="#0F766E", edgecolor="#0F172A", linewidth=0.6, label="Dự đoán đúng (Top-1)")
    ax_phan_ra.bar(
        x_st, noi_np, bottom=acc_np, width=0.72, color="#F59E0B", edgecolor="#0F172A", linewidth=0.6, label="Nhầm nội nhóm (lỗi=1)"
    )
    ax_phan_ra.bar(
        x_st,
        xuyen_np,
        bottom=acc_np + noi_np,
        width=0.72,
        color="#E11D48",
        alpha=0.82,
        edgecolor="#0F172A",
        linewidth=0.6,
        label="Nhầm xuyên nhóm (lỗi=2)",
    )

    for xv, a_v, n_v, x_v in zip(x_st, acc_np, noi_np, xuyen_np):
        if a_v >= 8.0:
            ax_phan_ra.text(xv, a_v / 2.0, f"{a_v:.1f}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")
        if n_v >= 8.0:
            ax_phan_ra.text(xv, a_v + n_v / 2.0, f"{n_v:.1f}%", ha="center", va="center", fontsize=7.2, color="#0F172A", fontweight="bold")
        if x_v >= 10.0:
            ax_phan_ra.text(xv, a_v + n_v + x_v / 2.0, f"{x_v:.1f}%", ha="center", va="center", fontsize=7.2, color="#FFFFFF", fontweight="bold")

    for idx_n, ten_nh in enumerate(["Pixel", "Biểu đồ màu HSV", "Ghép chuẩn hóa"]):
        ax_phan_ra.text(idx_n * 3.8 + 1.0, 102.0, ten_nh, ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A")

    ax_phan_ra.set_xticks(x_st)
    ax_phan_ra.set_xticklabels(nhan_x_stack, fontsize=7.3)
    ax_phan_ra.set_ylim(0.0, 123.0)
    ax_phan_ra.set_yticks([0, 20, 40, 60, 80, 100])
    ax_phan_ra.set_ylabel("Phân bổ tỷ lệ mẫu Validation (%)")
    ax_phan_ra.set_title("Panel B2 — Phân rã đúng vs nhầm nội nhóm vs xuyên nhóm tại k* tối ưu", fontweight="bold", color="#0F172A")
    ax_phan_ra.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_phan_ra.legend(loc="upper center", ncol=3, fontsize=7.5, frameon=True)

    fig.suptitle(
        "Hình 8: So sánh Phân lớp Phẳng vs Phân tầng 2 bậc & Tác động của Fisher LDA từng nhánh",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
        y=0.97,
    )
    duong_dan = thu_muc_hinh / "fig_08_mo_rong_phan_tang_b8.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


def _ve_fig_09_goc_chinh_va_tong_ket_test(thu_muc_kq: Path, thu_muc_hinh: Path) -> Path:
    rows_goc = _doc_csv(thu_muc_kq / "goc_chinh_pca_nhanh.csv")
    rows_test_b7 = _doc_csv(thu_muc_kq / "ket_qua_test_cuoi_cung.csv")
    rows_test_b8 = _doc_csv(thu_muc_kq / "ket_qua_test_mo_rong_b8.csv")
    rows_bl = _doc_csv(thu_muc_kq / "baseline_khong_giam_chieu.csv")
    bl_ngau_nhien = next(float(r["macro_f1_mean"]) for r in rows_bl if "ngau nhien" in r["ten_baseline"])

    loc_m10 = [r for r in rows_goc if int(r["so_chieu_m"]) == 10]
    ds_doi_sanh = sorted(
        {r["doi_sanh"] for r in loc_m10},
        key=lambda d: (
            1 if d == "rau_an_la_va_hoa_vs_qua_thit_va_mong" else 0,
            float(next(r["goc_tb_do"] for r in loc_m10 if r["doi_sanh"] == d and r["nhanh"] == "bieu_do_mau")),
        ),
    )

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(17.6, 7.6), gridspec_kw={"width_ratios": [1.05, 1.25]}, constrained_layout=True
    )

    y_a = np.arange(len(ds_doi_sanh))
    cao_a = 0.35
    for idx_n, (nhanh, mau, offset, nhan) in enumerate(
        [
            ("pixel", MAU_NHANH["pixel"], -cao_a / 2.0, "Pixel (m=10): góc TB & min"),
            ("bieu_do_mau", MAU_NHANH["bieu_do_mau"], cao_a / 2.0, "Biểu đồ màu HSV (m=10): góc TB & min"),
        ]
    ):
        tbs = []
        mns = []
        for ds in ds_doi_sanh:
            r_khop = next(r for r in loc_m10 if r["doi_sanh"] == ds and r["nhanh"] == nhanh)
            tbs.append(float(r_khop["goc_tb_do"]))
            mns.append(float(r_khop["goc_min_do"]))

        pos_y = y_a + offset
        ax_a.barh(pos_y, tbs, height=cao_a, color=mau, edgecolor="#0F172A", linewidth=0.6, alpha=0.88, label=nhan)
        ax_a.scatter(mns, pos_y, marker="D", s=26, color="#FACC15", edgecolor="#0F172A", zorder=5)
        for py, tb, mn in zip(pos_y, tbs, mns):
            ax_a.text(tb + 0.6, py, f"{tb:.1f}° (min {mn:.1f}°)", va="center", ha="left", fontsize=7.7, color="#0F172A")

    if len(ds_doi_sanh) > 1:
        ax_a.axhline(len(ds_doi_sanh) - 1.5, color="#94A3B8", linestyle="--", linewidth=1.0)

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([_dinh_dang_doi_sanh(d) for d in ds_doi_sanh], fontsize=8.8)
    ax_a.set_xlim(0.0, 50.0)
    ax_a.set_xlabel("Góc chính giữa hai không gian con (độ)")
    ax_a.set_title("Panel A — Góc chính giữa PCA chung và PCA riêng từng nhánh (m=10)", fontweight="bold", color="#0F172A")
    ax_a.grid(True, axis="x", linestyle="--", alpha=0.35)
    handles_a, labels_a = ax_a.get_legend_handles_labels()
    handles_a.append(
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#FACC15", markeredgecolor="#0F172A", markersize=6, label="Góc chính nhỏ nhất (goc_min)")
    )
    labels_a.append("Góc chính nhỏ nhất (goc_min)")
    ax_a.legend(handles=handles_a, labels=labels_a, loc="lower right", fontsize=8.1, frameon=True)

    def _lay_test(nguon: list[dict[str, str]], khoa_a: str, khoa_b: str, cot_a: str = "nhanh", cot_b: str = "mo_hinh") -> dict[str, str]:
        return next(r for r in nguon if r[cot_a] == khoa_a and r[cot_b] == khoa_b)

    danh_muc_test = [
        ("Cơ sở: Pixel thô không PCA (12.288d)", _lay_test(rows_test_b7, "pixel_khong_pca", "tam_lop_tu_viet"), "test_macro_f1", "test_top3_accuracy", "#64748B"),
        ("Tâm lớp phẳng — Pixel (k=200)", _lay_test(rows_test_b7, "pixel", "tam_lop_tu_viet"), "test_macro_f1", "test_top3_accuracy", "#1D4ED8"),
        ("Tâm lớp phẳng — Màu HSV (k=93)", _lay_test(rows_test_b7, "bieu_do_mau", "tam_lop_tu_viet"), "test_macro_f1", "test_top3_accuracy", "#0F766E"),
        ("Tâm lớp phẳng — Ghép chuẩn hóa (k=200+93)", _lay_test(rows_test_b7, "ghep_chuan_hoa", "tam_lop_tu_viet"), "test_macro_f1", "test_top3_accuracy", "#B45309"),
        ("Phân tầng 2 bậc PCA+LDA — Pixel (k=100)", _lay_test(rows_test_b8, "pixel", "pca_lda_rieng", "nhanh", "kien_truc"), "test_macro_f1", "test_top3", "#1D4ED8"),
        ("Phân tầng 2 bậc PCA+LDA — Màu (k=93)", _lay_test(rows_test_b8, "bieu_do_mau", "pca_lda_rieng", "nhanh", "kien_truc"), "test_macro_f1", "test_top3", "#0F766E"),
        ("Phân tầng 2 bậc PCA+LDA — Ghép (k=100)", _lay_test(rows_test_b8, "ghep_chuan_hoa", "pca_lda_rieng", "nhanh", "kien_truc"), "test_macro_f1", "test_top3", "#047857"),
        ("k-NN (k=5) — Ghép chuẩn hóa (k=50)", _lay_test(rows_test_b7, "ghep_chuan_hoa", "knn_sklearn"), "test_macro_f1", "test_top3_accuracy", "#7C3AED"),
        ("Logistic Reg. — Ghép chuẩn hóa (k=200+93)", _lay_test(rows_test_b7, "ghep_chuan_hoa", "logreg_sklearn"), "test_macro_f1", "test_top3_accuracy", "#BE123C"),
    ]

    y_b = np.arange(len(danh_muc_test))
    cao_b = 0.36
    f1_vals = [float(item[1][item[2]]) for item in danh_muc_test]
    top3_vals = [float(item[1][item[3]]) for item in danh_muc_test]
    mau_b = [item[4] for item in danh_muc_test]

    ax_b.barh(y_b - cao_b / 2.0, f1_vals, height=cao_b, color=mau_b, edgecolor="#0F172A", linewidth=0.65, label="Test macro-F1 (36 lớp)")
    ax_b.barh(
        y_b + cao_b / 2.0,
        top3_vals,
        height=cao_b,
        color="#CBD5E1",
        edgecolor="#334155",
        linewidth=0.65,
        hatch="///",
        label="Test Top-3 Accuracy",
    )
    ax_b.axvline(bl_ngau_nhien, color="#DC2626", linestyle=":", linewidth=1.3, label=f"Đoán ngẫu nhiên ({bl_ngau_nhien:.4f})")

    for yb, f1v, t3v in zip(y_b, f1_vals, top3_vals):
        ax_b.text(f1v + 0.008, yb - cao_b / 2.0, f"{f1v:.4f}", va="center", ha="left", fontsize=7.7, fontweight="bold", color="#0F172A")
        ax_b.text(t3v + 0.008, yb + cao_b / 2.0, f"{t3v:.4f}", va="center", ha="left", fontsize=7.6, color="#334155")

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([item[0] for item in danh_muc_test], fontsize=8.6)
    ax_b.set_xlim(0.0, 0.67)
    ax_b.set_xlabel("Giá trị độ đo trên tập Test sạch (436 ảnh)")
    ax_b.set_title("Panel B — Tổng kết hiệu năng 1 lần trên tập Test", fontweight="bold", color="#0F172A")
    ax_b.grid(True, axis="x", linestyle="--", alpha=0.35)
    chu_giai_b = [
        Patch(facecolor="#0F766E", edgecolor="#0F172A", label="Test macro-F1 (màu theo nhánh/mô hình)"),
        Patch(facecolor="#CBD5E1", edgecolor="#334155", hatch="///", label="Test Top-3 Accuracy"),
        Line2D([0], [0], color="#DC2626", linestyle=":", linewidth=1.3, label=f"Baseline đoán ngẫu nhiên ({bl_ngau_nhien:.4f})"),
    ]
    ax_b.legend(handles=chu_giai_b, loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Hình 9: Góc chính không gian con PCA từng nhóm cha và Tổng kết kết quả trên tập Test",
        fontsize=13.2,
        fontweight="bold",
        color="#0F172A",
    )
    duong_dan = thu_muc_hinh / "fig_09_goc_chinh_va_tong_ket_test.png"
    fig.savefig(duong_dan, dpi=DPI_XUAT, bbox_inches="tight")
    plt.close(fig)
    return duong_dan


DS_TEN_HINH_EDA = (
    "eda_01_luoi_anh_36_lop.png",
    "eda_02_so_anh_theo_lop.png",
    "eda_03_anh_trung_binh.png",
    "eda_04_mau_trung_binh_hsv.png",
    "eda_05_phan_bo_kich_thuoc_goc.png",
    "eda_06_scatter_pca_2d.png",
)


def ve_tat_ca_hinh(
    thu_muc_ket_qua: Path = THU_MUC_KET_QUA,
    thu_muc_hinh: Path = THU_MUC_HINH,
) -> list[Path]:
    """Đọc số liệu từ results/ và sinh toàn bộ 9 hình báo cáo vào results/hinh/."""
    thu_muc_hinh.mkdir(parents=True, exist_ok=True)
    if any(not (thu_muc_hinh / ten).is_file() for ten in DS_TEN_HINH_EDA):
        from analysis.kham_pha import chay_kham_pha

        chay_kham_pha()
    cac_ham = [
        _ve_fig_01_phuong_sai_va_eigenfruits,
        _ve_fig_02_duong_cong_macro_f1_theo_k,
        _ve_fig_03_khao_sat_bieu_do_mau,
        _ve_fig_04_so_sanh_f1_theo_lop,
        _ve_fig_05_khao_sat_kich_thuoc_anh,
        _ve_fig_06_cay_phan_cap_36_lop,
        _ve_fig_07_ma_tran_nham_lan_test,
        _ve_fig_08_mo_rong_phan_tang_b8,
        _ve_fig_09_goc_chinh_va_tong_ket_test,
    ]
    return [ham(thu_muc_ket_qua, thu_muc_hinh) for ham in cac_ham]


if __name__ == "__main__":
    ds_hinh = ve_tat_ca_hinh()
    print(f"Đã sinh thành công {len(ds_hinh)} hình báo cáo trong {THU_MUC_HINH}:")
    for p in ds_hinh:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
