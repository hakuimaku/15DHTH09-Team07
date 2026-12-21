"""
Bước 5: Vẽ biểu đồ phân tích độ phân giải cao (300 DPI) từ các tệp CSV kết quả
Đề tài HR-05 - Nhóm 07 (15DHTH09) - HUIT
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def plot_step1(csv_path="results/step1_zero_shot_benchmark.csv", out_path="results/fig1_zero_shot_benchmark.png"):
    if not os.path.exists(csv_path):
        print(f"[Bỏ qua] Không tìm thấy {csv_path}")
        return
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.bar(
        df["task"],
        df["mean_return"],
        yerr=df["std_return"],
        capsize=4,
        color="#2B5B84",
        edgecolor="#1A365D",
        alpha=0.9,
    )
    ax.set_title("Hiệu năng Zero-Shot của Meta Motivo (FB-CPR) trên tập nhiệm vụ HumEnv", fontweight="bold", pad=12)
    ax.set_xlabel("Tên nhiệm vụ (HumEnv Benchmark)")
    ax.set_ylabel("Điểm thưởng trung bình (Mean Return ± Std)")
    plt.xticks(rotation=25, ha="right")
    for bar, val in zip(bars, df["mean_return"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 5, f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[CHART] Đã lưu biểu đồ 1 tại {out_path}")


def plot_step2(csv_path="results/step2_sim2sim_sweep.csv", out_path="results/fig2_sim2sim_sensitivity.png"):
    if not os.path.exists(csv_path):
        print(f"[Bỏ qua] Không tìm thấy {csv_path}")
        return
    df = pd.read_csv(csv_path)
    params = ["mass", "friction", "damping"]
    titles = {
        "mass": "Biến thiên khối lượng (body_mass)",
        "friction": "Biến thiên ma sát sàn (geom_friction)",
        "damping": "Biến thiên giảm chấn khớp (dof_damping)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    for ax, param in zip(axes, params):
        sub = df[df["param"] == param]
        for task, grp in sub.groupby("task"):
            ax.errorbar(
                grp["scale"],
                grp["mean_return"],
                yerr=grp["std_return"],
                marker="o",
                linewidth=2,
                capsize=3,
                label=task,
            )
        ax.axvline(1.0, color="gray", linestyle="--", linewidth=1, label="Chuẩn (1.0x)")
        ax.set_title(titles[param], fontweight="bold")
        ax.set_xlabel("Hệ số nhân tham số (Scale)")
        if ax == axes[0]:
            ax.set_ylabel("Điểm thưởng trung bình (Mean Return)")
        ax.legend(fontsize=8.5)
    fig.suptitle("Khảo sát độ bền vững Sim2Sim khi thay đổi động lực học môi trường", fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[CHART] Đã lưu biểu đồ 2 tại {out_path}")


def plot_step3(csv_path="results/step3_custom_tasks.csv", out_path="results/fig3_custom_ood_tasks.png"):
    if not os.path.exists(csv_path):
        print(f"[Bỏ qua] Không tìm thấy {csv_path}")
        return
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    palette = ["#2F855A", "#D69E2E", "#3182CE"]
    bars = ax.bar(
        df["custom_task"],
        df["mean_return"],
        yerr=df["std_return"],
        capsize=5,
        color=palette[: len(df)],
        edgecolor="#1A202C",
    )
    ax.set_title("Đánh giá Zero-Shot trên các nhiệm vụ tự thiết kế ngoài tập gốc (OOD)", fontweight="bold", pad=12)
    ax.set_xlabel("Nhiệm vụ mở rộng tự định nghĩa")
    ax.set_ylabel("Điểm thưởng tích lũy trung bình")
    for bar, val in zip(bars, df["mean_return"]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 4, f"{val:.1f}", ha="center", va="bottom", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[CHART] Đã lưu biểu đồ 3 tại {out_path}")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    plot_step1()
    plot_step2()
    plot_step3()
