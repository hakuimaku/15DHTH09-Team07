#!/usr/bin/env bash
set -e
echo "=== [0/5] Cài đặt thư viện (bỏ qua labmaze) ==="
pip install -q -r requirements.txt
pip install -q --no-deps dm-control
pip install -q --no-deps "git+https://github.com/facebookresearch/humenv.git"
pip install -q --no-deps "git+https://github.com/facebookresearch/metamotivo.git"

echo "=== [1/5] Tái lập & Kiểm chứng Zero-Shot ==="
python code/step1_reproduce_paper.py

echo "=== [2/5] Khảo sát Sim2Sim ==="
python code/step2_sim2sim_sweep.py

echo "=== [3/5] Đánh giá nhiệm vụ ngoài tập gốc (OOD) ==="
python code/step3_custom_tasks.py

echo "=== [4/5] Xuất video minh họa ==="
MUJOCO_GL=egl python code/step4_render_videos.py

echo "=== [5/5] Vẽ biểu đồ báo cáo ==="
python code/step5_plot_charts.py

echo "=== HOÀN TẤT TOÀN BỘ THỰC NGHIỆM NHÓM 07 (HR-05) ==="
